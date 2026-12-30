"""structured_output_scalability: JSON extraction as the scale grows.

The task is always to extract a list of objects from a text by a given schema. Two axes grow
together over the levels: schema complexity (a flat object → nesting → enum → a constraint across
fields) and the number of objects (5 → 15 → 30 → 50 and more).

Scoring: schema_validity → item recall/precision → cross_field_consistency (valid JSON can still
contradict itself: status=REJECTED together with approved=true).

Related work: ExtractBench, JSONSchemaBench, SortBench, Tam et al. 2024.
"""
from __future__ import annotations

import argparse
import asyncio

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    save_by_level_artifact,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Извлеки из текста ВСЕ объекты нужного типа строго по схеме. Не пропускай "
    "объекты, не дублируй, не добавляй лишних полей. Если поле в схеме требует "
    "согласованности с другим полем (например approved должно соответствовать "
    "status) — следи за этим при заполнении."
)

# -- deterministic source: N uniform records --
_STATUSES = ("PENDING", "APPROVED", "REJECTED")

def gen_source_text(count: int) -> tuple[str, list[dict]]:
    """count records "Application No. K from NAME, amount X, status S" → (text, gold)."""
    lines, gold = [], []
    for i in range(1, count + 1):
        rid = f"REQ-{i:03d}"
        amount = 1000 + i * 137
        status = _STATUSES[i % 3]
        lines.append(f"{rid}: заявитель Иванов-{i}, сумма {amount} руб., статус {status}.")
        gold.append({"id": rid, "amount": amount, "status": status,
                     "approved": status == "APPROVED"})
    return "\n".join(lines), gold


def schema_for_level(level: str) -> dict:
    """Schema of growing complexity: flat / nested / enum / crossfield."""
    base_props = {
        "id": {"type": "string"},
        "amount": {"type": "integer"},
    }
    if level == "flat":
        base_props["status"] = {"type": "string"}
    else:
        base_props["status"] = {"type": "string", "enum": list(_STATUSES)}
    if level in ("nested", "enum", "crossfield"):
        base_props["details"] = {"type": "object", "properties": {
            "currency": {"type": "string"}}}
    if level == "crossfield":
        base_props["approved"] = {"type": "boolean",
                                  "description": "ДОЛЖНО быть true тогда и только тогда, "
                                                "когда status == 'APPROVED'."}
    required = ["id", "amount", "status"] + (["approved"] if level == "crossfield" else [])
    return {"type": "object", "properties": {
        "items": {"type": "array", "items": {
            "type": "object", "properties": base_props, "required": required}}},
        "required": ["items"]}


# -- levels -- L0, the anchor: 3 flat fields, 5 objects. L_top: 369 objects.
LADDER = (
    {"name": "L0_anchor_flat5", "level": "flat", "count": 5},
    {"name": "L1_nested15", "level": "nested", "count": 15},
    {"name": "L2_enum30", "level": "enum", "count": 30},
    {"name": "L3_crossfield50", "level": "crossfield", "count": 50},
    {"name": "L_top_frontier369", "level": "crossfield", "count": 369},
)


def _max_tokens_for_count(count: int) -> int:
    """max_tokens scaled by the number of objects: about 100 tokens of JSON each, at most 32768
    (LLM_LENGTH_RETRY_CAP of the client). Otherwise the top level would certainly be cut off and get
    a false zero.
    """
    return min(count * 100 + 500, 32768)


# -- SCORER (no network) --

def score_extraction(gold: list[dict], model_out: dict, level: str) -> dict:
    """schema_validity → item recall/precision → cross_field_consistency (only at the crossfield
    level). The axis is the mean of the applicable components.
    """
    items = model_out.get("items") if isinstance(model_out, dict) else None
    schema_valid = isinstance(items, list) and all(
        isinstance(it, dict) and "id" in it and "amount" in it and "status" in it
        for it in items)
    if not schema_valid:
        return {"schema_valid": False, "item_recall": 0.0, "item_precision": 0.0,
                "cross_field_consistency": None, "score": 0.0}

    gold_by_id = {g["id"]: g for g in gold}
    model_by_id: dict[str, dict] = {}
    for it in items:
        rid = str(it.get("id", ""))
        if rid and rid not in model_by_id:  # the first occurrence: duplicates are not counted again
            model_by_id[rid] = it

    correct_ids = set()
    for rid, g in gold_by_id.items():
        m = model_by_id.get(rid)
        if m is not None and str(m.get("status", "")).upper() == g["status"] \
                and int(m.get("amount", -1) or -1) == g["amount"]:
            correct_ids.add(rid)
    item_recall = len(correct_ids) / len(gold_by_id) if gold_by_id else 0.0
    item_precision = len(correct_ids) / len(model_by_id) if model_by_id else 0.0

    cross_field_consistency = None
    if level == "crossfield":
        checked, consistent = 0, 0
        for rid in correct_ids:
            m = model_by_id[rid]
            if "approved" in m:
                checked += 1
                expected = (str(m.get("status", "")).upper() == "APPROVED")
                if bool(m.get("approved")) == expected:
                    consistent += 1
        # NOT 1.0 when checked==0: the model returned no object with `approved`, so there was
        # nothing to check. None means "not applicable" and drops out of the mean.
        cross_field_consistency = (consistent / checked) if checked else None

    parts = [item_recall, item_precision]
    if cross_field_consistency is not None:
        parts.append(cross_field_consistency)
    score = sum(parts) / len(parts)
    return {"schema_valid": True, "item_recall": round(item_recall, 3),
            "item_precision": round(item_precision, 3),
            "cross_field_consistency": (round(cross_field_consistency, 3)
                                        if cross_field_consistency is not None else None),
            "score": round(score, 3)}


# -- NETWORK LAYER --

async def _extract(client, text: str, schema: dict, count: int = 5,
                   *, structured_mode: str | None = None) -> tuple[dict, str | None]:
    """Returns (arguments, finish_reason).

    finish_reason tells "could not" (stop) from "ran out of tokens" (length). `structured_mode`
    comes from the catalogue route; None means "function_call".
    """
    req = LLMRequest(
        system=SYSTEM, user=f"Текст:\n{text}", schema=schema,
        function_name="extract_items", function_description="Извлечь все объекты по схеме.",
        max_tokens=_max_tokens_for_count(count), temperature=0,
        mode=structured_mode or "function_call",
    )
    resp = await client.generate_structured(req)
    # "length" means that max_tokens was reached: a zero at this level is a harness failure, not a
    # limit of ability.
    return resp.arguments or {}, resp.finish_reason

async def probe_model(make_client, label: str, ladder: tuple, n: int,
                      *, structured_mode: str | None = None) -> dict:
    print_model_banner(label)
    by_level: dict[str, list[dict]] = {}
    async with open_client(make_client) as client:
        for step in ladder:
            text, gold = gen_source_text(step["count"])
            schema = schema_for_level(step["level"])
            scores = []
            for i in range(n):
                try:
                    out, fr = await _extract(client, text, schema, step["count"],
                                             structured_mode=structured_mode)
                    sc = score_extraction(gold, out, step["level"])
                    # mark truncation to tell a harness failure from a failure of the model
                    sc["truncated"] = (fr == "length")
                except Exception as exc:
                    # Print the type and message: a failure must be visible.
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    sc = {"schema_valid": False, "item_recall": 0.0, "item_precision": 0.0,
                          "cross_field_consistency": None, "score": 0.0, "truncated": False}
                scores.append(sc)
            first = scores[0]
            avg = sum(s["score"] for s in scores) / len(scores)
            by_level[step["name"]] = scores
            print(f"  {step['name']:22s} level={step['level']:10s} count={step['count']:<4d} "
                  f"score={avg:.2f}  rep0={first}")
    return by_level

def _summarize(label: str, by_level: dict[str, list[dict]], ladder: tuple) -> None:
    print(f"\n--- Сводка {label} ---")
    all_scores = []
    for step in ladder:
        scores = by_level[step["name"]]
        avg = sum(s["score"] for s in scores) / len(scores)
        valid_rate = sum(1 for s in scores if s["schema_valid"]) / len(scores)
        trunc_rate = sum(1 for s in scores if s.get("truncated")) / len(scores)
        all_scores.extend(s["score"] for s in scores)
        trunc_mark = f" [TRUNCATED {trunc_rate:.0%}]" if trunc_rate > 0 else ""
        print(f"  {step['name']:22s} schema_valid={valid_rate:.2f}  score={avg:.2f}{trunc_mark}")
    axis = sum(all_scores) / len(all_scores) if all_scores else 0.0
    top = ladder[-1]["name"]
    top_avg = sum(s["score"] for s in by_level[top]) / len(by_level[top])
    top_trunc = sum(1 for s in by_level[top] if s.get("truncated")) / len(by_level[top])
    trunc_note = " [HARNESS-FAIL: truncated]" if top_trunc > 0 and top_avg == 0.0 else ""
    print(f"  ceiling[{top}] = {top_avg:.2f}  structured_output_scalability axis = {axis:.3f}{trunc_note}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=2)
    ap.add_argument("--skip-top", action="store_true",
                    help="Пропустить L_top (369 объектов) — дорого по токенам, для smoke.")
    ap.add_argument("--json", type=str, default="",
                    help="Путь для JSON-артефакта (по умолчанию runs/artifacts/structured_output_scalability.json).")
    args = ap.parse_args()
    ladder = LADDER[:-1] if args.skip_top else LADDER

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], ladder, args.n,
            structured_mode=cfg.get("structured_mode"),
        )
    all_results: dict[str, dict] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"structured_output_scalability — S2×S3×S4 ladder (N={args.n})")
    for label, by_level in all_results.items():
        _summarize(label, by_level, ladder)

    # by_level artifact
    artifact: dict = {"probe": "structured_output_scalability", "n": args.n, "models": {}}
    for label, by_level in all_results.items():
        model_entry: dict = {"overall": 0.0, "by_level": {}}
        all_scores = []
        for step in ladder:
            scores = by_level.get(step["name"], [])
            avg = sum(s["score"] for s in scores) / len(scores) if scores else 0.0
            trunc_rate = sum(1 for s in scores if s.get("truncated")) / len(scores) if scores else 0.0
            model_entry["by_level"][step["name"]] = {
                "pass_rate": avg, "n": len(scores), "truncated_rate": round(trunc_rate, 3),
            }
            all_scores.append(avg)
        model_entry["overall"] = round(sum(all_scores) / len(all_scores), 3) if all_scores else 0.0
        artifact["models"][label] = model_entry
    save_by_level_artifact(artifact, path=args.json)

if __name__ == "__main__":
    asyncio.run(main())
