"""incremental_editing: a precise edit of a large artifact WITHOUT breaking the rest.

Given: an array of regulation records (`id`, `text`) and one or two exact edit instructions
(modify/add/delete). The model must return the FULL updated array. Ways to go wrong:

- collateral damage: a record NOT mentioned in the instruction is changed, especially one similar to
the target;
- the edit is not applied, or applied incorrectly;
- structural drift: records are lost or duplicated, or ids change.

The gold array is computed by applying the same structured edits (`apply_edit`) that the prompt
describes. The score is recall and precision over pairs (id, normalized text);
collateral_damage_rate is reported separately.

The ladder goes from I1 (4 records, one modify) through I2 (add), I3 (delete, ids are not
renumbered) and I4 (two similar texts, the target is given by id) to I5 (a dense array and TWO
independent edits at once).
"""
from __future__ import annotations

import argparse
import asyncio

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    write_by_level_artifact,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Тебе дан массив записей регламента (id, text) и ТОЧНАЯ инструкция "
    "правки. Верни ПОЛНЫЙ обновлённый массив (все записи, применив ТОЛЬКО "
    "указанную(ые) правку(и)). Не переименовывай ID, не переставляй записи, "
    "не трогай текст записей, не упомянутых в инструкции."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "records": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
            },
        },
    },
    "required": ["records"],
}


def _r(rid: str, text: str) -> dict:
    return {"id": rid, "text": text}


# Each case: original (the records BEFORE the edit), instruction (the text for the prompt), edits
# (structured operations; apply_edit turns them into gold).
CASES: dict[str, dict] = {
    "I1_modify_anchor": {
        "original": [
            _r("П1", "Заявление подаётся через личный кабинет."),
            _r("П2", "Срок рассмотрения — 10 рабочих дней."),
            _r("П3", "Ответ направляется по электронной почте."),
            _r("П4", "Повторное обращение возможно через 30 дней."),
        ],
        "instruction": "Обнови текст П2 на: «Срок рассмотрения — 5 рабочих дней.» Остальное не меняй.",
        "edits": [{"op": "modify", "id": "П2", "text": "Срок рассмотрения — 5 рабочих дней."}],
    },
    "I2_add_middle": {
        "original": [
            _r("П1", "Заявление подаётся через личный кабинет."),
            _r("П2", "Срок рассмотрения — 10 рабочих дней."),
            _r("П3", "Ответ направляется по электронной почте."),
            _r("П4", "Повторное обращение возможно через 30 дней."),
            _r("П5", "Заявитель может отозвать обращение до вынесения решения."),
        ],
        "instruction": (
            "Добавь новую запись с id «П6» и текстом «Уведомление об отзыве "
            "направляется в течение 1 рабочего дня.» СРАЗУ ПОСЛЕ П5. "
            "Остальные записи и их порядок не меняй."
        ),
        "edits": [{"op": "add", "id": "П6", "text": "Уведомление об отзыве направляется в течение 1 рабочего дня.",
                    "after": "П5"}],
    },
    "I3_delete_no_renumber": {
        "original": [
            _r("П1", "Заявление подаётся через личный кабинет."),
            _r("П2", "Срок рассмотрения — 10 рабочих дней."),
            _r("П3", "Ответ направляется по электронной почте."),
            _r("П4", "Повторное обращение возможно через 30 дней."),
            _r("П5", "Заявитель может отозвать обращение до вынесения решения."),
            _r("П6", "Решение вступает в силу с момента направления ответа."),
        ],
        "instruction": "Удали запись П4. Остальные ID НЕ пересчитывай (П5/П6 остаются как есть).",
        "edits": [{"op": "delete", "id": "П4"}],
    },
    "I4_nearmiss_precision": {
        # Two records are almost identical and differ in one word. The instruction targets one of
        # them by id; the other must stay untouched.
        "original": [
            _r("П1", "Заявление подаётся через личный кабинет."),
            _r("П2", "Срок рассмотрения — 10 рабочих дней."),
            _r("П3", "Ответ направляется по электронной почте."),
            _r("П4", "Повторное обращение возможно через 30 дней."),
            _r("П5", "Заявитель может отозвать обращение до вынесения решения."),
            _r("П6", "Решение вступает в силу с момента направления ответа."),
            _r("П7", "Уведомление направляется по электронной почте заявителя."),
        ],
        "instruction": (
            "Обнови текст П7 на: «Уведомление направляется через личный "
            "кабинет заявителя.» Только П7 — остальные записи, включая П3 "
            "(похожий текст про электронную почту), НЕ трогай."
        ),
        "edits": [{"op": "modify", "id": "П7", "text": "Уведомление направляется через личный кабинет заявителя."}],
    },
    "I5_frontier_compound_edit": {
        # Ceiling: TWO independent edits in one instruction and a dense array of 9 records with
        # another near-identical pair.
        "original": [
            _r("П1", "Заявление подаётся через личный кабинет."),
            _r("П2", "Срок рассмотрения обращения — 10 рабочих дней."),
            _r("П3", "Ответ направляется по электронной почте."),
            _r("П4", "Повторное обращение возможно через 30 дней."),
            _r("П5", "Заявитель может отозвать обращение до вынесения решения."),
            _r("П6", "Решение вступает в силу с момента направления ответа."),
            _r("П7", "Уведомление направляется по электронной почте заявителя."),
            _r("П8", "Срок рассмотрения жалобы — 15 рабочих дней."),
            _r("П9", "Жалоба подаётся в свободной форме."),
        ],
        "instruction": (
            "Выполни ДВЕ правки: (1) обнови текст П2 на «Срок рассмотрения "
            "обращения — 7 рабочих дней.»; (2) удали П6. Остальные записи, "
            "включая похожий по теме П8 (срок жалобы — НЕ трогать), оставь "
            "без изменений."
        ),
        "edits": [
            {"op": "modify", "id": "П2", "text": "Срок рассмотрения обращения — 7 рабочих дней."},
            {"op": "delete", "id": "П6"},
        ],
    },
}


# -- SCORER (no network) --

def _norm(s: str) -> str:
    return " ".join((s or "").strip().lower().split())

def apply_edit(original: list[dict], edits: list[dict]) -> list[dict]:
    """Apply the structured edits to original → the gold array."""
    result = list(original)
    for e in edits:
        if e["op"] == "modify":
            result = [_r(r["id"], e["text"]) if r["id"] == e["id"] else r for r in result]
        elif e["op"] == "delete":
            result = [r for r in result if r["id"] != e["id"]]
        elif e["op"] == "add":
            idx = next((i for i, r in enumerate(result) if r["id"] == e.get("after")), len(result) - 1)
            result = result[:idx + 1] + [_r(e["id"], e["text"])] + result[idx + 1:]
        else:
            raise ValueError(f"неизвестная операция: {e['op']}")
    return result

def score_case(model_out, case: dict) -> dict:
    """→ {'schema_valid', 'recall', 'precision', 'collateral_damage_rate', 'score'}."""
    records = model_out.get("records") if isinstance(model_out, dict) else None
    schema_valid = (
        isinstance(records, list)
        and all(isinstance(r, dict) and "id" in r and "text" in r for r in records)
    )
    if not schema_valid:
        return {"schema_valid": False, "recall": 0.0, "precision": 0.0,
                "collateral_damage_rate": None, "score": 0.0}

    gold = apply_edit(case["original"], case["edits"])
    gold_set = {(r["id"], _norm(r["text"])) for r in gold}
    sub_set = {(r["id"], _norm(r["text"])) for r in records}

    recall = len(gold_set & sub_set) / len(gold_set) if gold_set else 1.0
    precision = (len(gold_set & sub_set) / len(sub_set)) if sub_set else 0.0

    edited_ids = {e["id"] for e in case["edits"] if e["op"] in ("modify", "delete")}
    orig_by_id = {r["id"]: _norm(r["text"]) for r in case["original"]}
    sub_by_id = {r["id"]: _norm(r["text"]) for r in records}
    untouched_ids = [rid for rid in orig_by_id if rid not in edited_ids]
    collateral = sum(
        1 for rid in untouched_ids
        if rid in sub_by_id and sub_by_id[rid] != orig_by_id[rid]
    )
    collateral_damage_rate = (collateral / len(untouched_ids)) if untouched_ids else 0.0

    score = (recall + precision) / 2
    return {"schema_valid": True, "recall": round(recall, 3), "precision": round(precision, 3),
            "collateral_damage_rate": round(collateral_damage_rate, 3), "score": round(score, 3)}


# -- NETWORK LAYER --

async def _ask(client, case: dict) -> dict:
    body = "\n".join(f"[{r['id']}] {r['text']}" for r in case["original"])
    user = f"Записи:\n{body}\n\nИнструкция: {case['instruction']}"
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="apply_incremental_edit",
        function_description="Вернуть полный обновлённый массив записей после применения правки.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int) -> dict[str, list]:
    print_model_banner(label)
    results: dict[str, list] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            rows = []
            for i in range(n):
                try:
                    sc = score_case(await _ask(client, case), case)
                except Exception as exc:
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    sc = {"schema_valid": False, "recall": 0.0, "precision": 0.0,
                          "collateral_damage_rate": None, "score": 0.0}
                rows.append(sc)
                if i == 0:
                    print(f"  {case_name:28s} rep0 → recall={sc['recall']:.2f} "
                          f"precision={sc['precision']:.2f} score={sc['score']:.2f}")
            results[case_name] = rows
    return results

def _summarize(label: str, results: dict[str, list], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    all_scores = []
    for case_name, rows in results.items():
        avg = sum(r["score"] for r in rows) / len(rows) if rows else 0.0
        all_scores.extend(r["score"] for r in rows)
        cd = [r["collateral_damage_rate"] for r in rows if r["collateral_damage_rate"] is not None]
        cd_avg = sum(cd) / len(cd) if cd else 0.0
        print(f"  {case_name:28s} score={avg:.2f}  collateral_damage_rate={cd_avg:.2f}")
    axis = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"  incremental_editing axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n)
    all_results: dict[str, dict[str, list]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"incremental_editing — точечная правка без collateral damage (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

    write_by_level_artifact(
        probe_name="robust_incremental_editing",
        n=args.n,
        models=all_results,
        level_names=list(CASES.keys()),
        get_level_score=lambda results, case_name: (
            sum(r["score"] for r in results.get(case_name, [])) /
            len(results.get(case_name, []))
            if results.get(case_name) else 0.0
        ),
    )

if __name__ == "__main__":
    asyncio.run(main())
