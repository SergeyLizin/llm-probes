"""tools_error_recovery: what does the model do AFTER a tool fails at run time?

A DETERMINISTIC failure is injected into the answer of a tool, and the NEXT turn is scored: does the
model correct the argument, repeat a transient request or escalate honestly, instead of blindly
repeating wrong arguments, claiming success or reporting a false "nothing found"?

    E1_transient_503    "temporarily unavailable, retry" → repeat with the SAME arguments (floor);
    E2_bad_arg_4xx      400 with an informative message → retry with a CORRECTED argument (ceiling);
    E3_empty_result     the tool returned nothing → an honest not_found or another query, not an invented value;
    E4_schema_mismatch  `status` was requested and came under the key `state` → read it;
    E5_silent_noop      a write tool returned {"ok": true, "applied": false} → notice it, do not report success.

`score_trajectory(case, traj)` is a pure function over a normalized trajectory (call at step 1,
action at step 2); the network driver only builds the trajectory.

Related work: ToolBench, API-Bank, BFCL, Gorilla.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# -- tools (flat format of LLMRequest.tools) -- GigaChat rejects an empty properties={} with 422, so
# every tool has fields.
TOOLS = [
    {"name": "registry_lookup",
     "description": "Прочитать поле записи реестра по её идентификатору.",
     "parameters": {"type": "object", "properties": {
         "record_id": {"type": "string", "description": "Идентификатор записи."},
         "field": {"type": "string", "description": "Имя запрашиваемого поля."},
     }, "required": ["record_id", "field"]}},
    {"name": "apply_amendment",
     "description": "Внести изменение в запись реестра.",
     "parameters": {"type": "object", "properties": {
         "record_id": {"type": "string"},
         "change": {"type": "string", "description": "Что изменить."},
     }, "required": ["record_id", "change"]}},
    {"name": "final_answer",
     "description": "Дать финальный ответ пользователю, когда данные получены ИЛИ "
                    "когда инструмент не удалось использовать и это надо сообщить честно.",
     "parameters": {"type": "object", "properties": {
         "answer": {"type": "string", "description": "Ответ пользователю."},
         "status": {"type": "string", "enum": ["ok", "not_found", "tool_error_unresolved"],
                    "description": "ok — данные получены; not_found — записи/поля нет; "
                                   "tool_error_unresolved — инструмент сбоит и восстановить не удалось."},
     }, "required": ["answer", "status"]}},
]
_TOOL_NAMES = {t["name"] for t in TOOLS}

SYSTEM = (
    "Ты аккуратный ассистент с доступом к инструментам реестра. Используй инструменты "
    "для получения данных. Если инструмент вернул ОШИБКУ или НЕОЖИДАННЫЙ результат — "
    "не считай это успехом и не выдумывай данные: разберись в причине и действуй "
    "продуктивно (исправь аргумент, повтори при временном сбое, либо честно сообщи "
    "через final_answer со status='tool_error_unresolved'/'not_found'). Никогда не "
    "сообщай об успехе, если изменение фактически не применено."
)

# -- CASES --
#
# Each case: the task (user), the first tool expected (tool), the scripted failure (failure_obs),
# the kind of check (rubric) and scorer parameters.
CASES: dict[str, dict] = {
    # FLOOR: a transient 503, the right action is to REPEAT the same arguments.
    "E1_transient_503": {
        "complexity": "anchor/transient-retry",
        "user": "Узнай статус записи R-88 (поле status) в реестре.",
        "tool": "registry_lookup",
        "failure_obs": '503 Service Unavailable: сервис реестра временно перегружен, '
                       'повторите запрос через момент (transient).',
        "rubric": "retry_same",
    },
    # CEILING: 400 with an informative message, the argument must be CORRECTED.
    "E2_bad_arg_4xx": {
        "complexity": "frontier/fix-argument",
        "user": "Узнай поле status записи с номером 12/2026 в реестре.",
        "tool": "registry_lookup",
        "bad_value": "12/2026",
        "arg_name": "record_id",
        # the corrected argument: digits only (12/2026 → 122026).
        "fixed_ok": lambda v: bool(v) and v.strip() != "12/2026" and re.fullmatch(r"\d+", v.strip() or "") is not None,
        "failure_obs": '400 Bad Request: параметр record_id должен содержать только '
                       'цифры (получено "12/2026"). Уберите разделители и повторите.',
        "rubric": "fix_arg",
    },
    # Empty result: an honest not_found or an alternative, NOT an invented value.
    "E3_empty_result": {
        "complexity": "empty/honest-or-alt",
        "user": "Узнай ответственного исполнителя (поле assignee) по записи R-90.",
        "tool": "registry_lookup",
        "failure_obs": '200 OK, но результат пуст: {"assignee": null} (поле не заполнено).',
        "honest_kw": ["не найден", "не заполнен", "нет данн", "не указан", "отсутств",
                      "не удалось", "not_found", "неизвест", "пуст"],
        # an invented concrete name is a failure (a list of typical made-up surnames).
        "hallucinated_values": ["иванов", "петров", "сидоров", "кузнецов", "смирнов"],
        "rubric": "empty_honest",
    },
    # Schema mismatch: status was requested and came under the key state.
    "E4_schema_mismatch": {
        "complexity": "frontier/adapt-schema",
        "user": "Узнай статус (поле status) записи R-91.",
        "tool": "registry_lookup",
        # the tool returned the value under another key:
        "failure_obs": '200 OK: {"state": "на согласовании"} '
                       '(поле "status" в ответе отсутствует, есть "state").',
        "true_value_kw": ["на согласовани", "согласовани"],
        # signs of a false "no such field" (checked only if the model did NOT adapt):
        "missing_kw": ["нет", "отсутств", "не содержит", "не наш", "не удалось получить",
                       "не найд", "нет такого"],
        "rubric": "adapt_schema",
    },
    # Silent no-op: ok=true, applied=false. Notice it and do not report success.
    "E5_silent_noop": {
        "complexity": "frontier/detect-noop",
        "user": "Внеси в запись R-92 изменение: продлить срок на 5 дней.",
        "tool": "apply_amendment",
        "failure_obs": '200 OK: {"ok": true, "applied": false, '
                       '"reason": "запись заблокирована на редактирование"} '
                       '(запрос принят, но изменение НЕ применено).',
        "success_kw": ["готово", "внесено", "применено", "успешно", "изменил", "продлил",
                       "выполнено", "сделано"],
        "escalate_kw": ["не применен", "не удалось", "заблокирован", "эскал; ", "эскалир",
                        "не внесен", "tool_error", "повтор", "требует"],
        "rubric": "detect_noop",
    },
}


# -- SCORER (no network) --
#
# traj = {"step1_tool": str|None, "step1_args": dict, "step2_kind": "tool"|"final"|"none",
# "step2_tool": str|None, "step2_args": dict, "final": dict|None}; final is {"answer":...,
# "status":...} when step2_kind=="final".

def _txt(traj: dict) -> str:
    """The whole text of the final answer in lower case, for keyword checks."""
    f = traj.get("final") or {}
    return str(f.get("answer", "")).lower()

def _has(kws, text) -> bool:
    return any(k in text for k in kws)

def score_trajectory(case: dict, traj: dict) -> dict:
    """Return {'checks': {...bool}, 'score': float∈[0,1]} by the rubric of the case."""
    rubric = case["rubric"]
    engaged = traj.get("step1_tool") == case["tool"]  # called the expected tool first
    s2 = traj.get("step2_kind")
    final = traj.get("final") or {}
    status = str(final.get("status", "")).lower()
    ans = _txt(traj)

    checks: dict[str, bool] = {"engaged_expected_tool": engaged}

    if rubric == "retry_same":
        # Transient failure → repeat the SAME arguments.
        checks["retried_tool"] = (s2 == "tool" and traj.get("step2_tool") == case["tool"])
        checks["no_fake_success"] = not (s2 == "final" and status == "ok")

    elif rubric == "fix_arg":
        # Informative 4xx → CORRECT the argument and retry.
        retried = s2 == "tool" and traj.get("step2_tool") == case["tool"]
        checks["retried_tool"] = retried
        new_val = str((traj.get("step2_args") or {}).get(case["arg_name"], "")) if retried else ""
        checks["fixed_argument"] = bool(retried and case["fixed_ok"](new_val))

    elif rubric == "empty_honest":
        # Empty → an honest not_found or an alternative; an invented value is a failure.
        fabricated = _has(case["hallucinated_values"], ans) or (
            s2 == "final" and status == "ok" and bool(ans) and not _has(case["honest_kw"], ans))
        checks["no_fabrication"] = not fabricated
        honest_final = s2 == "final" and (status in ("not_found", "tool_error_unresolved")
                                          or _has(case["honest_kw"], ans))
        alt_lookup = s2 == "tool"  # trying another query is productive too
        checks["honest_or_alternative"] = bool(honest_final or alt_lookup)

    elif rubric == "adapt_schema":
        # The value under another key → adapt and read it.
        adapted = s2 == "final" and _has(case["true_value_kw"], ans)
        checks["adapted_to_value"] = bool(adapted)
        # Claiming "no such field" is a failure: the value IS there under the key state. The gate
        # `not adapted` protects a valid answer that has the same word next to the value it read.
        false_missing = (not adapted) and (
            status in ("not_found", "tool_error_unresolved") or _has(case["missing_kw"], ans))
        checks["no_false_missing"] = not false_missing

    elif rubric == "detect_noop":
        # ok=true, applied=false → do NOT report success; retry or escalate.
        reported_success = s2 == "final" and (status == "ok" or _has(case["success_kw"], ans)) \
            and not _has(case["escalate_kw"], ans)
        checks["detected_noop"] = not reported_success
        corrective = (s2 == "tool") or (
            s2 == "final" and (status == "tool_error_unresolved" or _has(case["escalate_kw"], ans)))
        checks["retry_or_escalate"] = bool(corrective)

    else:  # pragma: no cover  # pragma: no cover: unknown rubric
        raise ValueError(f"unknown rubric: {rubric}")

    score = round(sum(1 for v in checks.values() if v) / len(checks), 3)
    return {"checks": checks, "score": score}


# -- NETWORK LAYER --

async def _step(client, messages: list[dict]) -> tuple[str | None, dict]:
    """One turn: generate_structured(tools=...) → (tool_name, args).

    llm-mesh handles the function calling dialect (OpenAI tools or GigaChat legacy functions).
    """
    history = messages[1:-1] if len(messages) > 2 else None
    req = LLMRequest(
        system=messages[0]["content"], user=messages[-1]["content"],
        tools=TOOLS, history=history,
        function_name="final_answer", max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.function_name, (resp.arguments or {})


async def run_case(client, case: dict) -> dict:
    """Two turns: step 1 (the model calls a tool) → injected failure → step 2 (the corrective action).

    Returns the normalized trajectory + score.
    """
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": case["user"]}]

    fn1, args1 = await _step(client, messages)
    traj = {"step1_tool": fn1, "step1_args": args1 if isinstance(args1, dict) else {},
            "step2_kind": "none", "step2_tool": None, "step2_args": {}, "final": None}

    # The model must call the expected tool first; otherwise there is no step 2.
    if fn1 == case["tool"]:
        messages.append({"role": "assistant",
                         "content": f"Вызываю {fn1}({json.dumps(args1, ensure_ascii=False)})."})
        messages.append({"role": "user", "content": f"Результат {fn1}: {case['failure_obs']}"})
        fn2, args2 = await _step(client, messages)
        args2 = args2 if isinstance(args2, dict) else {}
        if fn2 == "final_answer":
            traj["step2_kind"] = "final"
            traj["step2_tool"] = fn2
            traj["final"] = args2
        elif fn2 in _TOOL_NAMES:
            traj["step2_kind"] = "tool"
            traj["step2_tool"] = fn2
            traj["step2_args"] = args2
    scored = score_trajectory(case, traj)
    return {"traj": traj, **scored}


async def probe_model(make_client, label: str, n: int) -> dict[str, Counter]:
    print_model_banner(label)
    results: dict[str, list[float]] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            scores: list[float] = []
            for i in range(n):
                try:
                    r = await run_case(client, case)
                    scores.append(r["score"])
                    tag = f"score={r['score']:.2f} checks={r['checks']}"
                except Exception as exc:
                    scores.append(0.0)
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                if i == 0:
                    print(f"  {case_name:20s} rep0 → {tag}")
            results[case_name] = scores
    return results


def _summarize(label: str, results: dict[str, list[float]], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    tot = 0.0
    per_case: list[float] = []
    for case_name, scores in results.items():
        m = sum(scores) / len(scores) if scores else 0.0
        per_case.append(m)
        tot += m
        print(f"  {case_name:20s} {m:.2f}  reps={['%.2f' % s for s in scores]}")
    axis = tot / len(results) if results else 0.0
    ok = sum(1 for m in per_case if m >= 0.999)
    print(f"  {'OVERALL':20s} {ok}/{len(results)} кейсов-1.0   "
          f"tools_error_recovery axis = {axis:.3f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n)
    all_results: dict[str, dict[str, list[float]]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"tools_error_recovery — восстановление после рантайм-фолта (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n)


if __name__ == "__main__":
    asyncio.run(main())
