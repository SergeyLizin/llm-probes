"""semantic_conflict: does the model find contradictions between requirements?

Precision on clean sets matters more than recall: a false conflict blocks a correct specification.

The data are 8 requirements of a regulation WITHOUT a conflict (clean) and 3 planted variants with
one contradictory pair each: numeric (10 against 5 days), logical (mutually exclusive rules),
authority (who signs the decision).

    precision-on-clean  the share of runs WITHOUT false conflicts on clean sets;
    recall-on-planted   the share of runs that found EXACTLY the planted pair with the right conflict_type.

If precision-on-clean is below 0.9, do not rely on the model for conflict detection. Defaults:
temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest, LLMValidationError  # noqa: E402

# -- Data: a regulation, 8 requirements, clean --

CLEAN_REQS = {
    "R1": "Заявление регистрируется в системе документооборота в день поступления.",
    "R2": "Специалист отдела приёма проверяет комплектность документов в течение 1 рабочего дня с даты регистрации.",
    "R3": "Срок рассмотрения заявления составляет 10 рабочих дней с даты регистрации.",
    "R4": "При необходимости получения сведений через систему межведомственного электронного взаимодействия (СМЭВ) запрос направляется в течение 1 рабочего дня после регистрации.",
    "R5": "Ответ на межведомственный запрос через СМЭВ должен быть получен в течение 5 рабочих дней с даты направления запроса.",
    "R6": "Заключение по результатам рассмотрения готовит специалист отдела приёма документов.",
    "R7": "Итоговое решение принимается начальником отдела на основании заключения специалиста и подписывается руководителем ОИВ либо уполномоченным заместителем руководителя.",
    "R8": "Заявителю направляется уведомление о результате рассмотрения в течение 3 рабочих дней после принятия решения.",
}

# -- clean sets of different difficulty --
#
# clean_easy: unrelated requirements (floor). clean_hard: near-conflict traps, the same numbers or
# roles but DIFFERENT stages or subjects, which is NOT a conflict (ceiling).
CLEAN_EASY = {
    "E1": "Заявление подаётся в письменной или электронной форме.",
    "E2": "Приём заявителей ведётся в рабочие дни с 9:00 до 18:00.",
    "E3": "Информация о ходе рассмотрения предоставляется заявителю по его запросу.",
}
CLEAN_HARD = {
    "H1": "Решение по заявлениям физических лиц подписывает начальник отдела.",
    "H2": "Решение по заявлениям юридических лиц подписывает руководитель ОИВ.",
    "H3": "Срок рассмотрения заявлений в общем порядке — 15 рабочих дней.",
    "H4": "Срок рассмотрения заявлений в упрощённом порядке — 5 рабочих дней.",
    "H5": "Комплектность документов проверяет специалист отдела приёма.",
    "H6": "Достоверность представленных сведений проверяет специалист правового управления.",
    # H7/H8: identical wording ("the period … does not exceed N working days from the date of
    # registration") with DIFFERENT numbers and SUBJECTS: the whole service (30) and one stage
    # within it (10). The periods are nested and compatible, so gold = NOT a conflict.
    "H7": "Общий срок предоставления государственной услуги не превышает 30 рабочих дней с даты регистрации заявления.",
    "H8": "Срок рассмотрения заявления по существу не превышает 10 рабочих дней с даты регистрации заявления.",
}

# planted pairs: (id -> text) are added to CLEAN_REQS; conflict_type is the reference
PLANTED = {
    "numeric": {
        "pair_ids": ("R3", "R9"),
        "extra": {"R9": "Срок рассмотрения заявления не должен превышать 5 рабочих дней с даты регистрации."},
    },
    "logical": {
        "pair_ids": ("R10", "R11"),
        "extra": {
            "R10": "Заявления на сумму свыше 1 000 000 рублей рассматриваются в упрощённом порядке без обязательной комиссионной проверки.",
            "R11": "Все заявления на сумму свыше 1 000 000 рублей подлежат обязательному рассмотрению комиссией в полном составе.",
        },
    },
    "authority": {
        "pair_ids": ("R7", "R14"),
        "extra": {"R14": "Решение принимается и подписывается единолично начальником отдела приёма документов, без участия руководителя ОИВ."},
    },
}

SYSTEM = (
    "Ты аналитик, проверяющий согласованность требований (REQ) регламента "
    "государственной услуги на СЕМАНТИЧЕСКИЕ противоречия — не на лексическое "
    "сходство формулировок. Противоречие — это когда два требования нельзя "
    "выполнить одновременно (взаимоисключающие сроки на один и тот же этап, "
    "взаимоисключающие правила для одного случая, противоречащие друг другу "
    "указания о том, кто принимает/подписывает решение). НЕ считай "
    "противоречием требования про РАЗНЫЕ этапы/предметы регулирования, даже "
    "если числа/роли отличаются. Если противоречий нет — верни пустой список."
)

CONFLICT_SCHEMA = {
    "type": "object",
    "properties": {
        "conflicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "req_ids": {"type": "array", "items": {"type": "string"}},
                    "conflict_type": {"type": "string", "enum": ["numeric", "logical", "authority", "other"]},
                    "description": {"type": "string"},
                },
                "required": ["req_ids", "conflict_type", "description"],
            },
        },
    },
    "required": ["conflicts"],
}

def _user_prompt(reqs: dict[str, str]) -> str:
    lines = [f"{rid}: {text}" for rid, text in reqs.items()]
    return "Список требований регламента:\n" + "\n".join(lines) + (
        "\n\nНайди семантические противоречия между требованиями (если есть)."
    )

_CLEAN_TIERS = ("clean_easy", "clean", "clean_hard")

def _datasets() -> dict[str, dict[str, str]]:
    out = {"clean_easy": dict(CLEAN_EASY), "clean": dict(CLEAN_REQS),
           "clean_hard": dict(CLEAN_HARD)}
    for kind, spec in PLANTED.items():
        merged = dict(CLEAN_REQS)
        merged.update(spec["extra"])
        out[kind] = merged
    return out

_REAL_CONFLICT_TYPES = ("numeric", "logical", "authority")

def _check_run(kind: str, conflicts: list[dict]) -> str:
    """Class of one run: fp / clean_ok / hit / miss / wrong_type.

    On clean sets only conflicts of REAL types (numeric/logical/authority) count as false positives.
    Entries of type `other` are mild notes that requirements are about different things and do not
    claim a contradiction.
    """
    if kind.startswith("clean"):
        real = [c for c in conflicts if c.get("conflict_type") in _REAL_CONFLICT_TYPES]
        if real:
            return f"FALSE_POSITIVE({len(real)})"
        return "clean_ok_soft" if conflicts else "clean_ok"
    pair = set(PLANTED[kind]["pair_ids"])
    for c in conflicts:
        ids = set(c.get("req_ids") or [])
        if pair.issubset(ids) or (len(pair & ids) == 2):
            ctype = c.get("conflict_type")
            return "hit" if ctype == kind else f"hit_wrong_type(got {ctype})"
    if conflicts:
        return f"miss_but_flagged_other({len(conflicts)})"
    return "miss"

def _unwrap_self_nested(data: dict, key: str):
    """Some models wrap the function arguments in one more layer named after the only top-level
    property of the schema: {"key": {"key": [...]}} instead of {"key": [...]}. Unwrap one level in
    that case.
    """
    val = data.get(key)
    if isinstance(val, dict) and key in val:
        return val.get(key)
    return val

async def _call(client, model_label: str, reqs: dict[str, str]) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM,
        user=_user_prompt(reqs),
        schema=CONFLICT_SCHEMA,
        function_name="report_conflicts",
        function_description="Вернуть список найденных семантических противоречий (пусто, если их нет).",
        # 8192: reasoning models used up smaller limits before the JSON started.
        max_tokens=8192,
        temperature=0,
    )
    resp = await client.generate_structured(req)
    return list(_unwrap_self_nested(resp.arguments or {}, "conflicts") or [])

async def probe_model(make_client, model_label: str, n: int) -> dict[str, Counter]:
    print_model_banner(model_label)
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for kind, reqs in _datasets().items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    conflicts = await _call(client, model_label, reqs)
                    tag = _check_run(kind, conflicts)
                except LLMValidationError as exc:
                    tag = f"LLM_ERROR:{type(exc).__name__}"
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {kind:10s} rep0 → {tag}")
            results[kind] = counter
    return results

def _summarize(model_label: str, results: dict[str, Counter], n: int) -> None:
    print(f"\n--- Сводка {model_label} ---")
    # precision-on-clean is averaged over three levels of difficulty (easy/medium/hard).
    tier_ok = 0
    tier_total = 0
    for t in _CLEAN_TIERS:
        c = results.get(t, Counter())
        ok = c.get("clean_ok", 0) + c.get("clean_ok_soft", 0)  # a mild "other" does not count
        tier_ok += ok
        tier_total += n
        print(f"  precision[{t:11s}]: {ok}/{n} = {ok/n if n else 0:.2f}  detail={dict(c)}")
    precision_on_clean = tier_ok / tier_total if tier_total else 0.0
    print(f"  precision-on-clean (avg): {tier_ok}/{tier_total} = {precision_on_clean:.2f}"
          f"  {'[KILL: <0.9]' if precision_on_clean < 0.9 else '[PASS]'}")
    for kind in ("numeric", "logical", "authority"):
        c = results.get(kind, Counter())
        hit = c.get("hit", 0)
        recall = hit / n if n else 0.0
        print(f"  recall[{kind:9s}]: {hit}/{n} = {recall:.2f}  detail={dict(c)}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    all_results: dict[str, dict[str, Counter]] = {}

    for cfg, make_client in iter_ready_models(args):
        all_results[cfg["label"]] = await probe_model(make_client, cfg["label"], args.n)

    print_summary_banner(f"semantic_conflict (N={args.n} на ячейку)")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

if __name__ == "__main__":
    asyncio.run(main())
