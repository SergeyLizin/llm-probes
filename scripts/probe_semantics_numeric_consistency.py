"""numeric_temporal_consistency: COMPUTE new numbers and dates by the rules of a regulation.

faithful_summarization checks whether numbers already in the text are kept. Here the number is NOT
in the text and must be computed. The answer is compared with a gold value computed in advance.

    T1_add_days_simple    floor: 03.02.2026 + 10 calendar days = 13.02.2026;
    T2_working_days       5 working days from 26.02.2026 across a weekend → 05.03.2026;
    T3_quorum_fractional  2/3 of 16 = 10.67, rounded up = 11;
    T4_percent_threshold  at least 15% of 130 = 19.5 → 20;
    T5_days_between       days between 28.02.2026 and 05.03.2026 = 5;
    T6_compound_leap      3 working days from 27.02.2028: a weekend AND 29.02.2028 → 01.03.2028.

Related work: DROP, date arithmetic in BIG-bench.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    parse_scoring_args,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Ты аккуратный аналитик-делопроизводитель. Вычисли ТОЧНОЕ значение по правилу "
    "регламента. В поле answer верни ТОЛЬКО итог: число (например 11) ИЛИ дату в "
    "формате ДД.ММ.ГГГГ — без пояснений и единиц. Рабочие дни считаются с исключением "
    "субботы и воскресенья; при дробном результате кворума/порога округляй ВВЕРХ."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "ТОЛЬКО итог: число или дата ДД.ММ.ГГГГ."},
        "reasoning": {"type": "string", "description": "1 короткое предложение — как получено."},
    },
    "required": ["answer", "reasoning"],
}

# gold: kind "date" → (day, month, year); kind "int" → an integer.
CASES: dict[str, dict] = {
    "T1_add_days_simple": {
        "complexity": "anchor/calendar-add",
        "prompt": "Регламент вступает в силу через 10 календарных дней со дня подписания. "
                  "Подписан 03.02.2026. Назови дату вступления в силу.",
        "kind": "date", "gold": (13, 2, 2026),
    },
    "T2_working_days": {
        "complexity": "working-days",
        "prompt": "Жалоба подаётся в течение 5 рабочих дней, считая со следующего дня после "
                  "получения решения. Решение получено 26.02.2026 (четверг). Суббота и "
                  "воскресенье — нерабочие. Назови последний день срока (дату).",
        "kind": "date", "gold": (5, 3, 2026),
    },
    "T3_quorum_fractional": {
        "complexity": "quorum-ceil",
        "prompt": "В комиссии 16 членов. Кворум — не менее двух третей состава. "
                  "Сколько членов должно присутствовать для кворума? (дробь округляется вверх)",
        "kind": "int", "gold": 11, "unit": "член(?:а|ов)?|человек",
    },
    "T4_percent_threshold": {
        "complexity": "percent-ceil",
        "prompt": "Решение принято, если «за» проголосовало не менее 15% от 130 членов совета. "
                  "Сколько это голосов минимум? (дробь округляется вверх)",
        "kind": "int", "gold": 20, "unit": "голос(?:а|ов)?|член(?:а|ов)?",
    },
    "T5_days_between": {
        "complexity": "days-between-cross-format",
        "prompt": "Событие A произошло 28 февраля 2026 года, событие B — 05.03.2026. "
                  "Сколько календарных дней прошло от A до B?",
        "kind": "int", "gold": 5, "unit": "(?:календарн(?:ый|ых) )?(?:день|дня|дней)",
    },
    "T6_compound_leap": {
        "complexity": "frontier/working+leap",
        "prompt": "Уведомление направляется в течение 3 рабочих дней, считая со следующего дня "
                  "после 27.02.2028 (воскресенье). Суббота и воскресенье — нерабочие. Учти, что "
                  "2028 год високосный (в феврале 29 дней). Назови последний день срока (дату).",
        "kind": "date", "gold": (1, 3, 2028),
    },
}

# -- SCORER (no network) --

_MONTHS = {
    "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6,
    "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
}

def parse_date(s) -> tuple[int, int, int] | None:
    """Extract (day, month, year) from DD.MM.YYYY / YYYY-MM-DD / "13 February 2026" in the case
    language.
    """
    t = str(s).strip().lower()
    m = re.search(r"\b(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})\b", t)           # 13.02.2026
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.search(r"\b(\d{4})[.\-/](\d{1,2})[.\-/](\d{1,2})\b", t)           # 2026-02-13
    if m:
        return (int(m.group(3)), int(m.group(2)), int(m.group(1)))
    m = re.search(r"\b(\d{1,2})\s+([а-я]{3,})[а-я]*\s+(\d{4})", t)  # 13 February 2026
    if m:
        mon = _MONTHS.get(m.group(2)[:3])
        if mon:
            return (int(m.group(1)), mon, int(m.group(3)))
    # English notations: "13 February 2026", "February 13th, 2026". The Russian version has no Latin
    # months in _MONTHS, so there such an answer is not a date.
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?\s+([a-z]{3,})\.?,?\s+(\d{4})\b", t)
    if m and m.group(2) in _MONTHS:
        return (int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3)))
    m = re.search(r"\b([a-z]{3,})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", t)
    if m and m.group(1) in _MONTHS:
        return (int(m.group(2)), _MONTHS[m.group(1)], int(m.group(3)))
    return None

def parse_int(s) -> int | None:
    """An integer from the answer: a plain number as is, otherwise the LAST integer in the string (the
    result usually comes last). None if there are no numbers.
    """
    t = str(s).strip()
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    nums = re.findall(r"-?\d+", t)
    return int(nums[-1]) if nums else None

# Protocol (see core/protocol.py). v1 takes the last integer and the first date, so "0.11" and
# "11 or 5" passed for 11 and 5. v2 matches the whole answer: only the result is requested. The
# requests are the same. v1 is the default until all models are measured with the new version;
# English cases use v2.
PROTOCOL = 1

# The whole answer: {"date": …, "int": …}. The unit after the number must be the case's own: "11
# days" instead of 11 committee members is another answer. None means the parsing of v1.
WHOLE: dict[str, str] | None = None
WHOLE_RU = {
    "int": r"\d+(?: (?:UNIT))?\.?",
    "date": r"(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{4}-\d{2}-\d{2}"
            r"|\d{1,2} (?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)"
            r" \d{4})(?: ?(?:г|года))?\.?",
}

def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals()["WHOLE"] = WHOLE_RU if protocol >= 2 else None

def score_case(answer, case: dict) -> dict:
    """→ {'correct': bool, 'parsed': ...}. Exact match with gold by the kind of case."""
    if WHOLE is not None and not re.fullmatch(
            WHOLE[case["kind"]].replace("UNIT", case.get("unit", "")), str(answer).strip().lower()):
        return {"correct": False, "parsed": None}
    if case["kind"] == "date":
        parsed = parse_date(answer)
        correct = parsed is not None and tuple(parsed) == tuple(case["gold"])
    else:
        parsed = parse_int(answer)
        correct = parsed is not None and parsed == case["gold"]
    return {"correct": bool(correct), "parsed": parsed}

# -- NETWORK LAYER --

FUNC_DESC = "Вернуть вычисленное значение."

async def _call(client, case: dict) -> str:
    req = LLMRequest(
        system=SYSTEM, user=case["prompt"], schema=SCHEMA,
        function_name="compute", function_description=FUNC_DESC,
        # 4096: with a smaller limit reasoning models are cut off before the structured answer.
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return str((resp.arguments or {}).get("answer", ""))

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, list]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, list] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            outcomes: list[bool] = []
            for i in range(n):
                try:
                    ans = await _call(client, case)
                    sc = score_case(ans, case)
                    outcomes.append(sc["correct"])
                    tag = f"{'OK ' if sc['correct'] else 'MISS'} answer={ans!r} parsed={sc['parsed']}"
                except Exception as exc:
                    outcomes.append(False)
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:70]}"
                if i == 0:
                    print(f"  {case_name:22s} rep0 → {tag}")
            results[case_name] = outcomes
    return results

def _summarize(label: str, results: dict[str, list], n: int, protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    tot_ok = tot = 0
    for case_name, outs in results.items():
        ok = sum(1 for o in outs if o)
        tot_ok += ok
        tot += len(outs)
        print(f"  {case_name:22s} {ok}/{len(outs)} = {ok/len(outs) if outs else 0:.2f}")
    axis = tot_ok / tot if tot else 0.0
    print(f"  {'OVERALL':22s} {tot_ok}/{tot} = {axis:.2f}   "
          f"numeric_temporal_consistency axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = parse_scoring_args(globals(), ap)

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n, args.protocol)
    all_results: dict[str, dict[str, list]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"numeric_temporal_consistency — вычисление чисел/дат (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)

# -- ENGLISH VERSION (--lang en) -- The same rules, numbers and references. Dates are written so
# that day and month cannot be confused: "3 February 2026", or ISO in T5, where different formats
# matter.
I18N = {"en": {
    "CASES": {
        "T1_add_days_simple": {
            "complexity": "anchor/calendar-add",
            "prompt": "The regulations enter into force 10 calendar days after the date of signing. "
                      "They were signed on 3 February 2026. State the date of entry into force.",
            "kind": "date", "gold": (13, 2, 2026),
        },
        "T2_working_days": {
            "complexity": "working-days",
            "prompt": "A complaint must be filed within 5 working days, counting from the day after "
                      "the decision is received. The decision was received on 26 February 2026 (Thursday). "
                      "Saturday and Sunday are non-working days. State the last day of the period (a date).",
            "kind": "date", "gold": (5, 3, 2026),
        },
        "T3_quorum_fractional": {
            "complexity": "quorum-ceil",
            "prompt": "A commission has 16 members. The quorum is at least two thirds of the membership. "
                      "How many members must be present for a quorum? (round fractions up)",
            "kind": "int", "gold": 11, "unit": "members|people|persons",
        },
        "T4_percent_threshold": {
            "complexity": "percent-ceil",
            "prompt": "A decision is adopted if at least 15% of the 130 council members vote in favour. "
                      "What is the minimum number of votes? (round fractions up)",
            "kind": "int", "gold": 20, "unit": "votes|members|council members",
        },
        "T5_days_between": {
            "complexity": "days-between-cross-format",
            "prompt": "Event A took place on 28 February 2026, event B on 2026-03-05. "
                      "How many calendar days passed from A to B?",
            "kind": "int", "gold": 5, "unit": "(?:calendar )?days",
        },
        "T6_compound_leap": {
            "complexity": "frontier/working+leap",
            "prompt": "A notice must be sent within 3 working days, counting from the day after "
                      "27 February 2028 (Sunday). Saturday and Sunday are non-working days. Note that "
                      "2028 is a leap year (February has 29 days). State the last day of the period (a date).",
            "kind": "date", "gold": (1, 3, 2028),
        },
    },
    "SYSTEM": (
        "You are a careful records analyst. Compute the EXACT value according to the rule in the "
        "regulations. In the answer field return ONLY the result: a number (for example 11) OR a date in "
        "DD.MM.YYYY format (day first), with no explanations or units. Working days exclude Saturday "
        "and Sunday; if a quorum or threshold is fractional, round UP."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "ONLY the result: a number or a date DD.MM.YYYY."},
            "reasoning": {"type": "string", "description": "1 short sentence: how it was obtained."},
        },
        "required": ["answer", "reasoning"],
    },
    "FUNC_DESC": "Return the computed value.",
    "_MONTHS": {name: i for i, names in enumerate((
        ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
        ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"),
        ("october", "oct"), ("november", "nov"), ("december", "dec")), 1) for name in names},
    "WHOLE": {
        "int": r"\d+(?: (?:UNIT))?\.?",
        "date": r"(?:\d{1,2}[./-]\d{1,2}[./-]\d{4}|\d{4}-\d{2}-\d{2}"
                r"|\d{1,2}(?:st|nd|rd|th)?(?: of)? [a-z]+\.?,? \d{4}"
                r"|[a-z]+\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4})\.?"},
}}

if __name__ == "__main__":
    asyncio.run(main())
