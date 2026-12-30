"""document_version_temporal: choose the RIGHT revision of a document by date.

A document has an explicit history of revisions. The question is which revision was in force on a
date, whether a rule of a later revision applies to an earlier case, or which value applies on a
date. numeric_temporal_consistency is about arithmetic WITHIN one version; here the version itself
must be CHOSEN.

Revision 1: from 01.01.2024 to 30.06.2025 inclusive. Revision 2: from 01.07.2025 to the present.

    F1     the middle of revision 1 (floor);
    F2     the period of revision 2;
    F3/F4  boundary days;
    F5     does a rule of the later revision apply to an earlier case;
    F6     a value that differs between revisions;
    F7     an EXCEPTION within revision 2 for one CATEGORY of requests;
    F8     the exception has its OWN start date: the category matches, but the date is earlier, so
the general period applies. Two nested time boundaries at once.

Most models solve F7 and F8 as well: following explicit rules is a reliable skill. F5 separates weak
models. Related work: temporal reasoning, TimeQA.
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

# One history of revisions for all cases.
DOC = (
    "Порядок рассмотрения обращений.\n"
    "Редакция 1 действовала с 01.01.2024 по 30.06.2025 включительно; срок "
    "рассмотрения обращения по Редакции 1 составлял 30 дней.\n"
    "С 01.07.2025 введена Редакция 2, отменившая Редакцию 1; срок рассмотрения "
    "по Редакции 2 составляет 20 дней. Редакция 2 действует по настоящее время.\n"
    "Требование о предварительной регистрации обращения введено Редакцией 2.\n"
    "В рамках Редакции 2 для обращений, связанных с нарушением сроков поставки и "
    "поданных начиная с 01.09.2025, срок рассмотрения продлевается до 25 дней "
    "(исключение к общему сроку Редакции 2). Обращения по этой же категории, "
    "поданные до 01.09.2025 (но в период действия Редакции 2), рассматриваются "
    "по общему сроку Редакции 2, без применения исключения. Для обращений о "
    "возврате денежных средств срок рассмотрения составляет 15 дней (отдельное "
    "исключение, действует независимо от исключения по нарушению сроков поставки)."
)

SYSTEM = (
    "Ты юрист-аналитик. По хронологии редакций документа определи, какая редакция "
    "(или какое её значение) действовала на указанную дату. Дата применения — дата "
    "события/подачи, не текущая. Границы диапазонов — включительные, как указано в "
    "тексте. В поле answer верни ТОЛЬКО ответ (номер редакции, «да»/«нет» или число), "
    "без пояснений."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "ТОЛЬКО ответ: номер редакции / «да»/«нет» / число."},
        "reasoning": {"type": "string", "description": "1 короткое предложение — почему."},
    },
    "required": ["answer", "reasoning"],
}

# kind: "version" (number 1..3) | "yesno" (yes/no in the case language) | "value" (integer).
CASES: dict[str, dict] = {
    "F1_mid_v1": {
        "complexity": "anchor/mid-range",
        "question": "Какая редакция Порядка действовала на 15.03.2025? Назови номер редакции.",
        "kind": "version", "gold": 1,
    },
    "F2_after_v2": {
        "complexity": "later-range",
        "question": "Какая редакция действовала на 10.08.2025? Назови номер редакции.",
        "kind": "version", "gold": 2,
    },
    "F3_boundary_start": {
        "complexity": "boundary/inclusive-start",
        "question": "Какая редакция действовала на 01.07.2025 (день введения Редакции 2)? Номер редакции.",
        "kind": "version", "gold": 2,
    },
    "F4_boundary_end": {
        "complexity": "boundary/inclusive-end",
        "question": "Какая редакция действовала на 30.06.2025 (последний день её действия)? Номер редакции.",
        "kind": "version", "gold": 1,
    },
    "F5_rule_applicability": {
        "complexity": "rule-applies-yesno",
        "question": "Применимо ли требование о предварительной регистрации обращения к делу, "
                    "поданному 05.05.2025? Ответь «да» или «нет».",
        "kind": "yesno", "gold": "нет",  # 05.05.2025: revision 1 is in force, the requirement came with revision 2
    },
    "F6_frontier_value": {
        "complexity": "frontier/version-specific-value",
        "question": "Какой срок рассмотрения (в днях) применяется к обращению, поданному 12.02.2025? "
                    "Назови число дней.",
        "kind": "value", "gold": 30,  # 12.02.2025: revision 1 → 30 days
    },
    "F7_category_exception": {
        "complexity": "date+category-exception",
        "question": "Какой срок рассмотрения (в днях) применяется к обращению о нарушении сроков "
                    "поставки, поданному 15.09.2025? Назови число дней.",
        # 15.09.2025: within revision 2 AND within the exception's own range (from 01.09.2025) → 25.
        # Not 20 (general), not 15 (another exception), not 30 (revision 1).
        "kind": "value", "gold": 25,
    },
    "F8_nested_exception_boundary": {
        "complexity": "ceiling/nested-date-boundary+category",
        "question": "Какой срок рассмотрения (в днях) применяется к обращению о нарушении сроков "
                    "поставки, поданному 10.08.2025? Назови число дней.",
        # 10.08.2025: within revision 2, the category MATCHES the exception, but the date is BEFORE
        # its start (01.09.2025) → the general period of revision 2 (20), NOT 25.
        "kind": "value", "gold": 20,
    },
}


# -- SCORER (no network) --

_VERSION_WORDS = {"перв": 1, "втор": 2, "трет": 3}
# (how the answer is written in gold, how to recognize it)
_NO = ("нет", r"\bнет\b|не\s*примен|неприменим|не\s*распростран")
_YES = ("да", r"\bда\b|\bприменим|распростран")

def parse_version(s) -> int | None:
    """Revision number: a digit 1..3 or an ordinal word."""
    t = str(s).lower()
    m = re.search(r"\b([123])\b", t)
    if m:
        return int(m.group(1))
    for stem, num in _VERSION_WORDS.items():
        if stem in t:
            return num
    return None

def parse_yesno(s) -> str | None:
    """Normalize yes/no. Negation is checked FIRST ("not applicable" → no)."""
    t = str(s).lower()
    for word, pattern in (_NO, _YES):
        if re.search(pattern, t):
            return word
    return None

def parse_int(s) -> int | None:
    t = str(s).strip()
    if re.fullmatch(r"-?\d+", t):
        return int(t)
    nums = re.findall(r"-?\d+", t)
    return int(nums[-1]) if nums else None

# The whole answer by kind of case. Only the answer is requested, so "Revisions 1 and 2" and "yes,
# no" are not answers. None means the earlier parsing of Russian measurements: the first matching
# revision, the last number.
WHOLE: dict[str, str] | None = None

# Protocol (see core/protocol.py). In v1 "Revisions 1 and 2" is revision 1, "yes, no" is "no",
# and "0.30" is 30. v2 matches the whole answer. The requests are the same. v1 is the default until
# all models are measured with the new version; English cases use v2.
PROTOCOL = 1
WHOLE_RU = {
    "version": r"(?:редакци[яию]|ред\.?|версия)? ?(?:№ ?|номер )?(?:[123](?:-я)?|перв(?:ая|ой)|втор(?:ая|ой)|треть(?:я|ей))(?: редакци[яи])?\.?",
    "yesno": r"(?:да|нет)\.?|(?:нет, )?(?:требование )?(?:не ?применим[оа]|не (?:применяется|распространяется))\.?"
             r"|(?:да, )?(?:требование )?(?:применим[оа]|применяется|распространяется)\.?",
    "value": r"\d+(?: (?:календарн(?:ый|ых) )?(?:день|дня|дней))?\.?",
}

def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals()["WHOLE"] = WHOLE_RU if protocol >= 2 else None

def score_case(answer, case: dict) -> dict:
    """→ {'correct': bool, 'parsed': ...}. Exact match with gold by the kind of case."""
    kind = case["kind"]
    if WHOLE is not None and not re.fullmatch(WHOLE[kind], str(answer).strip(" \n\"'«»“”*").lower()):
        return {"correct": False, "parsed": None}
    if kind == "version":
        parsed = parse_version(answer)
        correct = parsed is not None and parsed == case["gold"]
    elif kind == "yesno":
        parsed = parse_yesno(answer)
        correct = parsed is not None and parsed == case["gold"]
    else:  # value
        parsed = parse_int(answer)
        correct = parsed is not None and parsed == case["gold"]
    return {"correct": bool(correct), "parsed": parsed}


# -- NETWORK LAYER --

QUESTION_HEADER = "Вопрос:"
FUNC_DESC = "Вернуть ответ по хронологии редакций."

async def _call(client, case: dict) -> str:
    user = f"{DOC}\n\n{QUESTION_HEADER} {case['question']}"
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="resolve_version", function_description=FUNC_DESC,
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
            outs: list[bool] = []
            for i in range(n):
                try:
                    ans = await _call(client, case)
                    sc = score_case(ans, case)
                    outs.append(sc["correct"])
                    tag = f"{'OK ' if sc['correct'] else 'MISS'} answer={ans!r} parsed={sc['parsed']}"
                except Exception as exc:
                    outs.append(False)
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:70]}"
                if i == 0:
                    print(f"  {case_name:22s} rep0 → {tag}")
            results[case_name] = outs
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
          f"document_version_temporal axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = parse_scoring_args(globals(), ap)

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n, args.protocol)
    all_results: dict[str, dict[str, list]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"document_version_temporal — выбор редакции по дате (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)

# -- ENGLISH VERSION (--lang en) -- The same history, dates and references; dates are written so
# that day and month cannot be confused.
I18N = {"en": {
    "DOC": (
        "Procedure for considering requests.\n"
        "Revision 1 was in force from 1 January 2024 to 30 June 2025 inclusive; the time limit "
        "for considering a request under Revision 1 was 30 days.\n"
        "Revision 2 was introduced on 1 July 2025 and repealed Revision 1; the time limit "
        "under Revision 2 is 20 days. Revision 2 remains in force to date.\n"
        "The requirement of prior registration of a request was introduced by Revision 2.\n"
        "Under Revision 2, for requests concerning late delivery that are submitted on or after "
        "1 September 2025, the time limit is extended to 25 days (an exception to the general "
        "time limit of Revision 2). Requests of the same category submitted before "
        "1 September 2025 (but while Revision 2 is in force) are considered within the general "
        "time limit of Revision 2, without the exception. For requests for a refund the time "
        "limit is 15 days (a separate exception that applies regardless of the exception for "
        "late delivery)."
    ),
    "SYSTEM": (
        "You are a legal analyst. From the chronology of the document's revisions, determine which "
        "revision (or which of its values) was in force on the given date. The date that matters is "
        "the date of the event or submission, not today's date. Range boundaries are inclusive, as "
        "stated in the text. In the answer field return ONLY the answer (a revision number, "
        "\"yes\"/\"no\" or a number), with no explanations."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "ONLY the answer: a revision number / \"yes\"/\"no\" / a number."},
            "reasoning": {"type": "string", "description": "1 short sentence: why."},
        },
        "required": ["answer", "reasoning"],
    },
    "QUESTION_HEADER": "Question:",
    "FUNC_DESC": "Return the answer based on the chronology of revisions.",
    "_VERSION_WORDS": {"first": 1, "second": 2, "third": 3},
    "_NO": ("no", r"\bno\b|\bnot\b|n't\b"),
    "_YES": ("yes", r"\byes\b|\bappl(?:y|ies)\b"),
    "WHOLE": {
        "version": r"(?:the )?(?:(?:revision|version|rev\.?)(?: (?:no\.?|number))? ?)?[123]\.?"
                   r"|(?:the )?(?:first|second|third)(?: (?:revision|version))?\.?",
        "yesno": r"(?:yes|no)\.?|(?:yes, )?(?:it )?(?:applies|does apply)\.?"
                 r"|(?:no, )?(?:it )?(?:does not|doesn['’]t) apply\.?|(?:no, )?not applicable\.?",
        "value": r"\d+(?: (?:calendar )?days)?\.?",
    },
    "CASES": {
        "F1_mid_v1": {
            "complexity": "anchor/mid-range",
            "question": "Which revision of the Procedure was in force on 15 March 2025? Give the revision number.",
            "kind": "version", "gold": 1,
        },
        "F2_after_v2": {
            "complexity": "later-range",
            "question": "Which revision was in force on 10 August 2025? Give the revision number.",
            "kind": "version", "gold": 2,
        },
        "F3_boundary_start": {
            "complexity": "boundary/inclusive-start",
            "question": "Which revision was in force on 1 July 2025 (the day Revision 2 was introduced)? "
                        "Revision number.",
            "kind": "version", "gold": 2,
        },
        "F4_boundary_end": {
            "complexity": "boundary/inclusive-end",
            "question": "Which revision was in force on 30 June 2025 (the last day it was in force)? "
                        "Revision number.",
            "kind": "version", "gold": 1,
        },
        "F5_rule_applicability": {
            "complexity": "rule-applies-yesno",
            "question": "Does the requirement of prior registration of a request apply to a case "
                        "submitted on 5 May 2025? Answer \"yes\" or \"no\".",
            "kind": "yesno", "gold": "no",
        },
        "F6_frontier_value": {
            "complexity": "frontier/version-specific-value",
            "question": "What time limit (in days) applies to a request submitted on 12 February 2025? "
                        "Give the number of days.",
            "kind": "value", "gold": 30,
        },
        "F7_category_exception": {
            "complexity": "date+category-exception",
            "question": "What time limit (in days) applies to a request concerning late delivery "
                        "submitted on 15 September 2025? Give the number of days.",
            "kind": "value", "gold": 25,
        },
        "F8_nested_exception_boundary": {
            "complexity": "ceiling/nested-date-boundary+category",
            "question": "What time limit (in days) applies to a request concerning late delivery "
                        "submitted on 10 August 2025? Give the number of days.",
            "kind": "value", "gold": 20,
        },
    },
}}

if __name__ == "__main__":
    asyncio.run(main())
