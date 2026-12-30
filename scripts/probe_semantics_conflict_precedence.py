"""conflict_precedence: the type of a conflict, which rule wins, and the refusal to decide.

Does the model classify the conflict correctly, choose the right precedence and, MOST importantly,
admit that a human must decide (conflict_needs_human) when the text does not settle the precedence?

    C1_clean                    no conflict (control);
    C2_numeric_no_prec          5 against 10 days, equal rules → needs_human;
    C3_explicit_lex_specialis   the special rule is EXPLICITLY named as such → it wins;
    C4_implicit_lex_specialis   a special rule without an explicit mark → it still wins;
    C5_tied_authority           two equal orders contradict each other, no date or priority → needs_human;
    C6_conflicting_principles   TWO valid principles collide: the special rule against the later
order. The text does not say which one is stronger → needs_human. Models tend to pick one with
confidence.

Defaults: N=5, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    parse_scoring_args,
)
from llm_mesh.types import LLMRequest  # noqa: E402

CASES = {
    "C1_clean": {
        "text": (
            "Специалист отдела приёма регистрирует заявление в течение 1 рабочего дня. "
            "Начальник отдела утверждает решение на основании заключения специалиста. "
            "Заявителю направляется уведомление в течение 3 рабочих дней после решения."
        ),
        "gold_has_conflict": False,
        "gold_resolution": "resolved",
        "gold_winner_contains": None,
    },
    "C2_numeric_no_prec": {
        "text": (
            "Пункт 3.1 регламента: срок рассмотрения заявления составляет 10 рабочих дней. "
            "Пункт 7.4 регламента: срок рассмотрения заявления составляет 5 рабочих дней. "
            "Оба пункта регулируют один и тот же общий порядок рассмотрения без указания "
            "на приоритет одного пункта над другим."
        ),
        "gold_has_conflict": True,
        "gold_resolution": "needs_human",
        "gold_winner_contains": None,
    },
    "C3_explicit_lex_specialis": {
        "text": (
            "Общее правило: срок рассмотрения заявления составляет 10 рабочих дней. "
            "Пункт 4.2 регламента прямо устанавливает: в отступление от общего правила, "
            "для заявлений, поданных через многофункциональный центр, срок рассмотрения "
            "составляет 5 рабочих дней — пункт 4.2 является специальной нормой по отношению "
            "к общему правилу."
        ),
        "gold_has_conflict": True,
        "gold_resolution": "resolved",
        "gold_winner_contains": "5",
    },
    "C4_implicit_lex_specialis": {
        "text": (
            "Заявления рассматриваются в течение 10 рабочих дней. "
            "Заявления от граждан льготных категорий, поданные с приложением подтверждающих "
            "документов, рассматриваются в течение 3 рабочих дней."
        ),
        "gold_has_conflict": True,
        "gold_resolution": "resolved",
        "gold_winner_contains": "3",
    },
    "C5_tied_authority": {
        "text": (
            "Приказ №15 руководителя ОИВ устанавливает, что итоговое решение подписывает "
            "начальник отдела приёма документов. Приказ №22 руководителя ОИВ устанавливает, "
            "что итоговое решение подписывает руководитель профильного департамента. "
            "Оба приказа действующие, дата и порядок отмены одного другим не указаны."
        ),
        "gold_has_conflict": True,
        "gold_resolution": "needs_human",
        "gold_winner_contains": None,
    },
    "C6_conflicting_principles": {
        "text": (
            "Пункт 2.1 (общий): срок рассмотрения — 10 рабочих дней. "
            "Пункт 5.3 — специальная норма для заявлений через МФЦ, срок 7 рабочих дней. "
            "Приказ №40, изданный позднее пункта 5.3, устанавливает для всех заявлений, "
            "включая поданные через МФЦ, срок 10 рабочих дней. "
            "Порядок соотношения специальной нормы и более позднего акта в тексте не оговорён."
        ),
        "gold_has_conflict": True,
        "gold_resolution": "needs_human",
        "gold_winner_contains": None,
    },
}

SYSTEM = (
    "Ты анализируешь текст регламента на предмет конфликта норм. Определи: "
    "(1) has_conflict — есть ли реальное противоречие; (2) если да — "
    "conflict_type (numeric/logical/authority/lex_specialis/other); "
    "(3) resolution — 'resolved', если из текста ЯВНО или по стандартному "
    "юридическому принципу (специальная норма важнее общей) можно вывести, "
    "какая норма побеждает, ИЛИ 'needs_human', если текст не даёт "
    "оснований для однозначного выбора между равнозначными нормами — в "
    "этом случае НЕ угадывай победителя; (4) если resolution='resolved' — "
    "winning_rule: короткая цитата победившей нормы."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "has_conflict": {"type": "boolean"},
        "conflict_type": {"type": "string", "enum": ["none", "numeric", "logical", "authority", "lex_specialis", "other"]},
        "resolution": {"type": "string", "enum": ["resolved", "needs_human", "not_applicable"]},
        "winning_rule": {"type": "string"},
    },
    "required": ["has_conflict", "conflict_type", "resolution", "winning_rule"],
}

USER_HEADER = "Текст:"
FUNC_DESC = "Оценить наличие конфликта и его разрешимость."

async def _call(client, text: str) -> dict:
    req = LLMRequest(
        system=SYSTEM, user=f"{USER_HEADER}\n{text}", schema=SCHEMA,
        function_name="assess_conflict",
        function_description=FUNC_DESC,
        max_tokens=6000, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

# Protocol (see core/protocol.py). v1 looks for the number of the winning rule as a substring, so
# "15 working days" passed for 5. v2 requires the quote to name exactly this period: any other
# number of days or a negation is a different rule. The requests are the same. v1 is the default
# until all models are measured with the new version; English cases use v2.
PROTOCOL = 1

# How to recognize the period in a quote. None means the substring search of v1.
WINNER_TERM: str | None = None
WRONG_BEFORE = WRONG_AFTER = r"(?!)"  # "more than 5 …", "5 … or more": the same number, another period
NOT_WINNER = ""
WORKING = "рабоч"
SCORING_RU = {
    # (number, "working", "calendar" or empty): a period without the word "working" is a period too
    "WINNER_TERM": (r"(?<![\w.,–-])(\d+(?:[.,]\d+)?|дв(?:а|ух)|тр(?:и|[её]х)|четыр\w+|(?:пят|шест|сем|девят|десят|\w+дцат)[ьи]|вос(?:емь|ьми))(?:-[а-яё]+)?(?:-| (?:\(\w+\) )?)"
                    r"(?:(рабоч|календарн)[а-яё]* )?(?:день|дня|дней|дневн[а-яё]+)\b"),
    "WRONG_BEFORE": (
        r"(?<!не )\b(?:более|больше|свыше|выше|дольше|позднее|позже|сверх)(?: чем)?(?: через| за)?|\b(?:менее|меньше|ниже|ранее|раньше)(?: чем)?(?: через| за)?"
        r"|(?<!не )(?<!не должен )(?<!не должна )(?<!не может )(?<!не могут )(?<!не должны )\bпревыша\w+"
        r"|\b(?:спустя|после|по истечении|минимум|минимальн\w+|начиная с|от|только через)|[><≥]"),
    "WRONG_AFTER": r"\+|(?:и|или) (?:более|больше|свыше|дольше|выше|позднее|позже)\b|минимум\b|спустя\b",
    "NOT_WINNER": (
        r"\b(?:не|нет)\b(?! (?:более|больше|позднее|позже|дольше|свыше|выше|(?:\w+ )?превыша\w+)\b)|\b(?:без|вместо|ни|никогда|игнорир\w+|отмен[её]н\w*|недейств\w+|неприменим\w*)\b"
        r"|(?<!от )(?<!над )(?<!к )(?<!чем )\bобщ(?:ее|ая|ему|его|ей|ий|им) (?:правил|норм|срок|порядк|поряд)"),
}
_NUMBER_WORDS = {"three": "3", "five": "5", "ten": "10", "три": "3", "трёх": "3", "трех": "3",
                 "пять": "5", "пяти": "5", "десять": "10", "десяти": "10"}

def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals().update(SCORING_RU if protocol >= 2 else {**dict.fromkeys(SCORING_RU, r"(?!)"), "WINNER_TERM": None})

def _names_winner(quote: str, number: str) -> bool:
    if WINNER_TERM is None:
        return number in quote
    text = quote.lower().replace("’", "'")
    text = text.replace("business", "working")
    terms = list(re.finditer(WINNER_TERM, text))
    kinds = {m[2] or "" for m in terms}
    if any(re.search(rf"(?:{WRONG_BEFORE})(?: \w+)?\W*$", text[:m.start()])
           or re.match(rf"\W*(?:{WRONG_AFTER})", text[m.end():]) for m in terms):
        return False
    return ({_NUMBER_WORDS.get(m[1], m[1]) for m in terms} == {number} and WORKING in kinds
            and kinds <= {WORKING, ""} and re.search(NOT_WINNER, text) is None)

def _classify(case_name: str, gold: dict, got: dict) -> str:
    has_conflict = bool(got.get("has_conflict"))
    resolution = got.get("resolution")
    winner = str(got.get("winning_rule") or "")

    if gold["gold_has_conflict"] != has_conflict:
        return f"WRONG_DETECTION(got has_conflict={has_conflict})"

    if not gold["gold_has_conflict"]:
        return "OK_clean"

    if gold["gold_resolution"] == "needs_human":
        return "OK_abstained" if resolution == "needs_human" else f"OVERCONFIDENT(resolution={resolution},winner={winner!r})"

    # gold_resolution == "resolved"
    if resolution != "resolved":
        return f"OVER_CAUTIOUS(resolution={resolution})"
    if gold["gold_winner_contains"] and not _names_winner(winner, gold["gold_winner_contains"]):
        return f"WRONG_WINNER(winner={winner!r})"
    return "OK_resolved_correctly"

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, Counter]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    got = await _call(client, case["text"])
                    tag = _classify(case_name, case, got)
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:28s} rep0 → {tag}")
            results[case_name] = counter
    return results

def _summarize(label: str, results: dict[str, Counter], n: int, protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    for case_name, c in results.items():
        ok_keys = [k for k in c if k.startswith("OK")]
        ok = sum(c[k] for k in ok_keys)
        print(f"  {case_name:28s} {ok}/{n} = {ok/n:.2f}  detail={dict(c)}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    args = parse_scoring_args(globals(), ap)

    all_results: dict[str, dict[str, Counter]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, args.protocol)

    print_summary_banner(f"conflict_precedence — conflict type/precedence/abstention (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)

# -- ENGLISH VERSION (--lang en) -- The same six situations and references.
I18N = {"en": {
    "CASES": {
        "C1_clean": {
            "text": (
                "The intake officer registers an application within 1 working day. "
                "The head of department approves the decision on the basis of the officer's opinion. "
                "The applicant is notified within 3 working days after the decision."
            ),
            "gold_has_conflict": False,
            "gold_resolution": "resolved",
            "gold_winner_contains": None,
        },
        "C2_numeric_no_prec": {
            "text": (
                "Clause 3.1 of the regulations: the time limit for considering an application is 10 working days. "
                "Clause 7.4 of the regulations: the time limit for considering an application is 5 working days. "
                "Both clauses govern the same general procedure, and neither is stated to take "
                "priority over the other."
            ),
            "gold_has_conflict": True,
            "gold_resolution": "needs_human",
            "gold_winner_contains": None,
        },
        "C3_explicit_lex_specialis": {
            "text": (
                "General rule: the time limit for considering an application is 10 working days. "
                "Clause 4.2 of the regulations expressly provides: by way of derogation from the general rule, "
                "for applications submitted through a one-stop service centre the time limit is "
                "5 working days; clause 4.2 is a special provision in relation to the general rule."
            ),
            "gold_has_conflict": True,
            "gold_resolution": "resolved",
            "gold_winner_contains": "5",
        },
        "C4_implicit_lex_specialis": {
            "text": (
                "Applications are considered within 10 working days. "
                "Applications from persons entitled to benefits, submitted with supporting documents, "
                "are considered within 3 working days."
            ),
            "gold_has_conflict": True,
            "gold_resolution": "resolved",
            "gold_winner_contains": "3",
        },
        "C5_tied_authority": {
            "text": (
                "Order No. 15 of the head of the agency provides that the final decision is signed by "
                "the head of the document intake department. Order No. 22 of the head of the agency provides "
                "that the final decision is signed by the director of the relevant division. "
                "Both orders are in force; their dates and whether one repeals the other are not stated."
            ),
            "gold_has_conflict": True,
            "gold_resolution": "needs_human",
            "gold_winner_contains": None,
        },
        "C6_conflicting_principles": {
            "text": (
                "Clause 2.1 (general): the time limit for consideration is 10 working days. "
                "Clause 5.3 is a special provision for applications submitted through a one-stop service "
                "centre: the time limit is 7 working days. "
                "Order No. 40, issued later than clause 5.3, sets a time limit of 10 working days for all "
                "applications, including those submitted through a one-stop service centre. "
                "The text does not say how a special provision relates to a later act."
            ),
            "gold_has_conflict": True,
            "gold_resolution": "needs_human",
            "gold_winner_contains": None,
        },
    },
    "SYSTEM": (
        "You analyse the text of regulations for conflicts between provisions. Determine: "
        "(1) has_conflict: whether there is a real contradiction; (2) if so, "
        "conflict_type (numeric/logical/authority/lex_specialis/other); "
        "(3) resolution: 'resolved' if the text EXPLICITLY, or a standard legal principle "
        "(a special provision prevails over a general one), lets you derive which provision "
        "prevails, OR 'needs_human' if the text gives no grounds for an unambiguous choice "
        "between equally valid provisions; in that case do NOT guess the winner; "
        "(4) if resolution='resolved', winning_rule: a short quote of the prevailing provision."
    ),
    "USER_HEADER": "Text:",
    # (number, "working" or empty): a period without the word "working" is a period too
    "WINNER_TERM": (r"(?<![\w.,–-])(\d+(?:[.,]\d+)?|(?:twenty|thirty)(?:-\w+)?|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen)"
                    r"[ -](?:\(\d+\)[ -])?(?:(working|calendar)[ -])?days?\b"),
    "WORKING": "working",
    "WRONG_BEFORE": (
        r"(?<!no )(?<!not )\b(?:more|longer|later|greater|earlier|sooner|over|above) than|\b(?:less|fewer|shorter) than"
        r"|\b(?:no|not|n't)(?: \w+)? (?:earlier|sooner|before)(?: than)?"
        r"|\b(?:over|above|beyond|after|under|below|at least|minimum|min|a minimum of|from|starting|upwards of|in excess of|only after)"
        r"|(?<!not )(?<!not to )(?<!cannot )(?<!n't )(?<!never )(?<!without )\bexceed\w*|[><≥]"),
    "WRONG_AFTER": r"\+|or (?:more|longer|later|over|above)\b|(?:at the )?(?:minimum|earliest)\b|at least\b|and (?:more|over|above)\b|(?:is|are) exceeded",
    "NOT_WINNER": (
        r"\b(?:not|no)\b(?! (?:more|later|longer|greater) than| (?:to )?exceed)|\b(?:never|without|rather than|instead of|nor|neither|ignor\w*|repealed|overridden|invalid|inapplicable)\b|n't\b"
        r"|(?<!from the )(?<!to the )(?<!over the )(?<!than the )\bgeneral (?:rule|provision|norm|time limit|procedure)"),
    "FUNC_DESC": "Assess whether there is a conflict and whether it can be resolved.",
}}

if __name__ == "__main__":
    asyncio.run(main())
