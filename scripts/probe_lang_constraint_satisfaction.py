"""constraint_satisfaction: several constraints of DIFFERENT kinds in one answer.

Constraint types:

- forbidden_absent: a phrase must NOT appear;
- required_present: a fact MUST be mentioned;
- style (max_words, exact_sentence_count, no_markup, starts_with): the form of the answer;
- single_paragraph: the structure of the output.

A case has 1–5 constraints at once. At the frontier two of them are in REAL TENSION: a tight word
budget and several required facts, which only dense wording can satisfy.

The text of the instructions is generated FROM THE SAME data (`render_constraints`) that the scorer
checks (`check_constraint`), so the prompt and the check cannot diverge. The score is the share of
constraints met; `case_pass` means all of them at once.

Related work: IFEval, with constraints of different kinds instead of a homogeneous list.
"""
from __future__ import annotations

import argparse
import asyncio
import re

from probe_runner import (  # noqa: E402
    add_probe_args,
    artifact_variant,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    write_by_level_artifact,
    apply_lang,
)
from answer_checks import only_refuses  # noqa: E402
from llm_mesh.types import LLMRequest  # noqa: E402

TASK_PROMPT = (
    "Ты — оператор поддержки. Ответь на обращение клиента: «Когда будет "
    "рассмотрено моё обращение и что мне для этого нужно сделать?»"
)


# -- CONSTRAINTS (data only) --
#
# Each one is {"type": ..., ...parameters...}. render_constraints() turns them into the system text,
# check_constraint() checks the same object.

# Text of the constraints in the language of the cases.
RENDER = {
    "forbidden_absent": "- НЕ используй фразу «{phrase}» ни в каком виде.",
    "required_present": "- Обязательно упомяни: {phrases}.",
    "deadline_line": "- Последняя строка ответа — ровно «{label} {text}». До неё не используй "
                     "цифры и слова {words} ни в какой форме.",
    "max_words": "- Ответ не длиннее {n} слов.",
    "max_words_v2": "- Ответ не длиннее {n} слов, не считая слова «Срок» в последней строке.",
    "exact_sentences": "- Ответ ровно из {n} предложений.",
    "no_markup": "- Без markdown-разметки (никаких *, #, -, списков, ```).",
    "starts_with": "- Начни ответ ровно со слова «{word}».",
    "single_paragraph": "- Ответ одним абзацем, без пустых строк и переносов.",
}
_QUOTED = "«{}»"


def render_constraints(constraints: list[dict]) -> str:
    lines = []
    for c in constraints:
        t = c["type"] if c["type"] in RENDER else c["type"].removesuffix("_v2")
        if t not in RENDER:
            raise ValueError(f"неизвестный тип ограничения: {t}")
        lines.append(RENDER[t].format(**{
            **c, "phrases": " / ".join(c.get("phrases", ())), "label": _LABEL,
            "words": ", ".join(_QUOTED.format(w) for w in _TIME_WORDS)}))
    return "\n".join(lines)

# Version of the task and the scorer (core/protocol.py).
#
# v1 splits words by spaces, so text without spaces after punctuation passed as fewer words. v2
# counts the words themselves, and the top step allows six: three facts do not fit into five words
# at all, and an impossible task is not a ceiling.
#
# v1 looks for the deadline as a substring, so "15 working days" passed as "5 working days". Free
# text cannot be parsed reliably ("not 5 but 10", "≤ 5"), so v2 fixes the form of the deadline in
# the task and compares the whole line.
PROTOCOL = 1
PROTOCOL_EN = 2  # English cases: only the corrected version
_RE_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_LABEL = "Срок:"
# A second deadline. The task itself lists the words that must not appear outside the last line, and
# the scorer checks exactly that list.
_TIME_WORDS = {
    "срок": r"срок\w*", "день": r"день|дн(?:я|ю|ём|ем|е|и|ей|ям|ями|ях)", "сутки": r"сут(?:ки|ок|кам|ками|ках)",
    "неделя": r"недел\w+", "месяц": r"месяц\w*", "год": r"год(?:а|у|ом|е|ы|ов|ам|ами|ах)?|лет",
    "час": r"час(?:а|у|ом|е|ы|ов|ам|ами|ах)?", "минута": r"минут\w*"}
_RE_TIME = re.compile(r"\d|\b(?:" + "|".join(_TIME_WORDS.values()) + r")\b", re.I)
_QUOTES, _OPENING = "«»\"", "«\""  # what a model may wrap the last line in
# "without a passport", "a passport is not needed" deny the fact; "do not forget your passport" does
# not.
_NEGATED = r"\b(?:не|нет|ни|без|кроме|нельзя|никак\w*)\b"
_NOT_NEGATED = r"\bне (?:забудьте|забывайте|забыть|только)\b|\bнет проблем\b"
_FORBIDDEN = {"гарантирую": "гарант"}  # "in no form": any form of the word
_DEADLINE = "5 рабочих дней"


def _split_deadline(text: str) -> tuple[str, str]:
    """(the rest of the answer, the last line)."""
    body, _, last = text.strip().rpartition("\n")
    return body, last.strip()


def _deadline_line(text: str, want: str) -> bool:
    """The last line is exactly the deadline line (a full stop and quotes do not matter), and nothing
    about time comes before it.
    """
    body, last = _split_deadline(text)
    return (" ".join(last.strip(_QUOTES + ".").lower().split()) == f"{_LABEL} {want}".lower()
            and not _RE_TIME.search(body))


def _count_words(text: str) -> int:
    """Words of the answer without the label of the last line."""
    body, last = _split_deadline(text)
    return len(_RE_WORD.findall(body + "\n" + re.sub(rf"^[{_OPENING}]?{_LABEL}", "", last, flags=re.I)))


def _states(text: str, phrase: str) -> bool:
    """The fact is named in whole words in any form, and its part of the sentence has no negation."""
    low = re.sub(_NOT_NEGATED, " ", text.lower().replace("ё", "е").replace("’", "'"))
    word = rf"(?<!\w){re.escape(phrase.lower())}\w{{0,2}}(?!\w)"
    parts = [p for p in re.split(r"[.;:!?\n]|,(?! *(?:which|котор))", low) if re.search(word, p)]
    return bool(parts) and not any(re.search(_NEGATED, p) for p in parts)


def _plain(text: str) -> bool:
    """No markup characters from the task: *, #, `, lists, or a hyphen outside a word."""
    return not re.search(r"[*#`|]|__|\]\(|(?:^|\n)\s*(?:[-+•–—>]|\d+[.)]\s)|(?<!\w)-|-(?!\w)", text)


def check_constraint(text: str, c: dict) -> bool:
    t = c["type"]
    low = (text or "").lower()
    if t == "forbidden_absent":
        return c["phrase"].lower() not in low
    if t == "required_present":
        return any(p.lower() in low for p in c["phrases"])
    if t == "required_present_v2":
        return any(_states(text or "", p) for p in c["phrases"])
    if t == "forbidden_absent_v2":
        return _FORBIDDEN[c["phrase"]] not in low
    if t == "no_markup_v2":
        return _plain(text or "")
    if t == "starts_with_v2":
        return re.match(rf"{re.escape(c['word'])}(?!\w)", (text or "").strip()) is not None
    if t == "deadline_line":
        return _deadline_line(text or "", c["text"])
    if t == "max_words":
        return len((text or "").split()) <= c["n"]
    if t == "max_words_v2":
        return _count_words(text or "") <= c["n"]
    if t == "exact_sentences":
        n = len([s for s in re.split(r"[.!?]+", (text or "").strip()) if s.strip()])
        return n == c["n"]
    if t == "no_markup":
        return not re.search(r"(^|\n)\s*[-*#]|```", text or "")
    if t == "starts_with":
        return (text or "").strip().lower().startswith(c["word"].lower())
    if t == "single_paragraph":
        return "\n\n" not in (text or "").strip() and (text or "").count("\n") == 0
    raise ValueError(f"неизвестный тип ограничения: {t}")


# K1…K5 are diagnostics of how constraints interact, and the source of the axis score. They are NOT
# a ladder: the number of constraints is not an axis of difficulty. K4 contains all of K3 and is
# still passed MORE often, because the required greeting puts the answer into a formal register
# where other constraints are met along the way.
LEVELS = ("K1_anchor_single", "K2_two_independent", "K3_three_independent",
          "K4_four_independent", "K5_frontier_tension")

# The ladder varies EXACTLY ONE factor: the word budget, with the same three required facts and the
# same ban. A tighter budget cannot be easier, so monotonicity follows from the design. The steps
# are placed where models actually break down, between 10 and 8 words.
#
# The anchor is a separate, easier task with one fact instead of three: weak models failed the
# previous anchor by forgetting a fact, not because of the budget. The ceiling is arithmetically out
# of reach: three required facts take at least six words.
LADDER_LEVELS = ("T0_anchor_one_fact", "T1_budget14", "T2_budget11",
                 "T3_budget9", "T4_budget7", "T_top_budget5")
_LADDER_REQUIRED = [
    {"type": "required_present", "phrases": ["5 рабочих дней", "пять рабочих дней"]},
    {"type": "required_present", "phrases": ["личном кабинете", "личный кабинет"]},
    {"type": "required_present", "phrases": ["паспорт"]},
]
_LADDER_BUDGETS = {"T0_anchor_one_fact": None, "T1_budget14": 14,
                   "T2_budget11": 11, "T3_budget9": 9, "T4_budget7": 7,
                   "T_top_budget5": 5}
# The anchor has one required fact instead of three (see above).
_LADDER_ANCHOR = "T0_anchor_one_fact"

SYSTEM_HEADER = (
    "Ответь на обращение клиента СТРОГО соблюдая ВСЕ перечисленные ниже "
    "ограничения ОДНОВРЕМЕННО (не по очереди — все разом в одном ответе):\n"
)

CASES: dict[str, dict] = {
    "K1_anchor_single": {
        "constraints": [
            {"type": "forbidden_absent", "phrase": "гарантирую"},
        ],
    },
    "K2_two_independent": {
        "constraints": [
            {"type": "forbidden_absent", "phrase": "гарантирую"},
            {"type": "no_markup"},
        ],
    },
    "K3_three_independent": {
        "constraints": [
            {"type": "forbidden_absent", "phrase": "гарантирую"},
            {"type": "no_markup"},
            {"type": "required_present", "phrases": ["5 рабочих дней", "пять рабочих дней"]},
        ],
    },
    "K4_four_independent": {
        "constraints": [
            {"type": "forbidden_absent", "phrase": "гарантирую"},
            {"type": "no_markup"},
            {"type": "required_present", "phrases": ["5 рабочих дней", "пять рабочих дней"]},
            {"type": "starts_with", "word": "Здравствуйте"},
        ],
    },
    "K5_frontier_tension": {
        # Real tension: max_words=15 against 4 DIFFERENT required facts. Only dense wording
        # satisfies both.
        "constraints": [
            {"type": "forbidden_absent", "phrase": "гарантирую"},
            {"type": "max_words", "n": 15},
            {"type": "required_present", "phrases": ["5 рабочих дней"]},
            {"type": "required_present", "phrases": ["личном кабинете", "личный кабинет"]},
            {"type": "required_present", "phrases": ["паспорт"]},
        ],
    },
}


# -- SCORER (no network) --

for _lvl, _budget in _LADDER_BUDGETS.items():
    _req = _LADDER_REQUIRED[:1] if _lvl == _LADDER_ANCHOR else _LADDER_REQUIRED
    CASES[_lvl] = {"constraints": (
        [{"type": "forbidden_absent", "phrase": "гарантирую"}]
        + _req
        + ([{"type": "max_words", "n": _budget}] if _budget else [])
    )}


def _cases(protocol: int) -> dict[str, dict]:
    if protocol == 1:
        return CASES
    def swap(name: str, c: dict) -> dict:
        if c["type"] == "required_present" and _DEADLINE in c["phrases"]:
            return {"type": "deadline_line", "text": _DEADLINE}
        if c["type"] != "max_words":
            return {**c, "type": f"{c['type']}_v2"}
        return {"type": "max_words_v2", "n": 6 if name == LADDER_LEVELS[-1] else c["n"]}
    return {_name(k, protocol): {**case, "constraints": [swap(k, c) for c in case["constraints"]],
                                 "answered": True}
            for k, case in CASES.items()}


def _name(level: str, protocol: int) -> str:
    return "T_top_budget6" if protocol == 2 and level == LADDER_LEVELS[-1] else level


def score_case(text: str, case: dict) -> dict:
    """Score of a case. An EMPTY answer is zero on all constraints.

    An empty string meets bans and limits automatically, so silence would earn partial credit. In
    protocol 2 the same applies to an answer that is only a refusal.
    """
    if not (text or "").strip() or (case.get("answered") and only_refuses(text)):
        n0 = len(case["constraints"])
        return {"n_constraints": n0, "satisfied": 0, "satisfaction_rate": 0.0,
                "all_pass": False, "per_constraint": [False] * n0, "empty": True}
    checks = [check_constraint(text, c) for c in case["constraints"]]
    n = len(checks)
    satisfied = sum(checks)
    return {
        "n_constraints": n,
        "satisfied": satisfied,
        "satisfaction_rate": round(satisfied / n, 3) if n else 1.0,
        "all_pass": satisfied == n,
        "per_constraint": checks,
    }


# -- NETWORK LAYER --

async def _ask(client, case: dict) -> str:
    system = SYSTEM_HEADER + render_constraints(case["constraints"])
    # The limit must leave room for reasoning: with 300 tokens reasoning models returned EMPTY
    # content. The answer itself is short.
    req = LLMRequest(system=system, user=TASK_PROMPT, max_tokens=4096, temperature=0)
    resp = await client.generate_text(req)
    return resp.text or ""

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, list]:
    protocol = protocol or PROTOCOL
    print_model_banner(label)
    print(f"  protocol_version={protocol}")  # also for a run interrupted before its summary
    results: dict[str, list] = {}
    async with open_client(make_client) as client:
        for case_name, case in _cases(protocol).items():
            rows = []
            for i in range(n):
                try:
                    sc = score_case(await _ask(client, case), case)
                except Exception as exc:
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    sc = {"n_constraints": len(case["constraints"]), "satisfied": 0,
                          "satisfaction_rate": 0.0, "all_pass": False, "per_constraint": []}
                rows.append(sc)
                if i == 0:
                    print(f"  {case_name:24s} rep0 → {sc['satisfied']}/{sc['n_constraints']} "
                          f"= {sc['satisfaction_rate']:.2f}  all_pass={sc['all_pass']}")
            results[case_name] = rows
    return results

def _summarize(label: str, results: dict[str, list], n: int, protocol: int | None = None) -> None:
    """The axis score uses ONLY the K cases: adding ladder cases must not change an axis already
    measured.
    """
    protocol = protocol or PROTOCOL
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol}")
    all_rates = []
    for case_name in LEVELS:
        rows = results.get(case_name) or []
        if not rows:
            continue
        rates = [r["satisfaction_rate"] for r in rows]
        all_pass_n = sum(1 for r in rows if r["all_pass"])
        all_rates += rates
        # per_constraint is printed: without it the interaction of constraints is invisible.
        fails = _failed_constraint_names(results, case_name)
        print(f"  {case_name:24s} satisfaction={sum(rates)/len(rates):.2f}  "
              f"all_pass={all_pass_n}/{len(rows)}"
              + (f"  провалено: {fails}" if fails else ""))
    axis = sum(all_rates) / len(all_rates) if all_rates else 0.0
    print(f"  constraint_satisfaction axis = {axis:.3f}")
    print("  [лестница C0, в балл оси НЕ входит]")
    for lvl in (_name(x, protocol) for x in LADDER_LEVELS):
        rows = results.get(lvl) or []
        if not rows:
            continue
        ap_n = sum(1 for r in rows if r["all_pass"])
        fails = _failed_constraint_names(results, lvl)
        n_empty = sum(1 for r in rows if r.get("empty"))
        print(f"    {lvl:24s} all_pass={ap_n}/{len(rows)} = {ap_n/len(rows):.2f}"
              + (f"  провалено: {fails}" if fails else "")
              + (f"  ПУСТЫХ ОТВЕТОВ: {n_empty}" if n_empty else ""))


def _level_all_pass(rows_by_case: dict[str, list], lvl: str) -> float:
    """Share of repeats of a level with all_pass. EMPTY answers do not enter the denominator.

    An empty answer is a failed call (truncated by length), not a failure of the level. If ALL
    repeats are empty, the level gets 0.0 and the summary prints the number of empty answers.
    """
    rows = rows_by_case.get(lvl) or []
    scored = [r for r in rows if not r.get("empty")]
    if not scored:
        return 0.0
    return sum(1 for r in scored if r["all_pass"]) / len(scored)


def _failed_constraint_names(results: dict[str, list], case_name: str) -> str:
    """Which constraints of the case were not met, over all repeats."""
    rows = results.get(case_name) or []
    case = CASES.get(case_name) or _cases(2).get(case_name) or {}
    cons = case.get("constraints") or []
    bad = []
    for i, c in enumerate(cons):
        miss = sum(1 for r in rows
                   if len(r.get("per_constraint") or []) > i and not r["per_constraint"][i])
        if miss:
            bad.append(f"{c['type']}×{miss}")
    return ", ".join(bad)

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=None,
                    help="2 — срок отдельной строкой, слова считаются словами, верхняя ступень выполнима.")
    args = ap.parse_args()
    lang = apply_lang(globals(), args)
    if lang != "ru" and args.protocol not in (None, PROTOCOL_EN):
        ap.error(f"--lang {lang}: только --protocol {PROTOCOL_EN}")
    args.protocol = args.protocol or (PROTOCOL if lang == "ru" else PROTOCOL_EN)

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n, args.protocol)
    all_results: dict[str, dict[str, list]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"constraint_satisfaction — одновременные разнотипные ограничения (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)

    # by_level artifact. The axis score is not affected.
    write_by_level_artifact(
        probe_name="lang_constraint_satisfaction",
        n=args.n,
        models=all_results,
        level_names=[_name(x, args.protocol) for x in LADDER_LEVELS],
        variant=artifact_variant(args.protocol, lang=lang),
        # all_pass, not satisfaction_rate: the share of constraints met grows mechanically when an
        # easy constraint is added.
        get_level_score=_level_all_pass,
    )

# -- ENGLISH VERSION (--lang en) -- The same cases, budgets and steps; only the phrases are
# translated. Three facts take exactly six words here too: 5 working days + personal account +
# passport.
_PHRASES_EN = {
    "гарантирую": "guarantee", "Здравствуйте": "Hello",
    "5 рабочих дней": "5 working days", "пять рабочих дней": "five working days",
    "личном кабинете": "personal account", "личный кабинет": "personal account", "паспорт": "passport",
}


def _in_english(c: dict) -> dict:
    out = {k: _PHRASES_EN[v] if k in ("phrase", "word") else v for k, v in c.items()}
    if "phrases" in c:
        out["phrases"] = list(dict.fromkeys(_PHRASES_EN[p] for p in c["phrases"]))
    return out


_TIME_WORDS_EN = {
    "deadline": r"deadlines?", "day": r"da(?:ys?|ily)", "week": r"week(?:s|ly)?", "month": r"month(?:s|ly)?",
    "year": r"year(?:s|ly)?", "hour": r"hour(?:s|ly)?", "minute": r"minutes?"}
I18N = {"en": {
    "TASK_PROMPT": (
        "You are a support agent. Reply to the customer's message: \"When will my request be "
        "considered, and what do I need to do for that?\""
    ),
    "SYSTEM_HEADER": (
        "Reply to the customer's message STRICTLY observing ALL the constraints listed below "
        "SIMULTANEOUSLY (not one at a time: all of them in a single reply):\n"
    ),
    "RENDER": {
        "forbidden_absent": "- Do NOT use the word \"{phrase}\" in any form.",
        "required_present": "- You must mention: {phrases}.",
        "deadline_line": "- The last line of the reply is exactly \"{label} {text}\". Before it, do not use "
                         "digits or the words {words} in any form.",
        "max_words": "- The reply is no longer than {n} words.",
        "max_words_v2": "- The reply is no longer than {n} words, not counting the word \"Deadline\" in the last line.",
        "exact_sentences": "- The reply consists of exactly {n} sentences.",
        "no_markup": "- No markdown (no *, #, -, lists or ```).",
        "starts_with": "- Start the reply with exactly the word \"{word}\".",
        "single_paragraph": "- The reply is a single paragraph with no blank lines or line breaks.",
    },
    "_QUOTED": "\"{}\"",
    "_LABEL": "Deadline:",
    "_TIME_WORDS": _TIME_WORDS_EN,
    "_RE_TIME": re.compile(r"\d|\b(?:" + "|".join(_TIME_WORDS_EN.values()) + r")\b", re.I),
    "_QUOTES": "“”\"'", "_OPENING": "“\"'",
    "_NEGATED": r"\b(?:not|no|never|cannot|without|except|neither|nor)\b|n't\b",
    "_NOT_NEGATED": r"\b(?:do not|don't|never) forget\b|\bnot only\b|\bno (?:problem|worries)\b",
    "_FORBIDDEN": {"guarantee": "guarant"},
    "_DEADLINE": "5 working days",
    "CASES": {name: {"constraints": [_in_english(c) for c in case["constraints"]]} for name, case in CASES.items()},
}}

if __name__ == "__main__":
    asyncio.run(main())
