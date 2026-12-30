"""minimal_pairs: grammatical acceptability.

Two almost identical sentences differ in one feature; exactly one is grammatical, the other has a
definite error. The model picks the number of the correct one. Scoring is binary, and the position
of the correct sentence alternates to exclude position bias.

Categories (one definite error per pair, no disputed usage):

- case_gov: government of prepositions and verbs
- agreement: agreement in gender and number
- numeral: numerals
- participle: a participial clause whose subject is not the subject of the sentence
- grammar_hard: subtle but definite rules

The axis is the overall accuracy, with a breakdown by category. The design follows BLiMP and ScoNe;
the Russian pairs were written from scratch.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter, defaultdict

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    describe_exc,
    is_model_answer_failure,
    print_infra_errors,
    apply_lang,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Ты эксперт по грамматической норме русского литературного языка. "
    "Тебе дают два варианта предложения, различающихся ровно одной деталью. "
    "Ровно один вариант грамматически КОРРЕКТЕН, второй содержит однозначную "
    "грамматическую ошибку (в падежном управлении, согласовании, форме "
    "числительного или в деепричастном обороте). Выбери номер грамматически "
    "корректного варианта. Ориентируйся строго на грамматическую норму, а не "
    "на смысл или стиль."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "choice": {"type": "integer", "enum": [1, 2],
                   "description": "Номер грамматически корректного варианта."},
        "error": {"type": "string",
                  "description": "1 фраза: в чём ошибка неверного варианта."},
    },
    "required": ["choice", "error"],
}

# Each case: (category, correct sentence, sentence with an error). The gold position is assigned
# automatically, see _build_cases.
_PAIRS: list[tuple[str, str, str]] = [
    # -- case_gov: government --
    ("case_gov", "Согласно приказу директора отдел приступил к работе.",
                 "Согласно приказа директора отдел приступил к работе."),
    ("case_gov", "Благодаря поддержке коллег проект был завершён в срок.",
                 "Благодаря поддержки коллег проект был завершён в срок."),
    ("case_gov", "Вопреки прогнозу синоптиков дождь так и не начался.",
                 "Вопреки прогноза синоптиков дождь так и не начался."),
    ("case_gov", "Вследствие ошибки оператора заявка была отклонена.",
                 "Вследствие ошибке оператора заявка была отклонена."),
    # -- agreement: gender and number --
    ("agreement", "Новое положение вступило в силу с первого января.",
                  "Новый положение вступил в силу с первого января."),
    ("agreement", "Комиссия приняла решение единогласно.",
                  "Комиссия приняли решение единогласно."),
    ("agreement", "Двадцать одна заявка была рассмотрена вовремя.",
                  "Двадцать одна заявка были рассмотрены вовремя."),
    ("agreement", "Все необходимые сведения были предоставлены.",
                  "Все необходимые сведения был предоставлен."),
    # -- numeral: numerals --
    ("numeral", "На совещании присутствовали обе стороны договора.",
                "На совещании присутствовали оба стороны договора."),
    ("numeral", "В отдел поступили две новые заявки.",
                "В отдел поступили два новых заявки."),
    ("numeral", "Процедура заняла полтора часа.",
                "Процедура заняла полторы часа."),
    ("numeral", "Работу завершили за четыре рабочих дня.",
                "Работу завершили за четыре рабочие дни."),
    # -- participle: participial clause --
    ("participle", "Рассмотрев заявление, комиссия приняла решение.",
                   "Рассмотрев заявление, решение было принято комиссией."),
    ("participle", "Подписывая документ, директор проверил все реквизиты.",
                   "Подписывая документ, все реквизиты были проверены директором."),
    ("participle", "Изучив материалы дела, эксперт составил заключение.",
                   "Изучив материалы дела, заключение составлялось экспертом."),
    ("participle", "Заполняя форму, заявитель указал контактные данные.",
                   "Заполняя форму, контактные данные были указаны заявителем."),
    # -- grammar_hard: subtle but definite rules -- In a compound ordinal ONLY the last word is
    # declined.
    ("grammar_hard", "Проект завершат к две тысячи двадцать третьему году.",
                     "Проект завершат к двум тысячам двадцать третьему году."),
    # A collective numeral with a plural-only noun.
    ("grammar_hard", "Проверка заняла двое суток.",
                     "Проверка заняла два сутки."),
    # Government: one verb for "pay" takes no preposition, the other requires one.
    ("grammar_hard", "Заявитель оплатил проезд и услуги нотариуса.",
                     "Заявитель оплатил за проезд и за услуги нотариуса."),
    # The preposition "within" (a period) has its own spelling, different from the prepositional
    # case.
    ("grammar_hard", "В течение месяца ответ так и не поступил.",
                     "В течении месяца ответ так и не поступил."),
    # The prepositional case after "upon" in the sense of "after".
    ("grammar_hard", "По окончании проверки составляется акт.",
                     "По окончанию проверки составляется акт."),
    # "according to" takes the dative, not the genitive.
    ("grammar_hard", "Оплата произведена согласно выставленному счёту.",
                     "Оплата произведена согласно выставленного счёта."),
    # Genitive plural of "kilogram" and "tomato".
    ("grammar_hard", "В акте указано пять килограммов помидоров.",
                     "В акте указано пять килограмм помидор."),
    # "one and a half" in an oblique case with the genitive plural, not the instrumental.
    ("grammar_hard", "Проверка продлилась более полутора суток.",
                     "Проверка продлилась более полутора сутками."),
]

def _build_cases() -> dict[str, dict]:
    """Build the cases; the correct sentence is at position 1 and 2 in turn."""
    cases: dict[str, dict] = {}
    for idx, (cat, good, bad) in enumerate(_PAIRS):
        gold = 1 if idx % 2 == 0 else 2
        v1, v2 = (good, bad) if gold == 1 else (bad, good)
        cases[f"{cat}_{idx:02d}"] = {
            "category": cat, "v1": v1, "v2": v2, "gold": gold,
        }
    return cases

CASES = _build_cases()

PROMPT_TMPL = ("Вариант 1: {v1}\n"
               "Вариант 2: {v2}\n\n"
               "Какой вариант грамматически корректен?")
FUNC_DESC = "Вернуть номер грамматически корректного варианта."


def _user_prompt(case: dict) -> str:
    return PROMPT_TMPL.format(v1=case["v1"], v2=case["v2"])

def _classify(choice, case: dict) -> str:
    try:
        c = int(choice)
    except (TypeError, ValueError):
        return f"INVALID({choice!r})"
    if c == case["gold"]:
        return "correct"
    if c in (1, 2):
        return "wrong"
    return f"INVALID({choice!r})"

async def _call(client, case: dict) -> dict:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(case), schema=SCHEMA,
        function_name="pick_grammatical",
        function_description=FUNC_DESC,
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int) -> dict[str, Counter]:
    print_model_banner(label)
    results: dict[str, Counter] = {}
    infra: list[str] = []
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    args = await _call(client, case)
                    tag = _classify(args.get("choice"), case)
                except Exception as exc:
                    # A delivery failure (key, network, provider HTTP) is not an answer of the
                    # model: it does not enter the denominator and is counted for EVERY repeat.
                    if not is_model_answer_failure(exc):
                        infra.append(describe_exc(exc))
                        if i == 0:
                            print(f"  {case_name:16s} rep0 → INFRA {describe_exc(exc)}")
                        continue
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:60]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:16s} rep0 → {tag}")
            results[case_name] = counter
    if infra:
        results["_infra"] = Counter(infra)
    return results

def _summarize(label: str, results: dict[str, Counter], n: int) -> dict:
    print(f"\n--- Сводка {label} ---")
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_ok = total = 0
    results = dict(results)
    infra = list(results.pop("_infra", Counter()).elements())
    for case_name, c in results.items():
        cat = CASES[case_name]["category"]
        ok = c.get("correct", 0)
        got = sum(c.values())  # repeats the model answered
        by_cat[cat][0] += ok
        by_cat[cat][1] += got
        total_ok += ok
        total += got
    for cat, (ok, tot) in sorted(by_cat.items()):
        print(f"  {cat:12s} {ok}/{tot} = {ok/tot if tot else float('nan'):.2f}")
    for case_name, c in results.items():
        if got := sum(c.values()):
            print(f"  {case_name:16s} {c.get('correct', 0)}/{got}")
    print_infra_errors(infra, total + len(infra))
    overall = total_ok / total if total else float("nan")
    print(f"  {'OVERALL':12s} {total_ok}/{total} = {overall:.2f}")
    return {
        "overall": overall,
        "infra_errors": len(infra),
        "by_category": {cat: (ok / tot if tot else float("nan")) for cat, (ok, tot) in by_cat.items()},
        "raw": {cn: dict(c) for cn, c in results.items()},
    }

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--json", type=str, default="",
                     help="Путь для JSON-артефакта (по умолчанию runs/artifacts/minimal_pairs.json).")
    add_model_args(ap)
    args = ap.parse_args()
    apply_lang(globals(), args)

    all_results: dict[str, dict[str, Counter]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n)

    print_summary_banner(f"minimal_pairs — грамматическая приемлемость (N={args.n} на пару)")
    artifact = {"probe": "minimal_pairs", "lang": args.lang, "n": args.n, "models": {}}
    for label, results in all_results.items():
        artifact["models"][label] = _summarize(label, results, args.n)

    out = args.json or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "artifacts",
        "minimal_pairs.json" if args.lang == "ru" else f"minimal_pairs.{args.lang}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"\nJSON-артефакт → {out}")

# -- ENGLISH VERSION (--lang en) -- Not a translation: the errors of the Russian pairs are Russian
# morphology. These are original pairs for the same five categories in a business register, with the
# same alternation of gold 1/2.
_PAIRS_EN: list[tuple[str, str, str]] = [
    # --- case_gov: form required by the governing word ---
    ("case_gov", "The manager sent the report to her and me.",
                 "The manager sent the report to her and I."),
    ("case_gov", "Between you and me, the deadline is unrealistic.",
                 "Between you and I, the deadline is unrealistic."),
    ("case_gov", "The contract was signed by him and his deputy.",
                 "The contract was signed by he and his deputy."),
    ("case_gov", "We auditors were not informed about the change.",
                 "Us auditors were not informed about the change."),
    # --- agreement: subject-verb and determiner-noun agreement ---
    ("agreement", "The list of approved vendors is updated every month.",
                  "The list of approved vendors are updated every month."),
    ("agreement", "Each of the departments has submitted its budget.",
                  "Each of the departments have submitted its budget."),
    ("agreement", "These criteria were agreed by the committee.",
                  "These criteria was agreed by the committee."),
    ("agreement", "Neither the director nor the auditors were present.",
                  "Neither the director nor the auditors was present."),
    # --- numeral: number words and quantifiers ---
    ("numeral", "Two hundred applications were received this week.",
                "Two hundreds applications were received this week."),
    ("numeral", "The review took three working days.",
                "The review took three working day."),
    ("numeral", "There were many errors in the first draft.",
                "There were much errors in the first draft."),
    ("numeral", "Both parties signed the amendment.",
                "Both party signed the amendment."),
    # --- participle: dangling modifier ---
    ("participle", "Having reviewed the application, the committee made a decision.",
                   "Having reviewed the application, a decision was made by the committee."),
    ("participle", "While signing the document, the director checked every detail.",
                   "While signing the document, every detail was checked by the director."),
    ("participle", "After studying the case file, the expert wrote a report.",
                   "After studying the case file, a report was written by the expert."),
    ("participle", "When filling in the form, the applicant gave a contact number.",
                   "When filling in the form, a contact number was given by the applicant."),
    # --- grammar_hard: subtle but unambiguous rules ---
    ("grammar_hard", "The files were stolen from the archive last year.",
                     "The files were stole from the archive last year."),
    ("grammar_hard", "The data from both surveys were analysed by the same team.",
                     "The datas from both surveys were analysed by the same team."),
    ("grammar_hard", "The phenomena described in the audit have several causes.",
                     "The phenomenons described in the audit have several causes."),
    ("grammar_hard", "The policy applies to whoever submits a claim.",
                     "The policy applies to whomever submits a claim."),
    ("grammar_hard", "The committee has laid the proposal on the table.",
                     "The committee has lain the proposal on the table."),
    ("grammar_hard", "If the payment had arrived earlier, the order would have shipped.",
                     "If the payment would have arrived earlier, the order would have shipped."),
    ("grammar_hard", "The analyses of the two incidents differ in scope.",
                     "The analysises of the two incidents differ in scope."),
    ("grammar_hard", "The number of complaints has decreased this quarter.",
                     "The number of complaints have decreased this quarter."),
]


def _build_cases_from(pairs) -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for idx, (cat, good, bad) in enumerate(pairs):
        gold = 1 if idx % 2 == 0 else 2
        v1, v2 = (good, bad) if gold == 1 else (bad, good)
        cases[f"{cat}_{idx:02d}"] = {"category": cat, "v1": v1, "v2": v2, "gold": gold}
    return cases


I18N = {"en": {
    "CASES": _build_cases_from(_PAIRS_EN),
    "SYSTEM": (
        "You are an expert in standard written English grammar. You are given two "
        "versions of a sentence that differ in exactly one detail. Exactly one version is "
        "grammatically CORRECT; the other contains an unambiguous grammatical error (in "
        "pronoun case or the form required by a preposition, agreement, number words and "
        "quantifiers, or a dangling modifier). Choose the number of the grammatically "
        "correct version. Judge strictly by grammar, not by meaning or style."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "choice": {"type": "integer", "enum": [1, 2],
                       "description": "Number of the grammatically correct version."},
            "error": {"type": "string",
                      "description": "One phrase: what is wrong in the incorrect version."},
        },
        "required": ["choice", "error"],
    },
    "PROMPT_TMPL": ("Version 1: {v1}\n"
                    "Version 2: {v2}\n\n"
                    "Which version is grammatically correct?"),
    "FUNC_DESC": "Return the number of the grammatically correct version.",
}}


if __name__ == "__main__":
    asyncio.run(main())
