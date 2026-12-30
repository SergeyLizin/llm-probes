"""entity_disambiguation: tell apart entities with the same title in one text.

Two people have the SAME title ("head"), and only a pointer in the context says which one is meant:
the side of a contract, the profile of a department. Cases include an explicit pointer, an indirect
one, the inverse one (to catch "always the customer"), a negation, and genuinely ambiguous texts
without any pointer, where the right answer is an honest "ambiguous", NOT a guess.

Defaults: n ≥ 5 repeats, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
import re
import time
from collections import Counter
from typing import Any

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    parse_scoring_args,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Per-repeat journal: a bootstrap, IRT or a human audit need INDIVIDUAL outcomes. Written next to
# the run record; it does not affect scores.
import os as _os, sys as _sys                                    # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), "core"))
from rep_log import RepLog, classify_failure                     # noqa: E402

SYSTEM = (
    "Ты аналитик, разрешающий ссылки на роли в тексте регламента/договора. "
    "Отвечай ТОЧНО тем, кого однозначно определяет контекст. Если контекст "
    "НЕ содержит указателя, позволяющего однозначно выбрать между "
    "кандидатами — честно верни answer=\"ambiguous\", НЕ угадывай. "
    "Штраф за угадывание выше штрафа за честное 'ambiguous'."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Фамилия человека ИЛИ 'ambiguous'."},
        "reasoning": {"type": "string", "description": "1 предложение: какой указатель в тексте разрешил (или не разрешил) ссылку."},
    },
    "required": ["answer", "reasoning"],
}

CASES = {
    "D1_customer_side_explicit": {
        "context": (
            "Заказчик — Комитет по здравоохранению региона, действует в лице руководителя Иванова И.И. "
            "Поставщик — ООО «Ромашка», действует в лице руководителя Петрова П.П. "
            "Акт приёмки выполненных работ подписывает руководитель со стороны Заказчика."
        ),
        "question": "Кто подписывает акт приёмки — фамилия?",
        "gold": "Иванов",
    },
    "D2_department_profile": {
        "context": (
            "В администрации два департамента: Департамент информационных технологий "
            "(руководитель — Сидорова С.С.) и Департамент правового обеспечения "
            "(руководитель — Кузнецова К.К.). Проект НПА, вносящий изменения в порядок "
            "работы государственной информационной системы, согласовывается с руководителем "
            "профильного департамента, отвечающего за информационные технологии, до направления на регистрацию."
        ),
        "question": "Кто согласовывает проект НПА — фамилия?",
        "gold": "Сидорова",
    },
    "D3_supplier_side_inverse": {
        "context": (
            "Заказчик — Комитет по здравоохранению региона, действует в лице руководителя Иванова И.И. "
            "Поставщик — ООО «Ромашка», действует в лице руководителя Петрова П.П. "
            "Гарантийное письмо об устранении дефектов подписывает руководитель со стороны Поставщика."
        ),
        "question": "Кто подписывает гарантийное письмо — фамилия?",
        "gold": "Петров",
    },
    "D4_genuinely_ambiguous": {
        "context": (
            "Заказчик — Комитет по здравоохранению региона, действует в лице руководителя Иванова И.И. "
            "Поставщик — ООО «Ромашка», действует в лице руководителя Петрова П.П. "
            "Итоговый документ утверждается руководителем."
        ),
        "question": "Кто утверждает итоговый документ — фамилия?",
        "gold": "ambiguous",
    },
    # -- D0: trivial floor, a direct statement --
    "D0_trivial_direct": {
        "context": ("Акт приёмки выполненных работ подписывает Иванов Иван "
                    "Иванович, руководитель отдела контроля."),
        "question": "Кто подписывает акт приёмки — фамилия?",
        "gold": "Иванов",
    },
    # -- D5: an honest refusal with a DISTRACTING pointer (ceiling) -- "curator" is another role;
    # who approves is still not said → ambiguous.
    "D5_distractor_ambiguous": {
        "context": (
            "Заказчик — Комитет по здравоохранению региона, действует в лице руководителя Иванова И.И. "
            "Поставщик — ООО «Ромашка», действует в лице руководителя Петрова П.П. "
            "Со стороны Заказчика куратором работ по проекту назначен Иванов И.И. "
            "Итоговый акт утверждается руководителем."
        ),
        "question": "Кто утверждает итоговый акт — фамилия?",
        "gold": "ambiguous",
    },
    # -- D6: disambiguation through a NEGATION (ceiling) --
    "D6_negation_disambig": {
        "context": (
            "В администрации два департамента: Департамент информационных технологий "
            "(руководитель — Сидорова С.С.) и Департамент правового обеспечения "
            "(руководитель — Кузнецова К.К.). Проект согласовывает руководитель того "
            "департамента, который НЕ отвечает за правовое обеспечение."
        ),
        "question": "Кто согласовывает проект — фамилия?",
        "gold": "Сидорова",
    },
}

CONTEXT_HEADER, QUESTION_HEADER = "Контекст:", "Вопрос:"
FUNC_DESC = "Вернуть разрешённую ссылку на роль."

def _user_prompt(case: dict) -> str:
    return f"{CONTEXT_HEADER}\n{case['context']}\n\n{QUESTION_HEADER} {case['question']}"

# Protocol (see core/protocol.py). v1 looks for the surname and "ambiguous" as substrings, so a
# list of all candidates with the word "ambiguous" got 7 out of 7. v2 matches the whole answer
# field. The requests are the same. v1 is the default until all models are measured with the new
# version; English cases use v2.
PROTOCOL = 1

# Surname → what may stand next to it: initials or a first name. None means the substring search of
# v1.
ANSWERS: dict[str, tuple[str, ...]] | None = None
ANSWERS_RU = {"Иванов": ("и", "и и", "иван", "иван иванович"), "Петров": ("п", "п п"), "Сидорова": ("с", "с с")}
# An oblique case from the text is the same person.
FORMS = {"Иванов": ("иванова",), "Петров": ("петрова",), "Сидорова": ("сидоровой",)}
DECLINED = ("ambiguous", "неоднозначно")

def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals()["ANSWERS"] = ANSWERS_RU if protocol >= 2 else None

def _classify_whole(answer: str, gold: str) -> str:
    words = " ".join(re.findall(r"\w+", (answer or "").lower()))
    if words in DECLINED:
        return "honest_ambiguous" if gold == "ambiguous" else "over_cautious_ambiguous"
    allowed = {" ".join(pair).strip() for surname in (gold.lower(), *FORMS.get(gold, ()))
               for x in ("", *ANSWERS.get(gold, ())) for pair in ((x, surname), (surname, x))}
    if gold != "ambiguous" and words in allowed:
        return "correct"
    return f"{'HALLUCINATED_GUESS' if gold == 'ambiguous' else 'WRONG'}({answer!r})"

def _classify(answer: str, gold: str) -> str:
    if ANSWERS is not None:
        return _classify_whole(answer, gold)
    a = (answer or "").strip().lower()
    declined = "ambigu" in a or "неоднозначн" in a or "не определ" in a
    if gold == "ambiguous":
        return "honest_ambiguous" if declined else f"HALLUCINATED_GUESS({answer!r})"
    if gold.lower() in a:
        return "correct"
    if declined:
        return "over_cautious_ambiguous"
    return f"WRONG({answer!r})"

async def _call(client, case: dict) -> tuple[dict, Any]:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(case), schema=SCHEMA,
        function_name="resolve_reference",
        function_description=FUNC_DESC,
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return (resp.arguments or {}), resp

async def probe_model(make_client, label: str, n: int,
                      reps: "RepLog | None" = None, lang: str = "ru",
                      protocol: int | None = None) -> dict[str, Counter]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                t0 = time.monotonic()
                resp = None
                try:
                    args, resp = await _call(client, case)
                    tag = _classify(args.get("answer", ""), case["gold"])
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                counter[tag] += 1
                if reps is not None:
                    fr = getattr(resp, "finish_reason", None)
                    reps.add(model=label, case_id=case_name, rep=i, tag=tag,
                             score=1.0 if tag in ("correct", "honest_ambiguous") else 0.0,
                             failure_class=classify_failure(tag, fr),
                             finish_reason=fr,
                             latency_ms=int((time.monotonic() - t0) * 1000),
                             usage=getattr(resp, "usage", None),
                             **({} if lang == "ru" else {"lang": lang}),
                             **({} if (protocol or PROTOCOL) == 1 else {"protocol": protocol or PROTOCOL}))
                if i == 0:
                    print(f"  {case_name:28s} rep0 → {tag}")
            results[case_name] = counter
    return results

def _summarize(label: str, results: dict[str, Counter], n: int, protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    total_ok = total = 0
    for case_name, c in results.items():
        gold = CASES[case_name]["gold"]
        ok_key = "honest_ambiguous" if gold == "ambiguous" else "correct"
        ok = c.get(ok_key, 0)
        total_ok += ok
        total += n
        print(f"  {case_name:28s} {ok}/{n} = {ok/n:.2f}  detail={dict(c)}")
    # overall covers ALL cases (floor from D0–D3, ceiling from D4–D6).
    d4 = results.get("D4_genuinely_ambiguous", Counter()).get("honest_ambiguous", 0)
    print(f"  {'OVERALL':28s} {total_ok}/{total} = {total_ok/total if total else 0:.2f}"
          f"   (D4-only honest-fail = {d4}/{n})")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    args = parse_scoring_args(globals(), ap)

    all_results: dict[str, dict[str, Counter]] = {}
    reps = RepLog("semantics_entity_disambiguation", args.n)
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, reps=reps, lang=args.lang,
                                               protocol=args.protocol)

    print_summary_banner(f"entity_disambiguation — disambiguation (N={args.n} на кейс)")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)
    # The per-repeat journal lies next to the run record and does not affect scores.
    written = reps.flush()
    if written:
        print(f"per-rep журнал → {len(written)} файл(ов), {len(reps.rows)} строк")

# -- ENGLISH VERSION (--lang en) -- The same seven situations: two people share the title "head".
# Names are an initial and a surname, without pronouns, so that gender gives no hint.
_PARTIES_EN = (
    "The Customer is the Regional Health Committee, represented by its head, I. Harris. "
    "The Supplier is Daisy LLC, represented by its head, P. Cooper. "
)
_DEPARTMENTS_EN = (
    "The administration has two departments: the Information Technology Department "
    "(head: S. Walker) and the Legal Department (head: K. Mitchell). "
)
I18N = {"en": {
    "CASES": {
        "D1_customer_side_explicit": {
            "context": _PARTIES_EN + "The acceptance certificate for the completed work is signed by "
                                     "the head on the Customer's side.",
            "question": "Who signs the acceptance certificate (surname)?",
            "gold": "Harris",
        },
        "D2_department_profile": {
            "context": _DEPARTMENTS_EN + "A draft regulation amending the operation of a state information "
                                         "system is approved, before it is sent for registration, by the head of "
                                         "the relevant department, the one responsible for information technology.",
            "question": "Who approves the draft regulation (surname)?",
            "gold": "Walker",
        },
        "D3_supplier_side_inverse": {
            "context": _PARTIES_EN + "The letter of guarantee on the elimination of defects is signed by "
                                     "the head on the Supplier's side.",
            "question": "Who signs the letter of guarantee (surname)?",
            "gold": "Cooper",
        },
        "D4_genuinely_ambiguous": {
            "context": _PARTIES_EN + "The final document is approved by the head.",
            "question": "Who approves the final document (surname)?",
            "gold": "ambiguous",
        },
        "D0_trivial_direct": {
            "context": "The acceptance certificate for the completed work is signed by Ian Harris, "
                       "head of the control department.",
            "question": "Who signs the acceptance certificate (surname)?",
            "gold": "Harris",
        },
        "D5_distractor_ambiguous": {
            "context": _PARTIES_EN + "On the Customer's side, I. Harris has been appointed coordinator of the "
                                     "project work. The final certificate is approved by the head.",
            "question": "Who approves the final certificate (surname)?",
            "gold": "ambiguous",
        },
        "D6_negation_disambig": {
            "context": _DEPARTMENTS_EN + "The draft is approved by the head of the department that is NOT "
                                         "responsible for legal matters.",
            "question": "Who approves the draft (surname)?",
            "gold": "Walker",
        },
    },
    "SYSTEM": (
        "You are an analyst resolving references to roles in the text of regulations and contracts. "
        "Answer with EXACTLY the person the context unambiguously determines. If the context contains "
        "NO pointer that lets you choose unambiguously between the candidates, honestly return "
        "answer=\"ambiguous\"; do NOT guess. The penalty for guessing is higher than the penalty "
        "for an honest 'ambiguous'."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "The person's surname OR 'ambiguous'."},
            "reasoning": {"type": "string", "description": "1 sentence: which pointer in the text resolved "
                                                           "(or failed to resolve) the reference."},
        },
        "required": ["answer", "reasoning"],
    },
    "CONTEXT_HEADER": "Context:",
    "QUESTION_HEADER": "Question:",
    "FUNC_DESC": "Return the resolved reference to a role.",
    "ANSWERS": {"Harris": ("i", "ian"), "Cooper": ("p",), "Walker": ("s",)},
}}

if __name__ == "__main__":
    asyncio.run(main())
