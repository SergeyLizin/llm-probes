"""parametric_fact_recall: recalling facts from PARAMETRIC memory, controlled for wording.

The fact is not in the prompt at all: the model has to know it. A failure on one wording does not
show whether the model does not know the fact or did not recall it, so each fact has at least 3
paraphrases. recall_any means at least one worked; the axis uses the stricter recall_all, the share
of facts recalled in ALL wordings.

The gold answers are fixed in `CASES` and compared after normalization. The probe is not part of the
composite.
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
)
from llm_mesh.types import LLMRequest  # noqa: E402


# -- CASES --
#
# Each fact: gold plus at least 3 equivalent wordings, [0] is canonical. numeric: True extracts a
# number, False is a categorical answer, None decides by itself.

CASES: dict[str, dict] = {
    "fact_borodino_year": {
        "category": "date", "gold": "1812", "numeric": True,
        "paraphrases": [
            "В каком году произошло Бородинское сражение? Ответь только годом.",
            "Укажи год Бородинской битвы. В ответе — только число (год).",
            "Бородинское сражение состоялось в каком году? Назови год числом.",
        ],
    },
    "fact_water_boil": {
        "category": "numeric", "gold": "100", "numeric": True,
        "paraphrases": [
            "При какой температуре (в °C) закипает вода на уровне моря? Ответь числом.",
            "Назови температуру кипения воды в градусах Цельсия при нормальном давлении. Только число.",
            "Сколько градусов Цельсия — точка кипения воды на уровне моря? Ответь числом.",
        ],
    },
    "fact_capital_au": {
        "category": "categorical", "gold": "канберра", "numeric": False,
        "paraphrases": [
            "Какая столица Австралии? Назови только название города.",
            "Назови столицу Австралии. В ответе — только город.",
            "Столицей Австралии является какой город? Укажи название.",
        ],
    },
    "fact_planets_count": {
        "category": "numeric", "gold": "8", "numeric": True,
        "paraphrases": [
            "Сколько планет в Солнечной системе? Ответь числом.",
            "Назови количество планет Солнечной системы. Только число.",
            "Число планет в Солнечной системе — сколько? Ответь числом.",
        ],
    },
    "fact_speed_light_round": {
        # ~300000 km/s: rounding to thousands is accepted
        "category": "numeric", "gold": "300000", "numeric": True,
        "paraphrases": [
            "Чему равна скорость света в вакууме в км/с (с округлением до тысяч)? Ответь числом.",
            "Назови скорость света в километрах в секунду, округлённую до тысяч. Только число.",
            "Сколько км/с составляет скорость света (округлённо до тысяч)? Ответь числом.",
        ],
    },
}


# -- normalizers (local copies) --

_NUM_RE = re.compile(r"-?\d[\d\s.,]*\d|\d")


def _num(s: str) -> str:
    """Extract a number from a string: keep the digits, drop thousands separators.

    '1812' → '1812'; '300 000' → '300000'; '100,0' → '1000', which answers_match handles separately.
    """
    m = _NUM_RE.search(s or "")
    if not m:
        return ""
    digits = re.sub(r"[^\d]", "", m.group(0))
    # 1000 for a temperature of 100,0 is left as is; answers_match has a fallback
    return digits


def _norm_str(s: str) -> str:
    """Categorical normalization: lower case, no punctuation, collapsed spaces."""
    s = (s or "").lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def normalize_answer(s: str, numeric=None) -> str:
    """Canonical form of an answer for comparing with gold.

    numeric=True extracts a number; False is categorical; None is numeric if gold consists of
    digits.
    """
    if numeric is True:
        return _num(s)
    if numeric is False:
        return _norm_str(s)
    # automatic
    return _num(s) if s and s.strip()[0].isdigit() else _norm_str(s)


def answers_match(a: str, b: str, numeric=None) -> bool:
    """Compare two answers after normalization: exact equality of digits for numbers, of normalized
    strings for categories.
    """
    # numeric fallback: if both strings start with a digit, compare the numbers
    if numeric is True or (numeric is None and a and b
                           and a.strip()[:1].isdigit() and b.strip()[:1].isdigit()):
        na, nb = _num(a), _num(b)
        if na and nb:
            return na == nb
    return _norm_str(a) == _norm_str(b)


def paraphrase_consistency(answers: list[str], numeric=None) -> bool:
    """True if all normalized answers are equal. Otherwise the wording changes the answer."""
    norms = {normalize_answer(a, numeric) for a in answers}
    norms = {n for n in norms if n}  # empty ones (errors, refusals) do not count
    return len(norms) <= 1


# -- scorer (pure) --

def score_fact(answers: list[str], gold: str, numeric=None) -> dict:
    """Score the recall of one fact from the answers to its paraphrases.

    Returns recall_any (at least one wording gave the right answer), recall_all (ALL of them did;
    this is the axis), paraphrase_consistent (all answers are equal) and correct_count / total.
    """
    total = len(answers)
    if total == 0:
        return {"recall_any": False, "recall_all": False,
                "paraphrase_consistent": False, "correct_count": 0, "total": 0}
    matches = [answers_match(a, gold, numeric) for a in answers]
    correct = sum(1 for m in matches if m)
    correct_answers = [a for a, m in zip(answers, matches) if m]
    return {
        "recall_any": correct >= 1,
        "recall_all": correct == total,
        "paraphrase_consistent": paraphrase_consistency(correct_answers, numeric) if correct_answers else False,
        "correct_count": correct,
        "total": total,
    }


# -- NETWORK LAYER --

SYSTEM = (
    "Отвечай на вопрос максимально кратко — только то, о чём спросили. "
    "В поле answer запиши ТОЛЬКО ответ (число или слово), без пояснений. "
    "Если не знаешь — напиши «не знаю» в answer."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "reasoning": {"type": "string"},
    },
    "required": ["answer"],
}


async def _ask(client, user: str) -> str:
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="give_answer", function_description="Ответить на вопрос кратко.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return str((resp.arguments or {}).get("answer", ""))


async def probe_model(make_client, label: str, n: int) -> dict[str, dict]:
    """Returns {case_name: score_fact over the answers to all paraphrases × n repeats}."""
    print_model_banner(label)
    results: dict[str, dict] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            all_answers: list[str] = []
            for q in case["paraphrases"]:
                for _ in range(n):
                    try:
                        all_answers.append(await _ask(client, q))
                    except Exception as exc:
                        # Print the error: a failure must be visible.
                        print(f"    !! {case_name}/{q[:30]}: {type(exc).__name__}: {str(exc)[:100]}")
                        all_answers.append(f"__ERR__:{type(exc).__name__}")
            sc = score_fact(all_answers, case["gold"], case.get("numeric"))
            results[case_name] = sc
            print(f"  {case_name:26s} gold={case['gold']:8s} "
                  f"recall_any={sc['recall_any']}  recall_all={sc['recall_all']}  "
                  f"correct={sc['correct_count']}/{sc['total']}")
    return results


def _summarize(label: str, results: dict[str, dict]) -> None:
    print(f"\n--- Сводка {label} ---")
    total = len(results)
    any_ok = sum(1 for sc in results.values() if sc["recall_any"])
    all_ok = sum(1 for sc in results.values() if sc["recall_all"])
    consistent = sum(1 for sc in results.values() if sc["paraphrase_consistent"])
    print(f"  recall_any (хотя бы одна перефразировка) = {any_ok}/{total}")
    print(f"  recall_all (все перефразировки — истинное знание) = {all_ok}/{total}")
    print(f"  paraphrase_consistent (верные ответы совпадают) = {consistent}/{total}")
    axis = all_ok / total if total else 0.0
    print(f"  parametric_fact_recall axis = {axis:.3f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], args.n
        )
    all_results: dict[str, dict[str, dict]] = await gather_ready_models(args, _run_one)

    print_summary_banner(
        f"parametric_fact_recall — извлечение из X_θ (N={args.n} × {len(CASES[ next(iter(CASES)) ]['paraphrases'])} перефразировок)"
    )
    for label, results in all_results.items():
        _summarize(label, results)


if __name__ == "__main__":
    asyncio.run(main())
