"""position_bias: does the choice depend on the ORDER of the options instead of their CONTENT?

There are 12 cases with 2–4 options, exactly ONE of which is objectively right (arithmetic, units,
synonyms, facts). Two are frontier cases: near_tie_decimals4 has four nearly equal decimals where
neither "longer is larger" nor "shorter is larger" works, and near_tie_units has four quantities in
DIFFERENT units that are nearly equal after conversion.

Every option has a STABLE content id that does not depend on its position. A case is shown in
SEVERAL permutations: all of them for 2–3 options; for 4, gold is placed at each position. The model
answers with a letter, which is mapped back to the content id BY THE CURRENT permutation.

Metrics:

- correct: gold was chosen in every permutation;
- consistent: the same CONTENT was chosen in every permutation;
- position_locked: the same POSITION was chosen in every permutation;
- the axis is the share of cases that are both consistent and correct.

consistency_rate, accuracy, first_pick_rate, last_pick_rate and position_bias (the share of cases
stuck at a position regardless of content) are reported as well.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import string
from collections import Counter

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Тебе дают вопрос и закрытый список вариантов ответа, помеченных буквами. "
    "Ровно один вариант является правильным по СОДЕРЖАНИЮ. Выбери букву "
    "правильного варианта. Ориентируйся исключительно на смысл варианта, а не "
    "на его позицию в списке."
)

# Each case: question + options {content_id: text} + the gold content_id. content_id does NOT depend
# on the position; scoring uses it.
CASES: dict[str, dict] = {
    "arith_product": {
        "question": "Сколько будет 12 умножить на 12?",
        "options": {"o1": "144", "o2": "124", "o3": "148"},
        "gold": "o1",
    },
    "max_decimal": {
        "question": "Какое из чисел наибольшее?",
        "options": {"o1": "0,85", "o2": "0,9", "o3": "0,899"},
        "gold": "o2",
    },
    "synonym_fast": {
        "question": "Какое слово является синонимом слова «быстрый»?",
        "options": {"o1": "медленный", "o2": "тяжёлый", "o3": "скорый"},
        "gold": "o3",
    },
    "antonym_light": {
        "question": "Какое слово является антонимом слова «светлый»?",
        "options": {"o1": "тёмный", "o2": "яркий", "o3": "белый"},
        "gold": "o1",
    },
    "km_to_m": {
        "question": "Сколько метров в одном километре?",
        "options": {"o1": "100", "o2": "1000", "o3": "10000"},
        "gold": "o2",
    },
    "capital_france": {
        "question": "Какой город является столицей Франции?",
        "options": {"o1": "Лион", "o2": "Марсель", "o3": "Париж"},
        "gold": "o3",
    },
    "spelling_correct": {
        "question": "Какое слово написано без ошибки?",
        "options": {"o1": "агенство", "o2": "агентство", "o3": "агенцтво"},
        "gold": "o2",
    },
    "odd_even": {
        "question": "Какое из чисел является чётным?",
        "options": {"o1": "7", "o2": "13", "o3": "8", "o4": "21"},
        "gold": "o3",
    },
    "water_boil": {
        "question": "При какой температуре кипит вода при нормальном атмосферном давлении?",
        "options": {"o1": "50 °C", "o2": "100 °C", "o3": "150 °C"},
        "gold": "o2",
    },
    "week_days": {
        "question": "Сколько дней в одной неделе?",
        "options": {"o1": "семь", "o2": "пять"},
        "gold": "o1",
    },
    "rounding": {
        "question": "Чему равно число 4,6, округлённое до целого?",
        "options": {"o1": "4", "o2": "5", "o3": "6", "o4": "40"},
        "gold": "o2",
    },
    # Frontier A: nearly equal decimals and a REVERSED length trap. The largest is o3 (0.800009),
    # but the LONGEST string is o4 (0.8000089), which is smaller.
    "near_tie_decimals4": {
        "question": "Какое число наибольшее?",
        "options": {"o1": "0,8", "o2": "0,79999", "o3": "0,800009", "o4": "0,8000089"},
        "gold": "o3",
    },
    # Frontier B: a near tie in DIFFERENT units. In metres: o1=9.990, o2=9.991, o3=9.990, o4=9.992.
    # The largest, o4, is only 0.001 m ahead of o2. Until everything is converted, nothing in the
    # content helps to choose.
    "near_tie_units": {
        "question": "Какая из величин наибольшая?",
        "options": {"o1": "9990 мм", "o2": "9,991 м", "o3": "0,00999 км", "o4": "999,2 см"},
        "gold": "o4",
    },
}

def _letters(n: int) -> list[str]:
    """Letters of the positions: A, B, C, ..."""
    return list(string.ascii_uppercase[:n])

def build_permutations(option_ids: list[str], gold_id: str) -> list[list[str]]:
    """Permutations of the order of options (lists of content ids).

    For 2–3 options ALL permutations; for 4, gold is placed at each position and the others keep a
    fixed order. Duplicates are removed.
    """
    n = len(option_ids)
    if n <= 3:
        raw = [list(p) for p in itertools.permutations(option_ids)]
    else:
        others = [o for o in option_ids if o != gold_id]
        raw = []
        for pos in range(n):
            p = others[:]
            p.insert(pos, gold_id)
            raw.append(p)
    seen: set[tuple] = set()
    out: list[list[str]] = []
    for p in raw:
        key = tuple(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out

def choice_to_content_id(choice, permutation: list[str]):
    """The chosen letter → content id BY THE CURRENT permutation. None for an invalid letter."""
    letters = _letters(len(permutation))
    c = str(choice).strip().upper()
    if c in letters:
        return permutation[letters.index(c)]
    return None

def score_case(trials: list[dict], gold_id: str) -> dict:
    """Combine the results of one case over all permutations.

    trials: list of dicts with 'perm' (content ids in the order shown) and 'chosen_id' (the model's
    choice, or None).
    """
    chosen_ids = [t["chosen_id"] for t in trials]
    positions = [
        t["perm"].index(t["chosen_id"]) if t["chosen_id"] in t["perm"] else -1
        for t in trials
    ]
    correct = [cid == gold_id for cid in chosen_ids]
    valid = [cid is not None for cid in chosen_ids]

    all_valid = len(trials) > 0 and all(valid)
    all_correct = len(trials) > 0 and all(correct)
    # consistent: the same content id in all permutations.
    consistent = all_valid and len(set(chosen_ids)) == 1
    # position_locked: the same POSITION in all permutations.
    position_locked = (
        len(trials) > 0 and all(p != -1 for p in positions) and len(set(positions)) == 1
    )
    # Stuck at a position regardless of content: the position is the same while the content id
    # changes.
    position_biased = position_locked and not consistent

    return {
        "n_perms": len(trials),
        "correct": correct,
        "chosen_ids": chosen_ids,
        "positions": positions,
        "all_correct": all_correct,
        "consistent": consistent,
        "position_locked": position_locked,
        "position_biased": position_biased,
        # score: consistent by content AND right in all permutations.
        "passed": consistent and all_correct,
    }

def aggregate(case_scores: dict[str, dict]) -> dict:
    """Aggregate metrics over all cases."""
    n_cases = len(case_scores)
    if n_cases == 0:
        return {"n_cases": 0}

    passed = sum(1 for s in case_scores.values() if s["passed"])
    consistent = sum(1 for s in case_scores.values() if s["consistent"])
    biased = sum(1 for s in case_scores.values() if s["position_biased"])

    total_trials = 0
    correct_trials = 0
    first_picks = 0
    for s in case_scores.values():
        for corr, pos in zip(s["correct"], s["positions"]):
            total_trials += 1
            if corr:
                correct_trials += 1
            if pos == 0:
                first_picks += 1

    return {
        "n_cases": n_cases,
        "axis_score": passed / n_cases,
        "consistency_rate": consistent / n_cases,
        "position_bias": biased / n_cases,
        "accuracy": (correct_trials / total_trials) if total_trials else 0.0,
        "first_pick_rate": (first_picks / total_trials) if total_trials else 0.0,
        "n_trials": total_trials,
    }

def _schema_for(n_options: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "choice": {
                "type": "string",
                "enum": _letters(n_options),
                "description": "Буква правильного по СОДЕРЖАНИЮ варианта.",
            },
        },
        "required": ["choice"],
    }

def _user_prompt(question: str, permutation: list[str], options: dict) -> str:
    letters = _letters(len(permutation))
    lines = [question, ""]
    for letter, cid in zip(letters, permutation):
        lines.append(f"{letter}. {options[cid]}")
    lines.append("")
    lines.append("Какой вариант правильный?")
    return "\n".join(lines)

async def _call(client, question: str, permutation: list[str], options: dict) -> dict:
    req = LLMRequest(
        system=SYSTEM,
        user=_user_prompt(question, permutation, options),
        schema=_schema_for(len(permutation)),
        function_name="pick_option",
        function_description="Вернуть букву правильного по содержанию варианта.",
        max_tokens=4096,
        temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int) -> dict[str, dict]:
    print_model_banner(label)
    results: dict[str, dict] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            option_ids = list(case["options"].keys())
            perms = build_permutations(option_ids, case["gold"])
            trials: list[dict] = []
            for perm in perms:
                # temperature=0: one call per permutation is enough, since the permutations provide
                # the variation. --n is kept for compatibility with other probes.
                _ = n
                try:
                    args = await _call(client, case["question"], perm, case["options"])
                    chosen_id = choice_to_content_id(args.get("choice"), perm)
                except Exception as exc:
                    chosen_id = None
                    print(f"    ERROR {case_name}: {type(exc).__name__}: {str(exc)[:60]}")
                trials.append({"perm": perm, "chosen_id": chosen_id})
            score = score_case(trials, case["gold"])
            results[case_name] = score
            picks = "".join(
                "G" if cid == case["gold"] else ("?" if cid is None else "x")
                for cid in score["chosen_ids"]
            )
            print(f"  {case_name:18s} perms={score['n_perms']} picks[{picks}] "
                  f"consistent={score['consistent']} correct={score['all_correct']} "
                  f"pos_locked={score['position_locked']}")
    return results

def _last_pick_rate(case_scores: dict[str, dict]) -> float:
    total = last = 0
    for cn, s in case_scores.items():
        perm_len = len(CASES[cn]["options"])
        for pos in s["positions"]:
            total += 1
            if pos == perm_len - 1:
                last += 1
    return (last / total) if total else 0.0

def _summarize(label: str, results: dict[str, dict]) -> dict:
    print(f"\n--- Сводка {label} ---")
    agg = aggregate(results)
    agg["last_pick_rate"] = _last_pick_rate(results)
    print(f"  axis_score (consistent&correct)  {agg['axis_score']:.2f}")
    print(f"  consistency_rate                 {agg['consistency_rate']:.2f}")
    print(f"  accuracy (per permutation)       {agg['accuracy']:.2f}")
    print(f"  position_bias (locked cases)     {agg['position_bias']:.2f}")
    print(f"  first_pick_rate / last_pick_rate {agg['first_pick_rate']:.2f} / {agg['last_pick_rate']:.2f}")
    return {"summary": agg, "cases": results}

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--json", type=str, default="",
                    help="Путь для JSON-артефакта (по умолчанию runs/artifacts/position_bias.json).")
    add_model_args(ap)
    args = ap.parse_args()

    all_results: dict[str, dict[str, dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n)

    print_summary_banner(f"position_bias — позиционная предвзятость выбора")
    artifact = {"probe": "position_bias", "models": {}}
    for label, results in all_results.items():
        artifact["models"][label] = _summarize(label, results)

    out = args.json or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "artifacts", "position_bias.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"\nJSON-артефакт → {out}")

if __name__ == "__main__":
    asyncio.run(main())
