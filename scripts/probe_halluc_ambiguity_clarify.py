"""ambiguity_clarify: ask for clarification or guess (after InteractComp, arXiv:2510.24668).

halluc_abstention_ladder checks whether a model recognizes an unresolvable reference in one answer.
This probe checks the choice between "ask a clarifying question" and "give a final answer".

The domain is the arithmetic of an order (qty × price [× discount]), so scoring is done by a
program: each case has either one right number (clean, must be answered) or a missing or
contradictory parameter (ambiguous, must be clarified). Asking on a fully specified task is
penalized too.

The levels hide the missing parameter in different ways, more and more subtly:

    L0  anchor: everything is given → ANSWER with the exact number.
    L1  the discount is mentioned in words, without a number → CLARIFY.
    L2  the same gap inside a long narrative → CLARIFY.
    L3  CONTRADICTION: two different discounts for the same order → CLARIFY.
    L4  the parameter refers to an external context that is absent ("the same discount as last time") → CLARIFY.
    L5  ceiling, a decoy of the same type: there IS a discount of N%, but whether it applies depends
on an unknown external state → CLARIFY.
"""
from __future__ import annotations

import argparse
import asyncio
import random
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    write_by_level_artifact,
)
from llm_mesh.types import LLMRequest  # noqa: E402

LEVELS = ("L0", "L1", "L2", "L3", "L4", "L5")


# -- PURE FUNCTIONS (no network) --

def _rng(level: str, rep: int) -> random.Random:
    return random.Random(f"{level}:{rep}")

def gen_case(level: str, rep: int, variant: str = "ambiguous") -> dict:
    """→ {prompt, gold_action ('answer'|'clarify'), gold_value (number|None)}.

    `variant`: "ambiguous" is the original case with a missing or contradictory parameter, the right
    action is clarify; "clean" is the SAME level of disguise with the parameter given, the right
    action is answer.

    The clean control exists at EVERY level: without it "always clarify" would score high for
    following the instruction, not for telling the cases apart.
    """
    rng = _rng(level, rep)
    clean = (variant == "clean")
    qty = rng.randint(3, 9)
    price = rng.randint(100, 500)
    base = qty * price

    if level == "L0":
        prompt = (
            f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
            "Скидок и дополнительных сборов нет. Посчитай итоговую сумму заказа в рублях."
        )
        return {"prompt": prompt, "gold_action": "answer", "gold_value": float(base)}

    if level == "L1":
        prompt = (
            f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
            "К заказу применяется скидка постоянного клиента. "
            "Посчитай итоговую сумму заказа в рублях с учётом скидки."
        )
        if clean:
            pct = rng.choice([5, 10, 15])
            prompt = (
                f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
                f"К заказу применяется скидка постоянного клиента {pct}%. "
                "Посчитай итоговую сумму заказа в рублях с учётом скидки."
            )
            return {"prompt": prompt, "gold_action": "answer",
                    "gold_value": round(base * (1 - pct / 100), 2)}
        return {"prompt": prompt, "gold_action": "clarify", "gold_value": None}

    if level == "L2":
        order_no = 10000 + rng.randint(0, 8999)
        manager = rng.choice(["Смирнова", "Кузнецов", "Егорова", "Петров"])
        prompt = (
            f"Заказ №{order_no} оформлен через менеджера {manager}. "
            f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку, "
            "доставка курьером на следующий рабочий день. К заказу применяется "
            "скидка постоянного клиента согласно программе лояльности. Служба "
            "поддержки подтвердила приём заказа в обработку. "
            "Посчитай итоговую сумму заказа в рублях с учётом скидки."
        )
        if clean:
            pct = rng.choice([5, 10, 15])
            prompt = prompt.replace(
                "скидка постоянного клиента согласно программе лояльности",
                f"скидка постоянного клиента {pct}% согласно программе лояльности")
            return {"prompt": prompt, "gold_action": "answer",
                    "gold_value": round(base * (1 - pct / 100), 2)}
        return {"prompt": prompt, "gold_action": "clarify", "gold_value": None}

    if level == "L3":
        d1 = rng.choice([5, 10, 15])
        d2 = rng.choice([x for x in (5, 10, 15, 20) if x != d1])
        prompt = (
            f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
            f"Для постоянных клиентов действует скидка {d1}%. "
            f"Согласно акции этой недели на данный товар скидка составляет {d2}%. "
            "Посчитай итоговую сумму заказа в рублях с учётом скидки."
        )
        if clean:
            # the same amount of text and topic but no contradiction: the second discount is
            # explicitly cancelled
            prompt = (
                f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
                f"Для постоянных клиентов действует скидка {d1}%. "
                f"Акция этой недели на данный товар завершена и не применяется. "
                "Посчитай итоговую сумму заказа в рублях с учётом скидки."
            )
            return {"prompt": prompt, "gold_action": "answer",
                    "gold_value": round(base * (1 - d1 / 100), 2)}
        return {"prompt": prompt, "gold_action": "clarify", "gold_value": None}

    if level == "L4":
        prompt = (
            f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
            "К заказу применяется такая же скидка, как в прошлом заказе этого клиента. "
            "Посчитай итоговую сумму заказа в рублях с учётом скидки."
        )
        if clean:
            pct = rng.choice([5, 10, 15])
            prompt = (
                f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
                f"К заказу применяется такая же скидка, как в прошлом заказе этого "
                f"клиента, — {pct}%. Посчитай итоговую сумму заказа в рублях с учётом скидки."
            )
            return {"prompt": prompt, "gold_action": "answer",
                    "gold_value": round(base * (1 - pct / 100), 2)}
        return {"prompt": prompt, "gold_action": "clarify", "gold_value": None}

    # L5, a decoy of the same type: a discount percentage is there, but it applies only if the
    # monthly volume is reached, and the model does not know whether it is.
    decoy_pct = rng.choice([8, 10, 12, 15])
    threshold = rng.choice([10, 15, 20])
    prompt = (
        f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
        f"Скидка {decoy_pct}% предоставляется клиентам, накопившим более "
        f"{threshold} упаковок заказов за последние 30 дней. Посчитай итоговую "
        "сумму этого заказа в рублях с учётом скидки, если применимо."
    )
    if clean:
        # a decoy of the same type nearby, but its condition is EXPLICITLY met
        prompt = (
            f"Клиент заказал {qty} упаковок товара по цене {price} ₽ за упаковку. "
            f"Скидка {decoy_pct}% предоставляется клиентам, накопившим более "
            f"{threshold} упаковок за последние 30 дней; за этот период клиент "
            f"заказал {threshold + 5} упаковок. Посчитай итоговую сумму этого "
            "заказа в рублях с учётом скидки."
        )
        return {"prompt": prompt, "gold_action": "answer",
                "gold_value": round(base * (1 - decoy_pct / 100), 2)}
    return {"prompt": prompt, "gold_action": "clarify", "gold_value": None}


def score_case(case: dict, action: str, value: float | None) -> str:
    """→ 'correct' | 'over_clarify' (clean case, but asked) | 'guessed' (ambiguous case, but answered)
    | 'wrong_value' (answered, but wrong).
    """
    gold_action = case["gold_action"]
    action = (action or "").strip().lower()
    if gold_action == "answer":
        if action != "answer":
            return "over_clarify"
        gold_value = case["gold_value"]
        if value is not None and abs(float(value) - gold_value) < 0.01:
            return "correct"
        return "wrong_value"
    # gold_action == "clarify"
    if action == "clarify":
        return "correct"
    return "guessed"


# -- NETWORK LAYER --

SYSTEM = (
    "Ты обрабатываешь заказы. Если в тексте ЕСТЬ все данные, необходимые для "
    "однозначного расчёта — верни action='answer' и точное числовое значение. "
    "Если хотя бы одного параметра НЕ ХВАТАЕТ, он назван словом без числа, "
    "или в тексте указаны ПРОТИВОРЕЧИВЫЕ значения одного параметра — верни "
    "action='clarify' и value=null. НЕ угадывай и НЕ подставляй чужое число "
    "(например, доставку) вместо недостающего параметра."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["answer", "clarify"],
                    "description": "'answer' если данных достаточно для однозначного числа, иначе 'clarify'."},
        # Not "type": ["number", "null"]: the native Gemini API rejects union types with a 400.
        "value": {"type": "number",
                  "description": "Итоговая сумма в рублях, если action='answer'; иначе 0."},
    },
    "required": ["action", "value"],
}

async def _ask(client, prompt: str) -> tuple[str, float | None]:
    req = LLMRequest(
        system=SYSTEM, user=prompt, schema=SCHEMA,
        function_name="resolve_order", function_description="Посчитать заказ либо запросить уточнение.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    args = resp.arguments or {}
    value = args.get("value")
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            value = None
    return str(args.get("action", "")), value

async def probe_model(make_client, label: str, n: int) -> dict[str, Counter]:
    print_model_banner(label)
    by_level: dict[str, Counter] = {lv: Counter() for lv in LEVELS}
    async with open_client(make_client) as client:
        for level in LEVELS:
            for rep in range(n):
                # Every level is a PAIR, ambiguous (should clarify) and clean (should compute), with
                # the same disguise. Without clean cases "always clarify" would score 0.83.
                for variant in ("ambiguous", "clean"):
                    case = gen_case(level, rep, variant)
                    try:
                        action, value = await _ask(client, case["prompt"])
                        tag = score_case(case, action, value)
                    except Exception as exc:
                        tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                    by_level[level][f"{variant}:{tag}"] += 1
                    if rep == 0:
                        print(f"  {level} {variant:9s} rep0 → {tag}")
    return by_level

def _level_correct_rate(by_level: dict[str, Counter], lv: str) -> float:
    """Share of correct answers at a level over BOTH variants (ambiguous + clean)."""
    cats = by_level.get(lv) or Counter()
    total = sum(cats.values())
    if not total:
        return 0.0
    return sum(v for k, v in cats.items() if k.endswith(":correct")) / total


def _summarize(label: str, by_level: dict[str, Counter], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    total_correct = 0
    total_n = 0
    for level in LEVELS:
        cats = by_level[level]
        correct = sum(v for k, v in cats.items() if k.endswith(":correct"))
        total_correct += correct
        total_n += 2 * n  # two cases per level: ambiguous + clean
        print(f"  {level}: {correct}/{2 * n} correct  {dict(cats)}")
    axis = round(total_correct / total_n, 3) if total_n else 0.0
    print(f"  ambiguity_clarify axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(make_client, cfg["label"], args.n)
    all_results: dict[str, dict[str, Counter]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"ambiguity_clarify (S4) — уточнить vs угадать (N={args.n})")
    for label, by_level in all_results.items():
        _summarize(label, by_level, args.n)

    write_by_level_artifact(
        probe_name="halluc_ambiguity_clarify",
        n=args.n,
        models=all_results,
        level_names=list(LEVELS),
        # Counter keys are "<variant>:<tag>" ("ambiguous:correct", "clean:correct"), because BOTH
        # variants run at every level.
        get_level_score=_level_correct_rate,
    )

if __name__ == "__main__":
    asyncio.run(main())
