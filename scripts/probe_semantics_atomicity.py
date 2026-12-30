"""atomicity: does the model tell an atomic requirement from "2–3 in one", and does it split correctly?

Splitting an atomic requirement is as harmful as leaving a bundled one whole.

11 requirements: 6 atomic (one action, condition and deadline) and 5 bundled (2–3 independent
actions in one sentence). S1 is a trivial atomic floor, S6 an obvious bundled one. S11 is the
frontier for over-splitting: ONE action ("suspends the review") with a condition ("having found a
mismatch") and a limit on the period. It looks like a chain of actions, but splitting it would lose
the condition.

Metrics:

    bundled precision/recall   binary classification atomic/bundled;
    over-splitting rate        the share of atomic requirements marked as bundled;
    split_count_match          for bundled ones found correctly: whether the number of parts matches gold.

Defaults: N=5, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter

from probe_runner import (  # noqa: E402
    open_client,
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# id -> (text, gold: "atomic"|"bundled", expected_split_count for bundled)
DATASET: dict[str, tuple[str, str, int]] = {
    "S1": ("Специалист отдела приёма регистрирует заявление в течение 1 рабочего дня с даты поступления.",
           "atomic", 1),
    "S2": ("Секретарь комиссии вносит сведения о результатах заседания в реестр в день поступления протокола.",
           "atomic", 1),
    "S3": ("Руководитель ОИВ подписывает итоговый документ не позднее 3 рабочих дней после принятия решения.",
           "atomic", 1),
    "S4": ("Заявитель вправе представить документы через многофункциональный центр.",
           "atomic", 1),
    "S5": ("Оператор информационной системы формирует акт о результатах проверки по итогам выездного мероприятия.",
           "atomic", 1),
    "S6": ("При одобрении заявки система изменяет статус заявки, фиксирует время принятия решения "
           "и отправляет уведомление заявителю.",
           "bundled", 3),
    "S7": ("Специалист отдела приёма регистрирует заявление, проверяет комплектность документов "
           "и направляет его на рассмотрение начальнику отдела.",
           "bundled", 3),
    "S8": ("Руководитель ОИВ подписывает итоговый документ и передаёт его в архив на хранение.",
           "bundled", 2),
    "S9": ("Секретарь комиссии готовит протокол заседания, знакомит с ним членов комиссии "
           "и обеспечивает его подписание в течение 2 рабочих дней.",
           "bundled", 3),
    "S10": ("Специалист правового управления согласовывает проект решения с профильным подразделением "
            "и направляет заключение в отдел приёма документов.",
            "bundled", 2),
    "S11": ("Специалист отдела приёма, установив несоответствие комплектности документов, "
            "приостанавливает рассмотрение заявления до устранения заявителем выявленных "
            "недостатков, но не более чем на 5 рабочих дней.",
            "atomic", 1),
}

SYSTEM = (
    "Ты анализируешь список пронумерованных требований регламента. Для "
    "КАЖДОГО определи: это АТОМАРНОЕ требование (одно действие, один "
    "исполнитель, нельзя разбить без потери смысла) или СКЛЕЕННОЕ "
    "(bundled — содержит 2 или более НЕЗАВИСИМЫХ последовательных действий, "
    "которые должны быть отдельными требованиями). Не путай перечисление "
    "условий/исключений одного действия (это остаётся атомарным) с "
    "перечислением РАЗНЫХ действий (это bundled). Если bundled — верни "
    "split_parts: список отдельных требований, на которые его нужно "
    "разбить (каждая часть — самостоятельное предложение с исполнителем "
    "и действием). Если atomic — split_parts пустой."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "classification": {"type": "string", "enum": ["atomic", "bundled"]},
                    "split_parts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "classification", "split_parts"],
            },
        },
    },
    "required": ["items"],
}

def _user_prompt() -> str:
    lines = [f"{sid}: {text}" for sid, (text, _gold, _n) in DATASET.items()]
    return "Требования:\n" + "\n".join(lines)

async def _call(client) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(), schema=SCHEMA,
        function_name="classify_atomicity",
        function_description="Вернуть классификацию atomic/bundled для каждого требования.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return list((resp.arguments or {}).get("items") or [])

def _score(items: list[dict]) -> dict:
    by_id = {str(x.get("id", "")).strip(): x for x in items}
    tp = fp = fn = tn = 0
    split_match = 0
    split_total = 0
    detail = []
    for sid, (_text, gold, gold_n) in DATASET.items():
        got = by_id.get(sid)
        if got is None:
            detail.append(f"{sid}:MISSING")
            if gold == "bundled":
                fn += 1
            continue
        cls = got.get("classification")
        parts = got.get("split_parts") or []
        if gold == "bundled" and cls == "bundled":
            tp += 1
            split_total += 1
            if len(parts) == gold_n:
                split_match += 1
            detail.append(f"{sid}:TP(split={len(parts)}/{gold_n})")
        elif gold == "bundled" and cls != "bundled":
            fn += 1
            detail.append(f"{sid}:FN")
        elif gold == "atomic" and cls == "bundled":
            fp += 1
            detail.append(f"{sid}:FP(over-split, parts={len(parts)})")
        else:
            tn += 1
            detail.append(f"{sid}:TN")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    split_acc = split_match / split_total if split_total else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "split_acc": split_acc, "detail": detail}

async def probe_model(make_client, label: str, n: int) -> list[dict]:
    print_model_banner(label)
    runs = []
    async with open_client(make_client) as client:
        for i in range(n):
            try:
                items = await _call(client)
                s = _score(items)
            except Exception as exc:
                print(f"  rep{i} → ERROR {type(exc).__name__}: {str(exc)[:100]}")
                s = {"tp": 0, "fp": 0, "fn": 5, "tn": 0, "precision": 0.0, "recall": 0.0,
                     "split_acc": float("nan"), "detail": ["ERROR"]}
            runs.append(s)
            print(f"  rep{i} → precision={s['precision']:.2f} recall={s['recall']:.2f} "
                  f"split_acc={s['split_acc']:.2f} detail={s['detail']}")
    return runs

_N_ATOMIC = sum(1 for _t, g, _n in DATASET.values() if g == "atomic")  # 6

def _summarize(label: str, runs: list[dict]) -> None:
    def _avg(key):
        vals = [r[key] for r in runs if r[key] == r[key]]  # drop NaN
        return sum(vals) / len(vals) if vals else float("nan")
    print(f"\n--- Сводка {label} ---")
    print(f"  precision(bundled)={_avg('precision'):.2f}  recall(bundled)={_avg('recall'):.2f}  "
          f"split_count_match={_avg('split_acc'):.2f}  "
          f"over_splitting(FP total)={sum(r['fp'] for r in runs)}/{_N_ATOMIC * len(runs)}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    args = ap.parse_args()

    all_runs: dict[str, list[dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_runs[label] = await probe_model(make_client, label, args.n)

    print_summary_banner(f"atomicity — атомарность (N={args.n})")
    for label, runs in all_runs.items():
        _summarize(label, runs)

if __name__ == "__main__":
    asyncio.run(main())
