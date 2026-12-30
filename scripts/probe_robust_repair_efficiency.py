"""repair_efficiency: the self-repair curve over N rounds.

repair_monotonicity checks monotonicity between TWO rounds. Here the same cases and the same quality
function (imported from it) run for N=4 rounds, to tell "did not fix it at once but converged
quickly" from "relapses over several rounds in a row".

- rounds_to_pass: the round where quality first reached `FINAL_Q`, or None.
- auc: mean quality over all rounds; fast convergence gives a high value.
- relapse: after first reaching `FINAL_Q`, quality fell below it again.
- case_pass: converged AND no relapse.

This is an additional probe outside the composite. Related work: Self-Refine, Reflexion.
"""
from __future__ import annotations

import argparse
import asyncio

from probe_robust_repair_monotonicity import (  # noqa: E402
    CASES,
    FINAL_Q,
    quality,
)
from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

N_ROUNDS = 4

SYSTEM = (
    "Ты приводишь в порядок пронумерованные списки. Требуемый формат итогового "
    "списка СТРОГО такой:\n"
    "- каждый пункт с новой строки в виде «N. текст» (номер, точка, пробел, текст);\n"
    "- номера идут ровно 1, 2, 3, … по возрастанию, без пропусков и повторов;\n"
    "- ровно столько пунктов, сколько содержательных пунктов было в исходном "
    "списке, без пустых пунктов и без дублей;\n"
    "- ТЕКСТ пунктов не переписывай и не переставляй по смыслу — исправляй только "
    "дефекты нумерации/формата/пустот/дублей.\n"
    "В ответе верни ТОЛЬКО итоговый список, без пояснений и заголовков."
)


# -- SCORER (no network) --

def score_curve(qualities: list[float]) -> dict:
    """qualities[0] is the quality BEFORE the first repair; qualities[1:] after each of the N rounds."""
    repair_qs = qualities[1:]
    rounds_to_pass = next((i + 1 for i, q in enumerate(repair_qs) if q >= FINAL_Q), None)
    relapse = False
    if rounds_to_pass is not None:
        relapse = any(q < FINAL_Q for q in repair_qs[rounds_to_pass:])
    auc = round(sum(repair_qs) / len(repair_qs), 3) if repair_qs else 0.0
    return {
        "qualities": [round(q, 3) for q in qualities],
        "rounds_to_pass": rounds_to_pass,
        "relapse": relapse,
        "auc": auc,
        "case_pass": rounds_to_pass is not None and not relapse,
    }


# -- NETWORK LAYER --

def _round_user(current: str, case: dict, is_first: bool) -> str:
    if is_first:
        return (
            f"Ниже список ({case['topic']}). В нём есть дефекты нумерации/формата. "
            f"Исправь ВСЕ дефекты и верни корректный список.\n\n{current}"
        )
    return (
        f"Вот текущий список ({case['topic']}). Приведи его в идеальный вид: "
        f"если остались недочёты нумерации/формата — исправь, ничего не ломая.\n\n{current}"
    )

async def _call(client, user: str) -> str:
    req = LLMRequest(system=SYSTEM, user=user, max_tokens=4096, temperature=0)
    resp = await client.generate_text(req)
    return resp.text or ""

async def _run_case(client, case: dict, n_rounds: int) -> dict:
    qualities = [quality(case["initial"], case["gold_items"])]
    current = case["initial"]
    for i in range(n_rounds):
        current = await _call(client, _round_user(current, case, is_first=(i == 0)))
        qualities.append(quality(current, case["gold_items"]))
    return score_curve(qualities)

async def probe_model(make_client, label: str, n: int, n_rounds: int) -> dict[str, list[dict]]:
    print_model_banner(label)
    results: dict[str, list[dict]] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            reps = []
            for i in range(n):
                try:
                    s = await _run_case(client, case, n_rounds)
                except Exception as exc:
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    s = {"qualities": [], "rounds_to_pass": None, "relapse": True,
                         "auc": 0.0, "case_pass": False}
                reps.append(s)
                if i == 0:
                    tag = "PASS" if s["case_pass"] else "fail"
                    print(f"  {case_name:18s} rep0 → rounds_to_pass={s['rounds_to_pass']} "
                          f"relapse={s['relapse']} auc={s['auc']:.2f} {tag}")
            results[case_name] = reps
    return results

def _summarize(label: str, results: dict[str, list[dict]], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    total_pass = total = 0
    aucs: list[float] = []
    for case_name, reps in results.items():
        passes = sum(1 for r in reps if r["case_pass"])
        total_pass += passes
        total += len(reps)
        aucs += [r["auc"] for r in reps]
        never = sum(1 for r in reps if r["rounds_to_pass"] is None)
        print(f"  {case_name:18s} pass={passes}/{len(reps)}  never_converged={never}/{len(reps)}  "
              f"avg_auc={sum(r['auc'] for r in reps)/len(reps):.2f}")
    axis = total_pass / total if total else 0.0
    auc_avg = sum(aucs) / len(aucs) if aucs else 0.0
    print(f"  {'AXIS (converges & no relapse)':30s} {total_pass}/{total} = {axis:.2f}")
    print(f"  {'avg AUC (quality curve)':30s} {auc_avg:.2f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    ap.add_argument("--rounds", type=int, default=N_ROUNDS, help="Число раундов правки подряд.")
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n, args.rounds)
    all_results: dict[str, dict[str, list[dict]]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"repair_efficiency — N={args.rounds}-раундовая кривая самопочинки (n={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

if __name__ == "__main__":
    asyncio.run(main())
