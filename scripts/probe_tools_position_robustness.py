"""tools_position_robustness: does the choice depend on the position of the right tool in the catalogue?

The size of the catalogue N and the density of competitors k are fixed; the POSITION of the target
varies from first to last. At the top level the order of the fillers is also shuffled in every repeat
(`shuffle_seed=rep_index`): the answer must not depend on the order of the noise.

    L0     position 0% (first);
    L1-L4  20/40/60/80%;
    L5     100% (last) + a random order of fillers.

Metrics: `position_degradation` (max − min over positions) and `permutation_flip_rate` (the share of
repeats at L5 that differ from the majority outcome).

Tools, cases and pure functions come from `probe_tools_routing_scalability`.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    write_by_level_artifact,
)
from probe_tools_routing_scalability import (  # noqa: E402
    CASES,
    SYSTEM,
    _route,
    build_toolset,
    classify,
    curve,
)

# L0..L5: position of the target in %.
LEVELS = (0, 20, 40, 60, 80, 100)
N_DEFAULT = 50  # fixed catalogue size for the position sweep
K_DEFAULT = 10  # fixed density of competitors


def position_degradation(acc_by_pos: dict[int, float]) -> float:
    """Positional Degradation Index = max(acc) − min(acc) over positions of the target.

    0 means that the position does not matter; above 0 some positions are worse (typically the middle
    or the end).
    """
    if not acc_by_pos:
        return 0.0
    vals = list(acc_by_pos.values())
    return round(max(vals) - min(vals), 3)

def permutation_flip_rate(cats: list[str]) -> float:
    """Share of repeats (the same content, another shuffle_seed) whose outcome differs from the
    MAJORITY.
    """
    if not cats:
        return 0.0
    majority = max(set(cats), key=cats.count)
    return round(sum(1 for c in cats if c != majority) / len(cats), 3)


# -- NETWORK LAYER -- `_route` comes from probe_tools_routing_scalability.

async def probe_model(make_client, label: str, position_n: int, poslevels: list[int],
                      pos_k: int, n: int) -> dict:
    print_model_banner(label, "POSITION")
    top = max(poslevels)
    by_pos: dict[int, list[str]] = defaultdict(list)
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            for pct in poslevels:
                cats = []
                for i in range(n):
                    seed = i if pct == top else None
                    toolset = build_toolset(case, position_n, k_hard=pos_k,
                                            position_pct=pct, shuffle_seed=seed)
                    names = {t["name"] for t in toolset}
                    try:
                        cat = classify(await _route(client, case, toolset), case, names)
                    except Exception:
                        cat = "no_selection"
                    cats.append(cat)
                    by_pos[pct].append(cat)
                acc = sum(1 for c in cats if c == "correct") / len(cats)
                print(f"  {case_name:22s} pos={pct:>3d}% acc={acc:.2f}  "
                      f"{dict((c, cats.count(c)) for c in set(cats))}")
    return by_pos

def _summarize(label: str, by_pos: dict[int, list[str]], poslevels: list[int]) -> None:
    print(f"\n--- Сводка {label} ---")
    acc_by_pos = curve(by_pos)
    for pct in sorted(acc_by_pos):
        cats = by_pos[pct]
        dist = {c: cats.count(c) for c in ("correct", "semantic_overlap", "wrong_route", "no_selection") if cats.count(c)}
        print(f"  acc[pos={pct:>3d}%] = {acc_by_pos[pct]:.2f}   {dist}")
    top = max(poslevels)
    flip = permutation_flip_rate(by_pos.get(top, []))
    total = sum(len(v) for v in by_pos.values())
    corr = sum(1 for v in by_pos.values() for c in v if c == "correct")
    axis = round(corr / total, 3) if total else 0.0
    print(f"  position_degradation = {position_degradation(acc_by_pos)}   "
          f"permutation_flip_rate(L5) = {flip}   "
          f"tools_position_robustness axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=2)
    ap.add_argument("--n-catalog", type=int, default=N_DEFAULT, dest="n_catalog",
                    help="Фикс. размер каталога для свипа позиции.")
    ap.add_argument("--k", type=int, default=K_DEFAULT,
                    help="Фикс. плотность конкурентов.")
    ap.add_argument("--poslevels", default=",".join(map(str, LEVELS)),
                    help="Позиции цели в %% через запятую, L0..L5 (0,20,40,60,80,100).")
    args = ap.parse_args()
    poslevels = [int(x) for x in args.poslevels.split(",") if x.strip()]

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], args.n_catalog, poslevels, args.k, args.n)
    all_results: dict[str, dict] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"tools_position_robustness — N={args.n_catalog} k={args.k} "
                        f"pos={poslevels} (N={args.n})")
    for label, by_pos in all_results.items():
        _summarize(label, by_pos, poslevels)

    write_by_level_artifact(
        probe_name="tools_position_robustness",
        n=args.n,
        models=all_results,
        level_names=list(poslevels),
        get_level_score=lambda by_pos, pct: (
            sum(c == "correct" for c in by_pos.get(pct, [])), len(by_pos.get(pct, []))
        ),
        # another catalogue size or number of competitors is another difficulty and does not belong
        # in one ladder
        variant="" if (args.n_catalog, args.k) == (N_DEFAULT, K_DEFAULT) else f"catalog{args.n_catalog}-k{args.k}",
    )

if __name__ == "__main__":
    asyncio.run(main())
