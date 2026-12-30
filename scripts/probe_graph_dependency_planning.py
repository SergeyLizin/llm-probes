"""dependency_planning: a plan that respects precedence constraints.

The model gets the steps of a task and the DEPENDENCIES between them ("T5 cannot start before T2 is
finished") as scattered facts plus noise, and must return an order of steps that satisfies ALL
constraints, without gaps or duplicates. Any valid order is accepted: each constraint is checked on
its own rather than compared with a reference plan.

The DAG is generated deterministically (`gen_dag`), so no judge is needed.

Scoring has a VALIDITY GATE, not a mean of components: an incomplete plan, a duplicate or an unknown
step gives 0. Only for a complete plan the score is precedence_satisfaction, the share of
constraints respected.

Related work: PlanBench, ACPBench.
"""
from __future__ import annotations

import argparse
import asyncio
import random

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

SYSTEM = (
    "Тебе даны шаги задачи и ограничения предшествования между ними («шаг X "
    "нельзя начать, пока не завершён шаг Y») в СЛУЧАЙНОМ порядке; часть фактов "
    "— шумовые (о независимости шагов, не создают ограничений). Верни план — "
    "порядок ВСЕХ перечисленных шагов, соблюдающий каждое ограничение "
    "предшествования. Не пропускай шаги, не дублируй, не добавляй лишних."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "plan": {"type": "array", "items": {"type": "string"},
                 "description": "Упорядоченный список ID шагов, все и только требуемые."},
    },
    "required": ["plan"],
}


# -- GENERATOR (deterministic) --

def gen_dag(n_steps: int, seed: int = 0, extra: int | None = None) -> dict:
    """Deterministic dependency DAG with INDEPENDENT PARALLEL BRANCHES.

    There must be pairs of steps without a transitive path between them, or the noise facts "in any
    order" from serialize_facts would be FALSE. A single chain T1→T2→…→Tn has no such pairs. So the
    steps are split into 2–3 chains with no edges between them, and additional edges (`extra`) are
    added only within a chain.
    """
    rng = random.Random(seed)
    steps = [f"T{i}" for i in range(1, n_steps + 1)]
    edges: set[tuple[str, str]] = set()

    # Split the steps into 2–3 branches. With n_steps <= 3 there is one branch and no noise facts.
    n_branches = min(3, max(1, n_steps // 3))
    branches: list[list[str]] = []
    for i in range(n_branches):
        start = i * (n_steps // n_branches)
        end = (i + 1) * (n_steps // n_branches) if i < n_branches - 1 else n_steps
        branches.append(steps[start:end])

    # Each branch is a chain, which keeps it connected.
    for branch in branches:
        for i in range(len(branch) - 1):
            edges.add((branch[i], branch[i + 1]))

    # extra: additional edges WITHIN branches, never between them.
    k = extra if extra is not None else max(1, n_steps // 3)
    tries = 0
    while len(edges) < len(steps) - n_branches + k and tries < 200:
        branch = rng.choice(branches)
        if len(branch) < 2:
            tries += 1
            continue
        a, b = rng.sample(branch, 2)
        i, j = branch.index(a), branch.index(b)
        if i < j and (a, b) not in edges:
            edges.add((a, b))
        tries += 1

    return {"steps": steps, "edges": edges, "branches": branches}


# -- transitive closure (needed for correct noise facts) --

def _transitive_closure(edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Transitive closure of a set of edges.

    serialize_facts uses it to check that a pair is really independent (no path either way).
    """
    reach = set(edges)
    changed = True
    while changed:
        changed = False
        new = set()
        for (a, b) in reach:
            for (c, d) in edges:
                if b == c and (a, d) not in reach:
                    new.add((a, d))
        if new:
            reach |= new
            changed = True
    return reach


# -- serialization into scattered facts + noise --

def serialize_facts(dag: dict, seed: int = 0, n_noise: int | None = None) -> list[str]:
    """Edges → shuffled natural-language precedence facts + noise facts about independent pairs.
    Deterministic (seed).

    A noise fact "in any order" is generated ONLY for pairs without a transitive path in EITHER
    direction, so it is always TRUE.
    """
    rng = random.Random(seed + 13)
    facts = [f"Шаг {v} нельзя начать, пока не завершён шаг {u}."
             for (u, v) in sorted(dag["edges"])]
    steps = dag["steps"]
    tc = _transitive_closure(dag["edges"])
    nn = n_noise if n_noise is not None else max(2, len(steps) // 3)
    added = 0
    tries = 0
    while added < nn and tries < 500:
        a, b = rng.sample(steps, 2)
        # a pair is independent only if there is NO path a→b or b→a in the transitive closure
        if (a, b) not in tc and (b, a) not in tc:
            facts.append(f"Шаги {a} и {b} можно выполнять в любом порядке "
                         "друг относительно друга.")
            added += 1
        tries += 1
    rng.shuffle(facts)
    return facts


# -- SCORER (deterministic) --

def score_plan(dag: dict, model_out: dict) -> dict:
    """step_recall/precision → duplicate_rate → precedence_satisfaction: the share of edges (u,v) where
    u really comes before v, by FIRST occurrence if there are duplicates.
    """
    plan = model_out.get("plan") if isinstance(model_out, dict) else None
    schema_valid = isinstance(plan, list) and all(isinstance(s, str) for s in plan)
    if not schema_valid:
        return {"schema_valid": False, "step_recall": 0.0, "step_precision": 0.0,
                "duplicate_rate": None, "precedence_satisfaction": None, "score": 0.0}

    required = set(dag["steps"])
    submitted = [s.strip() for s in plan]
    submitted_set = set(submitted)
    step_recall = len(submitted_set & required) / len(required) if required else 0.0
    step_precision = len(submitted_set & required) / len(submitted_set) if submitted_set else 0.0
    duplicate_rate = round(1 - (len(submitted_set) / len(submitted)), 3) if submitted else 0.0

    pos: dict[str, int] = {}
    for i, s in enumerate(submitted):
        if s not in pos:  # position of the FIRST occurrence
            pos[s] = i
    checked = satisfied = 0
    for (u, v) in dag["edges"]:
        if u in pos and v in pos:
            checked += 1
            if pos[u] < pos[v]:
                satisfied += 1
    # NOT 1.0 when checked==0: the plan has no pair of steps joined by an edge, so there was nothing
    # to check. None means "not applicable" and drops out of the mean.
    precedence_satisfaction = (satisfied / checked) if checked else None

    # -- VALIDITY GATE instead of a compensating mean --
    #
    # A plan is either valid or not: high precision cannot make up for a missing step. Duplicates
    # and invented steps are part of the gate too, since they make the plan impossible to execute.
    unknown_rate = (len(submitted_set - required) / len(submitted_set)
                    if submitted_set else 1.0)
    complete = (step_recall == 1.0 and duplicate_rate == 0.0 and unknown_rate == 0.0)
    if not complete:
        # Sub-scores are kept for diagnostics, but the case scores zero.
        score = 0.0
    else:
        # The plan is complete and clean: the score is the order. If there is nothing to check, only
        # validity remains.
        score = precedence_satisfaction if precedence_satisfaction is not None else 1.0
    return {"schema_valid": True, "step_recall": round(step_recall, 3),
            "step_precision": round(step_precision, 3), "duplicate_rate": duplicate_rate,
            "unknown_rate": round(unknown_rate, 3), "plan_complete": complete,
            "precedence_satisfaction": (round(precedence_satisfaction, 3)
                                        if precedence_satisfaction is not None else None),
            "score": round(score, 3)}


# -- NETWORK LAYER --

async def _ask(client, dag: dict, facts: list[str]) -> dict:
    body = "\n".join(f"- {f}" for f in facts)
    user = f"Шаги: {', '.join(dag['steps'])}.\n\nОграничения (в случайном порядке):\n{body}"
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="build_plan", function_description="Вернуть упорядоченный план шагов.",
        # 16384: reasoning models run out of a smaller budget while building the plan.
        max_tokens=16384, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, sizes, seeds, n: int) -> list[dict]:
    print_model_banner(label)
    rows: list[dict] = []
    async with open_client(make_client) as client:
        for sz in sizes:
            for seed in seeds:
                dag = gen_dag(sz, seed)
                facts = serialize_facts(dag, seed)
                for _ in range(n):
                    try:
                        sc = score_plan(dag, await _ask(client, dag, facts))
                    except Exception as exc:
                        print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                        sc = {"schema_valid": False, "step_recall": 0.0, "step_precision": 0.0,
                              "duplicate_rate": None, "precedence_satisfaction": None, "score": 0.0}
                    sc["size"] = sz
                    rows.append(sc)
                r0 = rows[-n]
                print(f"  size={sz:<4d} seed={seed} recall={r0['step_recall']:.2f} "
                      f"precedence={r0['precedence_satisfaction']} score={r0['score']:.2f}")
    return rows

def _summarize(label: str, rows: list[dict]) -> None:
    print(f"\n--- Сводка {label} ---")
    for sz in sorted({r["size"] for r in rows}):
        sub = [r for r in rows if r["size"] == sz]
        recall = sum(r["step_recall"] for r in sub) / len(sub)
        prec_sat = [r["precedence_satisfaction"] for r in sub if r["precedence_satisfaction"] is not None]
        prec = sum(prec_sat) / len(prec_sat) if prec_sat else 0.0
        print(f"  size={sz:<4d} step_recall={recall:.2f} precedence_satisfaction={prec:.2f}")
    axis = sum(r["score"] for r in rows) / len(rows) if rows else 0.0
    print(f"  dependency_planning axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=2)
    # The sizes match the points calibrated for graph_reconstruction after GraphArena.
    ap.add_argument("--sizes", default="5,10,20,30,50", help="Число шагов через запятую.")
    ap.add_argument("--seeds", default="1,2", help="Сиды генерации DAG через запятую.")
    args = ap.parse_args()
    sizes = tuple(int(x) for x in args.sizes.split(",") if x.strip())
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(make_client, cfg["label"], sizes, seeds, args.n)
    all_rows: dict[str, list[dict]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"dependency_planning — sizes={sizes} seeds={seeds} (N={args.n})")
    for label, rows in all_rows.items():
        _summarize(label, rows)

    write_by_level_artifact(
        probe_name="graph_dependency_planning",
        n=args.n,
        models=all_rows,
        level_names=list(sizes),
        get_level_score=lambda rows, sz: (
            sum(r["score"] for r in rows if r["size"] == sz) /
            len([r for r in rows if r["size"] == sz])
            if any(r["size"] == sz for r in rows) else 0.0
        ),  # other seeds mean other graphs, which do not belong in one ladder
        variant="" if sorted(seeds) == [1, 2] else "seeds" + "-".join(map(str, sorted(seeds))),
    )

if __name__ == "__main__":
    asyncio.run(main())
