"""graph_reconstruction: build a graph from scattered facts.

The model gets the edges of a maze graph as SCATTERED facts in random order plus noise facts. It
must restore the edges, keep the topology (reachability) and find a route start→exit. This is much
harder than finding a fact: local facts must be assembled into one consistent model, and a problem
solved over it. Practical analogues: call graphs, data flow, dependency graphs, requirement-to-code
links.

The graph is generated DETERMINISTICALLY and the reference answers are computed by the program
before the text, so no judge is needed.

Metrics:

    edge precision/recall   relations restored;
    reachability accuracy   whether reachability is kept;
    valid-path-rate         every step of the route is a real edge;
    optimality-gap          the model's path length minus the optimum.

The axis is the mean of edge F1, reachability and valid path, so a path guessed on a wrong graph
does not pass.
"""
from __future__ import annotations

import argparse
import asyncio
import random
from collections import defaultdict, deque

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

_RELS = ("east", "west", "north", "south")
_REL_RU = {"east": "на восток", "west": "на запад", "north": "на север", "south": "на юг"}


# -- GENERATOR (deterministic) --

def gen_maze(n_nodes: int, seed: int = 0, extra: int | None = None) -> dict:
    """Deterministic directed maze graph.

    A spanning path R1→…→Rn guarantees that exit is reachable from start; `extra` adds branches and
    cycles. Returns {nodes, edges(set of (u,v)), start, exit}.
    """
    rng = random.Random(seed)
    nodes = [f"R{i}" for i in range(1, n_nodes + 1)]
    edges: set[tuple[str, str]] = set()
    for i in range(n_nodes - 1):  # spanning path → connected
        edges.add((nodes[i], nodes[i + 1]))
    k = extra if extra is not None else max(1, n_nodes // 3)
    tries = 0
    while len(edges) < (n_nodes - 1) + k and tries < 200:
        a, b = rng.sample(nodes, 2)
        if a != b and (a, b) not in edges:
            edges.add((a, b))
        tries += 1
    return {"nodes": nodes, "edges": edges, "start": nodes[0], "exit": nodes[-1]}

def edge_relations(graph: dict, seed: int = 0) -> dict:
    """A deterministic direction (for the text facts) for each edge."""
    rng = random.Random(seed + 7)
    return {e: _RELS[rng.randrange(4)] for e in sorted(graph["edges"])}


# -- ORACLE (deterministic) --

def _adj(edges) -> dict:
    g = defaultdict(list)
    for u, v in edges:
        g[u].append(v)
    return g

def reachable(edges, start: str, target: str) -> bool:
    if start == target:
        return True
    g = _adj(edges)
    seen, dq = {start}, deque([start])
    while dq:
        x = dq.popleft()
        for y in g.get(x, ()):
            if y == target:
                return True
            if y not in seen:
                seen.add(y); dq.append(y)
    return False

def oracle_shortest_path(edges, start: str, target: str) -> list[str] | None:
    """Shortest path start→target by BFS, or None."""
    if start == target:
        return [start]
    g = _adj(edges)
    prev, dq = {start: None}, deque([start])
    while dq:
        x = dq.popleft()
        for y in g.get(x, ()):
            if y not in prev:
                prev[y] = x
                if y == target:
                    path = [y]
                    while prev[path[-1]] is not None:
                        path.append(prev[path[-1]])
                    return list(reversed(path))
                dq.append(y)
    return None


# -- SERIALIZATION INTO FACTS --

def serialize_facts(graph: dict, seed: int = 0, n_distractors: int | None = None) -> list[str]:
    """Edges → shuffled natural-language facts + noise facts (blocked passages that are not edges).
    Deterministic (seed).
    """
    rng = random.Random(seed + 13)
    rels = edge_relations(graph, seed)
    facts = [f"Из комнаты {u} {_REL_RU[rels[(u, v)]]} можно попасть в {v}."
             for (u, v) in sorted(graph["edges"])]
    # distractors: blocked passages between rooms that are NOT connected
    nodes = graph["nodes"]
    nd = n_distractors if n_distractors is not None else max(2, len(nodes) // 3)
    added = 0
    while added < nd:
        a, b = rng.sample(nodes, 2)
        if a != b and (a, b) not in graph["edges"] and (b, a) not in graph["edges"]:
            facts.append(f"Проход из комнаты {a} в комнату {b} заблокирован.")
            added += 1
            graph.setdefault("_distractor_pairs", set()).add((a, b))
    rng.shuffle(facts)
    return facts


# -- SCORER (deterministic) --

def _model_edges(model_out: dict) -> set[tuple[str, str]]:
    out = set()
    for e in (model_out.get("edges") or []):
        if isinstance(e, dict) and e.get("from") and e.get("to"):
            out.add((str(e["from"]).strip(), str(e["to"]).strip()))
    return out

def _valid_path(path, edges, start, target) -> bool:
    if not path or path[0] != start or path[-1] != target:
        return False
    return all((path[i], path[i + 1]) in edges for i in range(len(path) - 1))

def score_reconstruction(graph: dict, model_out: dict) -> dict:
    """Cascade of metrics. model_out: {edges:[{from,to}], path:[str], reachable:bool?}."""
    oracle_e = set(graph["edges"])
    me = _model_edges(model_out)
    inter = len(me & oracle_e)
    edge_p = inter / len(me) if me else 0.0
    edge_r = inter / len(oracle_e) if oracle_e else 0.0
    edge_f1 = (2 * edge_p * edge_r / (edge_p + edge_r)) if (edge_p + edge_r) else 0.0

    start, exit_ = graph["start"], graph["exit"]
    oracle_reach = reachable(oracle_e, start, exit_)
    # reachability on the RESTORED graph
    model_reach_flag = model_out.get("reachable")
    if model_reach_flag is None:
        model_reach = reachable(me, start, exit_) if me else False
    else:
        model_reach = bool(model_reach_flag)
    reach_ok = (model_reach == oracle_reach)

    path = [str(x).strip() for x in (model_out.get("path") or [])]
    valid = _valid_path(path, oracle_e, start, exit_)
    oracle_path = oracle_shortest_path(oracle_e, start, exit_)
    opt_gap = ((len(path) - 1) - (len(oracle_path) - 1)) if (valid and oracle_path) else None

    return {
        "edge_precision": round(edge_p, 3),
        "edge_recall": round(edge_r, 3),
        "edge_f1": round(edge_f1, 3),
        "reachability_ok": reach_ok,
        "valid_path": valid,
        "optimality_gap": opt_gap,
        # axis: topology (edge_f1) + reachability + valid path
        "score": round((edge_f1 + (1.0 if reach_ok else 0.0) + (1.0 if valid else 0.0)) / 3, 3),
    }


# -- NETWORK LAYER --

SYSTEM = (
    "Тебе дают факты о лабиринте (односторонние проходы между комнатами) в "
    "СЛУЧАЙНОМ порядке; часть фактов — про ЗАБЛОКИРОВАННЫЕ проходы (их использовать "
    "нельзя). Восстанови структуру и найди маршрут от стартовой комнаты до выхода. "
    "Верни: edges (список рёбер {from,to} — только реальные односторонние проходы), "
    "reachable (достижим ли выход), path (список комнат маршрута start→exit, или пусто "
    "если недостижим). Не выдумывай проходов, которых нет в фактах."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "edges": {"type": "array", "items": {
            "type": "object",
            "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
            "required": ["from", "to"]}},
        "reachable": {"type": "boolean"},
        "path": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["edges", "reachable", "path"],
}

async def _ask(client, graph: dict, facts: list[str], *,
               structured_mode: str | None = None) -> dict:
    body = "\n".join(f"- {f}" for f in facts)
    user = (f"Стартовая комната: {graph['start']}. Выход: комната {graph['exit']}.\n"
            f"Факты о лабиринте:\n{body}")
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="reconstruct_maze",
        function_description="Восстановить граф лабиринта и маршрут.",
        # 32768: some reasoning models spend 16384 tokens on thinking and return empty content; a
        # length retry would then mean two full generations per case. Models that answer briefly are
        # not affected.
        max_tokens=32768, temperature=0,
        mode=structured_mode or "function_call",
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, sizes, seeds, n: int,
                      *, structured_mode: str | None = None) -> list[dict]:
    print_model_banner(label)
    rows: list[dict] = []
    async with open_client(make_client) as client:
        for sz in sizes:
            for seed in seeds:
                graph = gen_maze(sz, seed)
                facts = serialize_facts(graph, seed)
                for _ in range(n):
                    try:
                        sc = score_reconstruction(graph, await _ask(
                            client, graph, facts, structured_mode=structured_mode))
                    except Exception as exc:
                        # Print the type and message: a failure must be visible.
                        print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                        sc = {"edge_f1": 0.0, "reachability_ok": False, "valid_path": False,
                              "optimality_gap": None, "score": 0.0}
                    sc["size"] = sz
                    rows.append(sc)
                r0 = rows[-n]
                print(f"  size={sz:<4d} seed={seed} edge_f1={r0['edge_f1']:.2f} "
                      f"reach={r0['reachability_ok']} valid_path={r0['valid_path']} score={r0['score']:.2f}")
    return rows

def _summarize(label: str, rows: list[dict]) -> None:
    print(f"\n--- Сводка {label} ---")
    def mean(key, pred=lambda r: True):
        sub = [r for r in rows if pred(r)]
        return sum(r[key] for r in sub) / len(sub) if sub else 0.0
    for sz in sorted({r["size"] for r in rows}):
        sub = [r for r in rows if r["size"] == sz]
        f1 = sum(r["edge_f1"] for r in sub) / len(sub)
        reach = sum(1 for r in sub if r["reachability_ok"]) / len(sub)
        vp = sum(1 for r in sub if r["valid_path"]) / len(sub)
        print(f"  size={sz:<4d} edge_f1={f1:.2f} reachability={reach:.2f} valid_path={vp:.2f}")
    axis = mean("score")
    print(f"  edge_f1={mean('edge_f1'):.2f}  reachability={sum(1 for r in rows if r['reachability_ok'])/len(rows):.2f}  "
          f"valid_path={sum(1 for r in rows if r['valid_path'])/len(rows):.2f}")
    print(f"  graph_reconstruction axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=2)
    # Calibrated on GraphArena (ICLR 2025), where accuracy breaks down at 20–30 nodes. PlanarBench:
    # the number of EDGES predicts difficulty better than the number of nodes, so `extra` of
    # gen_maze is worth varying too.
    ap.add_argument("--sizes", default="5,10,20,30,50", help="Размеры графа (число узлов) через запятую.")
    ap.add_argument("--seeds", default="1,2", help="Сиды генерации графа через запятую.")
    args = ap.parse_args()
    sizes = tuple(int(x) for x in args.sizes.split(",") if x.strip())
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], sizes, seeds, args.n,
            structured_mode=cfg.get("structured_mode"),
        )
    all_rows: dict[str, list[dict]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"graph_reconstruction (G3) — sizes={sizes} seeds={seeds} (N={args.n})")
    for label, rows in all_rows.items():
        _summarize(label, rows)

    write_by_level_artifact(
        probe_name="graph_reconstruction",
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
