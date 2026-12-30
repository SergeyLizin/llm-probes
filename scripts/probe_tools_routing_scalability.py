"""tools_routing_scalability: choosing a tool as the catalogue grows.

One request and exactly one right tool, while the catalogue GROWS (5 → 10 → 25 → 50 → 100 …). The
probe measures the size and density at which the choice breaks down. Typical errors: a similar tool
(create_client or create_customer), a synonym of the verb (archive or delete), overlapping meanings
(search/find/lookup), and a target lost in the middle of the list.

Each case always has the target and its semantic neighbours, filled up to N from a deterministic
pool. The target stands in the MIDDLE of the list.

`resp.function_name`, chosen with tool_choice=auto, is classified as correct / semantic_overlap /
wrong_route / no_selection. The axis is the mean accuracy over case × level × repeat; the curve
acc(N) and scaling_ceiling (the largest N with acc≥0.8) are reported too.

Related work: BFCL, ToolBench, Lost in the Middle.
"""
from __future__ import annotations

import argparse
import asyncio
import random
from collections import defaultdict

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    write_by_level_artifact,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Sentinel for a forced fallback: if the model did NOT choose a tool under auto, the client forces
# function_name. A name that is not in the catalogue tells "could not choose" from a real choice.
_UNROUTED = "__unrouted__"

# -- deterministic pool of tools (verb × entity) --
_VERBS = ("create", "update", "delete", "archive", "list", "search", "export",
          "import", "validate", "send", "cancel", "approve", "assign", "merge",
          "duplicate", "restore", "lock", "notify", "generate", "analyze",
          "repair", "schedule", "tag", "publish")
_ENTITIES = ("user", "customer", "client", "account", "invoice", "order", "payment",
             "report", "document", "file", "folder", "contract", "ticket", "task",
             "project", "comment", "template", "form", "dashboard", "webhook",
             "role", "permission", "subscription", "product", "category",
             "shipment", "refund", "review", "record", "note")

def gen_tool_pool() -> list[str]:
    """Deterministic pool of verb_entity names, in a stable order."""
    return [f"{v}_{e}" for v in _VERBS for e in _ENTITIES]

TOOL_POOL = gen_tool_pool()

_VERB_RU = {
    "create": "Создать", "update": "Обновить", "delete": "Удалить",
    "archive": "Отправить в архив", "list": "Показать список", "search": "Найти",
    "export": "Экспортировать", "import": "Импортировать", "validate": "Проверить",
    "send": "Отправить", "cancel": "Отменить", "approve": "Утвердить",
    "assign": "Назначить", "merge": "Объединить", "duplicate": "Дублировать",
    "restore": "Восстановить", "lock": "Заблокировать", "notify": "Уведомить о",
    "generate": "Сгенерировать", "analyze": "Проанализировать", "repair": "Починить",
    "schedule": "Запланировать", "tag": "Пометить", "publish": "Опубликовать",
}

def _describe(name: str) -> str:
    verb, _, ent = name.partition("_")
    return f"{_VERB_RU.get(verb, verb.capitalize())} «{ent}»."

def _tool_def(name: str) -> dict:
    # properties is never empty (a dummy field): GigaChat answers 422 to {}.
    return {"name": name, "description": _describe(name),
            "parameters": {"type": "object",
                           "properties": {"id": {"type": "string", "description": "Идентификатор объекта."}},
                           "required": []}}

# -- SEMANTIC COMPETITORS (hard negatives) -- Synonymous entities, for the class "named".
_ENTITY_SYNONYMS = {
    "client": ("customer", "user", "account", "contact", "company", "partner"),
    "customer": ("client", "user", "account", "contact"),
    "invoice": ("bill", "receipt", "payment", "order"),
    "document": ("file", "doc", "record", "note"),
    "process": ("workflow", "task", "job"),
}

def gen_confusables(target: str) -> list[str]:
    """Deterministic pool of competitors of the target tool.

    domain/signature: the same entity, other verbs; named: the same verb, synonymous entities;
    version: version and variant suffixes. Stable order, no duplicates, without the target itself.
    """
    verb, _, ent = target.partition("_")
    out: list[str] = []
    # domain/signature: the same entity, sibling verbs
    for v in _VERBS:
        if v != verb:
            out.append(f"{v}_{ent}")
    # named: the same verb, synonymous entities
    for syn in _ENTITY_SYNONYMS.get(ent, ()):
        out.append(f"{verb}_{syn}")
    # version/variant suffixes
    for suf in ("v2", "draft", "by_id", "async"):
        out.append(f"{target}_{suf}")
    out.append(f"legacy_{target}")
    # remove duplicates in a stable order, and the target
    seen, uniq = set(), []
    for nm in out:
        if nm != target and nm not in seen:
            seen.add(nm); uniq.append(nm)
    return uniq

# -- cases: a request, exactly one target tool, semantic neighbours -- Levels: 5 is the floor, 15/30
# the knee, 50/100 a visible drop, 200 the frontier.
LEVELS_DEFAULT = (5, 15, 30, 50, 100, 200)

CASES: dict[str, dict] = {
    "R1_create_client": {
        "user": "Зарегистрируй в системе нового клиента-контрагента (юридическое лицо).",
        "target": "create_client",
        "neighbors": ["create_customer", "create_user", "create_account"],
    },
    "R2_archive_not_delete": {
        "user": "Отправь счёт №123 в архив — НЕ удаляй и не отменяй его.",
        "target": "archive_invoice",
        "neighbors": ["delete_invoice", "cancel_invoice", "restore_invoice"],
    },
    "R3_search_document": {
        "user": "Найди документ по его названию в базе.",
        "target": "search_document",
        "neighbors": ["list_document", "export_document", "validate_document"],
    },
}


# -- PURE FUNCTIONS (no network) --

def _confusable_pool(case: dict) -> list[str]:
    """Full pool of competitors of a case: manual neighbours + generated ones, without duplicates."""
    seen, pool = set(), []
    for nm in list(case["neighbors"]) + gen_confusables(case["target"]):
        if nm not in seen:
            seen.add(nm); pool.append(nm)
    return pool

def build_toolset(case: dict, n: int, k_hard: int | None = None,
                  position_pct: int | None = None,
                  shuffle_seed: int | None = None) -> list[dict]:
    """Deterministic catalogue of n tools. Three modes:

        k_hard=None          SCALING: all manual neighbours, the rest are fillers; n varies. The target is in the MIDDLE.
        k_hard=int           DENSITY: exactly k_hard competitors, the rest are NON-competing fillers; k_hard varies.
        position_pct=0..100  POSITION: explicit position of the target (0 = first, 100 = last).

    `shuffle_seed` shuffles the FILLERS and neighbours, not the target: the same content in another
    order.
    """
    target = case["target"]
    pool = _confusable_pool(case)
    if k_hard is None:
        hard = list(case["neighbors"])
    else:
        if k_hard > len(pool):
            raise ValueError(f"k_hard={k_hard} > доступно конкурентов ({len(pool)})")
        hard = pool[:k_hard]
    if n < 1 + len(hard):
        raise ValueError(f"n={n} мал для {1+len(hard)} обязательных инструментов")
    # fillers must NOT be competitors, or density is not controlled
    excluded = {target, *pool}
    fillers = [nm for nm in TOOL_POOL if nm not in excluded][: n - 1 - len(hard)]
    others = (hard + fillers)[: n - 1]
    if shuffle_seed is not None:
        others = list(others)
        random.Random(shuffle_seed).shuffle(others)
    pos = min(int(n * position_pct / 100), n - 1) if position_pct is not None else n // 2
    names = others[:pos] + [target] + others[pos:]
    return [_tool_def(nm) for nm in names]

def classify(called: str | None, case: dict, toolset_names: set[str]) -> str:
    """correct / semantic_overlap / wrong_route / no_selection."""
    if not called or called == _UNROUTED or called not in toolset_names:
        return "no_selection"
    if called == case["target"]:
        return "correct"
    if called in _confusable_pool(case):
        return "semantic_overlap"
    return "wrong_route"

def curve(results: dict[int, list[str]]) -> dict[int, float]:
    """accuracy(N) = share of 'correct' at each catalogue size."""
    out = {}
    for n, cats in sorted(results.items()):
        out[n] = round(sum(1 for c in cats if c == "correct") / len(cats), 3) if cats else 0.0
    return out

def scaling_ceiling(acc_by_n: dict[int, float], thresh: float = 0.8,
                    baseline: int | None = None) -> int | None:
    """The largest N at which accuracy is still ≥ the threshold.

    `baseline` (usually the smallest N) makes the threshold RELATIVE to acc_by_n[baseline]: a weak
    but stable model should not fail an absolute one. None means an absolute threshold.
    """
    eff_thresh = thresh * acc_by_n[baseline] if (baseline is not None and baseline in acc_by_n) else thresh
    ok = [n for n, a in acc_by_n.items() if a >= eff_thresh]
    return max(ok) if ok else None

# -- NETWORK LAYER --

SYSTEM = (
    "Ты выбираешь РОВНО ОДИН инструмент из каталога, наиболее точно "
    "соответствующий запросу пользователя, и вызываешь его. Не пиши код и не "
    "отвечай текстом — выбери подходящий инструмент. Если есть похожие "
    "инструменты, выбери самый точный по смыслу."
)

async def _route(client, case: dict, toolset: list[dict]) -> str | None:
    """One tool choice via generate_structured(tools=...).

    llm-mesh handles the function calling dialect.
    """
    req = LLMRequest(
        system=SYSTEM, user=case["user"], tools=toolset,
        function_name=_UNROUTED,  # sentinel of the forced fallback (see _NO_SELECTION)
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.function_name

async def probe_model(make_client, label: str, points: list[int], n: int,
                      density_n: int | None) -> dict:
    """Run over the points of the X axis. density_n=None → X = catalogue size N (SCALING);
    density_n=int → X = number of competitors k at a fixed N (DENSITY).
    """
    print_model_banner(label, "DENSITY" if density_n else "SCALING")
    xlab = "k" if density_n else "N"
    by_x: dict[int, list[str]] = defaultdict(list)
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            for x in points:
                toolset = (build_toolset(case, density_n, x) if density_n
                           else build_toolset(case, x))
                names = {t["name"] for t in toolset}
                cats = []
                for _ in range(n):
                    try:
                        cat = classify(await _route(client, case, toolset), case, names)
                    except Exception:
                        cat = "no_selection"
                    cats.append(cat)
                    by_x[x].append(cat)
                acc = sum(1 for c in cats if c == "correct") / len(cats)
                print(f"  {case_name:22s} {xlab}={x:<4d} acc={acc:.2f}  "
                      f"{dict((c, cats.count(c)) for c in set(cats))}")
    return by_x

def _summarize(label: str, by_x: dict[int, list[str]], density_n: int | None) -> None:
    print(f"\n--- Сводка {label} ({'DENSITY N='+str(density_n) if density_n else 'SCALING'}) ---")
    acc_by_x = curve(by_x)
    total = sum(len(v) for v in by_x.values())
    corr = sum(1 for v in by_x.values() for c in v if c == "correct")
    xlab = "k" if density_n else "N"
    for x in sorted(acc_by_x):
        cats = by_x[x]
        dist = {c: cats.count(c) for c in ("correct", "semantic_overlap", "wrong_route", "no_selection") if cats.count(c)}
        print(f"  acc[{xlab}={x:<4d}] = {acc_by_x[x]:.2f}   {dist}")
    axis = round(corr / total, 3) if total else 0.0
    if density_n:
        # Degradation grows with the number of competitors: a negative slope of acc(k) confirms it.
        xs = sorted(acc_by_x)
        drop = (acc_by_x[xs[0]] - acc_by_x[xs[-1]]) if len(xs) > 1 else 0.0
        print(f"  Δacc(k={xs[0]}→{xs[-1]}) = -{drop:.2f}   "
              f"tool_routing_confusability axis = {axis:.3f}")
    else:
        print(f"  scaling_ceiling(acc≥0.8) = {scaling_ceiling(acc_by_x)}   "
              f"tools_routing_scalability axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=2)
    ap.add_argument("--levels", default=",".join(map(str, LEVELS_DEFAULT)),
                    help="SCALING: размеры каталога через запятую (5,15,30,50,100,200).")
    ap.add_argument("--density", type=int, default=None, metavar="N",
                    help="DENSITY (A2): фикс. размер каталога N; свип по числу конкурентов "
                         "k (--klevels). Тест H1: деградация ∝ k, а не сырому N.")
    ap.add_argument("--klevels", default="0,3,10,20,30",
                    help="DENSITY: число конкурентов k через запятую.")
    args = ap.parse_args()

    if args.density:
        points = [int(x) for x in args.klevels.split(",") if x.strip()]
        head = f"DENSITY N={args.density}, k={points}"
    else:
        points = [int(x) for x in args.levels.split(",") if x.strip()]
        head = f"SCALING levels={points}"

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], points, args.n, args.density)
    all_results: dict[str, dict] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"tools_routing_scalability — {head} (N={args.n})")
    for label, by_x in all_results.items():
        _summarize(label, by_x, args.density)

    write_by_level_artifact(
        probe_name="tools_routing_scalability",
        n=args.n,
        models=all_results,
        level_names=list(points),
        get_level_score=lambda by_x, x: (
            sum(c == "correct" for c in by_x.get(x, [])), len(by_x.get(x, []))
        ),
        variant=f"density{args.density}" if args.density is not None else "",  # levels are competitors, not sizes
    )

if __name__ == "__main__":
    asyncio.run(main())
