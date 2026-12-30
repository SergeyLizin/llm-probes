#!/usr/bin/env python3
"""Per-repeat journal: one repeat of one case is one JSONL line.

runs/store/ keeps aggregates: shares by case and the summary lines. That is not
enough for a bootstrap over individual outcomes, a model × case matrix, a human audit of
particular answers or the cost of a run.

The journal lies next to the run record, runs/store/<model
id>/<probe>/reps-<YYYY-MM-DDTHH-MM-SS>.jsonl:

    {"probe": "...", "probe_version": "...", "model": "...", "provider": "...",
     "case_id": "...", "rep": 0, "score": 1.0, "tag": "correct", "failure_class": null,
     "finish_reason": "stop", "prompt_tokens": 812, "completion_tokens": 64, "reasoning_tokens": 0,
     "cache_hit_tokens": 768, "cache_miss_tokens": 44, "cost_rub": 0.00129404, "cost_usd": null,
     "latency_ms": 1840, "recorded_at": "..."}

`probe_version` is a hash of the probe: repeats made before and after a change of the cases are
different measurements. `failure_class` separates "the model could not" from "the run failed":
`error` (exception), `truncated` (max_tokens reached), `empty` (no content). These must not be
averaged with real scores.

The journal adds to the run record and does not replace it: scores still come from summary_lines.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
STORE = os.path.join(os.path.dirname(_HERE), "runs", "store")

SCHEMA_VERSION = 1
UNRESOLVED = "_unresolved"


def _resolve(label: str):
    """Route label → (id, provider) via the catalogue; ('', None) if there is none."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "models_catalog", os.path.join(_HERE, "models_catalog.py"))
        mc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mc)
        mid, prov = mc.resolve_label(label)
        return (mid or ""), prov
    except Exception:
        return "", None
FAILURE_CLASSES = ("error", "truncated", "empty", "invalid_output")


def probe_version(probe: str) -> str:
    """Short hash of the probe: tells apart data made with different versions of the cases."""
    path = os.path.join(_ROOT, "scripts", f"probe_{probe}.py")
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except OSError:
        return ""


class RepLog:
    """Collects the per-repeat rows of one probe run.

    Everything is written at the end (`flush`), not row by row: the run record is also written in
    one piece, and the two would go out of step if the run were cut off.
    """

    def __init__(self, probe: str, n: int, store: str | None = None) -> None:
        self.probe = probe
        self.n = n
        self.version = probe_version(probe)
        self.store = store or STORE
        self.rows: list[dict[str, Any]] = []

    def add(self, *, model: str, case_id: str, rep: int,
            score: float | None = None, tag: str | None = None,
            failure_class: str | None = None, provider: str | None = None,
            finish_reason: str | None = None, latency_ms: int | None = None,
            usage: Any = None, **extra: Any) -> None:
        """Record one repeat. `usage` is an LLMUsage, a dict or None."""
        row: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "probe": self.probe,
            "probe_version": self.version,
            "model": model,
            "provider": provider,
            "case_id": case_id,
            "rep": rep,
            "n": self.n,
            "score": score,
            "tag": tag,
            "failure_class": failure_class,
            "finish_reason": finish_reason,
            "latency_ms": latency_ms,
        }
        row.update(_usage_fields(usage))
        row.update(extra)
        self.rows.append(row)

    def flush(self, ts: str | None = None) -> list[str]:
        """Write the collected rows to the model directories. → file paths.

        The directory key is the stable model `id`, as for run records
        (`runs/store/<id>/<probe>/`). Probes know only the route label, so it is resolved through
        the catalogue.
        """
        if not self.rows:
            return []
        ts = ts or _dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        by_model: dict[str, list[dict]] = {}
        for r in self.rows:
            # `label` is already set if flush is called again: `model` then holds the RESOLVED id.
            # Always resolve from the original route label.
            label = str(r.get("label") or r.get("model") or "")
            mid, provider = _resolve(label)
            r["label"] = label
            r["model"] = mid or label
            if provider and not r.get("provider"):
                r["provider"] = provider
            by_model.setdefault(mid or UNRESOLVED, []).append(r)
        out = []
        for model, rows in by_model.items():
            d = os.path.join(self.store, model, self.probe)
            os.makedirs(d, exist_ok=True)
            # The suffix is a short hash of the content: a repeated flush of the same rows creates
            # no new file, and parallel runs finishing in the same second do not overwrite each
            # other. Mode "x": if a file with DIFFERENT content exists, failing is better than
            # losing data. The hash covers only content fields, because label and provider are added
            # by flush itself.
            _KEYS = ("model", "probe", "case_id", "rep", "score", "tag",
                     "failure_class", "probe_version")
            digest = hashlib.sha256(
                "".join(sorted(
                    json.dumps({k: r.get(k) for k in (*_KEYS, *(x for x in ("lang", "protocol") if r.get(x)))},
                               sort_keys=True, ensure_ascii=False)
                    for r in rows)).encode("utf-8")
            ).hexdigest()[:8]
            path = os.path.join(d, f"reps-{ts}-{digest}.jsonl")
            if os.path.exists(path):
                out.append(path)  # the same flush again: do not duplicate
                continue
            try:
                with open(path, "x", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps({**r, "recorded_at": ts}, ensure_ascii=False) + "\n")
            except FileExistsError:
                # Another process created THE SAME file between exists() and open("x"). The name is
                # a hash of the content, so nothing is lost.
                pass
            out.append(path)
        return out


def _usage_fields(usage: Any) -> dict[str, Any]:
    """LLMUsage / dict / None → flat token fields.

    Cache tokens (`cache_hit_tokens`/`cache_miss_tokens`) are normalized in `LLMUsage.from_raw`. The
    sentinel -1 ("the provider did not report it") becomes None: missing data must not look like
    zero hits.
    """
    empty = {"prompt_tokens": None, "completion_tokens": None,
             "reasoning_tokens": None, "cache_hit_tokens": None,
             "cache_miss_tokens": None, "cost_rub": None, "cost_usd": None}
    if usage is None:
        return empty
    get = (usage.get if isinstance(usage, dict) else lambda k, d=None: getattr(usage, k, d))

    def _cache(name: str) -> int | None:
        v = get(name, None)
        return None if v is None or v < 0 else v

    return {
        "prompt_tokens": get("prompt_tokens", None),
        "completion_tokens": get("completion_tokens", None),
        "reasoning_tokens": get("reasoning_tokens", None),
        "cache_hit_tokens": _cache("cache_hit_tokens"),
        "cache_miss_tokens": _cache("cache_miss_tokens"),
        # Cost is stored AS IS, without currency conversion: the exchange rate at the time of the
        # run is unknown. A column is filled only for gateways that really return a price.
        "cost_rub": get("cost_rub", None),
        "cost_usd": get("cost_usd", None),
    }


def classify_failure(tag: str | None, finish_reason: str | None = None) -> str | None:
    """Outcome tag → failure class, or None if it is a real score. Order matters: truncation by length
    is `truncated` even if the probe recorded it as ERROR, so that a harness failure is not mixed
    with a failure of the model.
    """
    if finish_reason == "length":
        return "truncated"
    t = str(tag or "")
    if t.startswith("ERROR"):
        return "error"
    if "empty" in t.lower():
        return "empty"
    return None


def load_reps(store: str | None = None, probe: str | None = None) -> list[dict]:
    """Read all per-repeat rows (for bootstrap, IRT, audit)."""
    import glob
    store = store or STORE
    pat = os.path.join(store, "*", probe or "*", "reps-*.jsonl")
    out: list[dict] = []
    for f in sorted(glob.glob(pat)):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out
