#!/usr/bin/env python3
"""Store the result of one probe run as JSON in the repository.

    runs/store/<model id>/<probe>/<YYYY-MM-DDTHH-MM-SS>.json

One file is one measurement of ONE model on ONE probe; a run over several models is split into their
directories. Runs never overwrite each other. The directory `_unresolved` holds records whose model
could not be identified.

Format (schema v2):

    {"schema": 2,
     "probe": "semantics_false_merge",        # probe key, without probe_/.py
     "recorded_at": "2026-07-30T11-22-33",
     "argv": ["--n", "3", "--models", "…"],   # what it was launched with
     "routes": [{
       "id": "gemini-25-flash-roff",          # STABLE model key from the catalogue
       "provider": "openrouter",              # the route, needed for exclude_axes
       "label": "…",                          # what the probe printed
       "cases": [{case, metric, ok, total, detail}, …],
       "summary_lines": ["…", …]              # RAW summary lines, verbatim
     }, …]}

The link to the catalogue is `id`, which does not change; the label is kept as provenance. `id:
null` means the label could not be matched; the record is still stored in full. `summary_lines` are
verbatim on purpose: core/axes.py applies its patterns to them, so if a pattern changes,
 scores are recomputed without a new run. Nothing is scored here.

    python3 core/record_run.py --probe <key> --log <file> -- <arguments>    # usually called by run.sh
"""
from __future__ import annotations

import argparse
import ast
import datetime as _dt
import functools
import glob
import json
import os
import re
from collections.abc import Callable

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# Store directory. RR_STORE moves records elsewhere.
STORE = os.environ.get("RR_STORE") or os.path.join(os.path.dirname(_HERE), "runs", "store")
SCHEMA = 2


def _lang():
    """core/lang.py: the shared definition of the run language."""
    import importlib.util
    s = importlib.util.spec_from_file_location("lang", os.path.join(_HERE, "lang.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_LANG = _lang()


def _catalog():
    import importlib.util
    s = importlib.util.spec_from_file_location(
        "models_catalog", os.path.join(_HERE, "models_catalog.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


@functools.lru_cache(maxsize=1)
def _catalog_at(mtime: int):
    """(module, routes) of the catalogue. A pair of labels is compared hundreds of times per run, so
    models.json is cached by its modification time.
    """
    mc = _catalog()
    return mc, mc.load()


def _validity():
    import importlib.util
    s = importlib.util.spec_from_file_location("validity", os.path.join(_HERE, "validity.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


_VALID = _validity()


def to_routes(models: dict[str, dict]) -> list[dict]:
    """{label: result} → list of routes with a stable id (schema v2)."""
    mc = _catalog()
    ents = mc.load()
    out = []
    for label, md in models.items():
        md = dict(md)
        mid, prov = mc.resolve_label(md.pop("model_label", label), ents)
        out.append({"id": mid, "provider": prov, "label": label, **md})
    return out

_RE_SUMMARY = re.compile(r"^---\s*Сводка\s+(.+?)\s*---\s*$")
_RE_MODEL = re.compile(r"^МОДЕЛЬ:\s*(.+?)\s*$")
_RE_CONDITIONS = re.compile(r"^\s*conditions=(\{.*\})\s*$")
_RE_LABEL = re.compile(r'^\s*model_label=(".*")\s*$')
_RE_CASE_METRIC = re.compile(
    r"^\s{2,}(?P<case>[A-Za-zА-Яа-я0-9_.\-]+)\s+"
    r"(?P<metric>[a-z_]+)=(?P<ok>\d+)/(?P<total>\d+)")
_RE_CASE_BARE = re.compile(
    r"^\s{2,}(?P<case>[A-Za-zА-Яа-я0-9_.\-]+)\s+"
    r"(?P<ok>\d+)/(?P<total>\d+)\s*=\s*[0-9.]+")
_RE_DETAIL = re.compile(r"detail=(\{.*\})\s*$")
# "[scenario=branch]" in the model banner or "scenario=branch)" in the header of the totals.
_RE_SCENARIO = re.compile(r"scenario=([A-Za-z0-9_]+)")
_SKIP_CASES = {"OVERALL", "AXIS", "ИТОГО", "TOTAL", "cases"}

# Probes renamed IN SUBSTANCE (merged or given a new name, not just a new group): old records go into
# the directory of the current probe.
_HISTORICAL = {
    "context_semantic_needle_retrieval": "retrieval_needle",
    "semantic_needle_retrieval": "retrieval_needle",
    "long_context_retrieval": "retrieval_needle",
    "lang_long_context_retrieval": "retrieval_needle",
    "retrieval_generation_retention": "halluc_retention_cascade",
    "halluc_retrieval_generation_retention": "halluc_retention_cascade",
    "input_noise_robustness": "retrieval_input_noise",
    "robust_input_noise_robustness": "retrieval_input_noise",
    "document_version_temporal": "semantics_document_version",
    "req_document_version_temporal": "semantics_document_version",
    "numeric_temporal_consistency": "semantics_numeric_consistency",
    "req_numeric_temporal_consistency": "semantics_numeric_consistency",
}


def exact_label(line: str) -> str | None:
    """Model label from the model_label line (probe_runner.print_model_banner)."""
    m = _RE_LABEL.match(line)
    try:
        return json.loads(m[1]) if m else None
    except ValueError:
        return None


def route_of(routes: dict[str, dict], label: str) -> dict | None:
    """Measurement of the model label in a parsed run. Similar labels are matched only in old logs
    without model_label.
    """
    known = [r for r in routes.values() if "model_label" in r]
    if known:
        return next((r for r in known if r["model_label"] == label), None)
    return next((r for k, r in routes.items() if k == label or _same_model(k, label)), None)


def parse_run(text: str) -> dict[str, dict]:
    """Text of a run → {model: {cases:[…], summary_lines:[…]}}.

    A summary block opens with "--- Сводка <model> ---" and lasts until the next such line. The
    lines of the run itself (rep0 …) come BEFORE the summary and are left out.
    """
    models: dict[str, dict] = {}
    cur: str | None = None
    seen_model: str | None = None
    # Failure counters of the run BODY (before the summary), so that a consumer can tell a failed
    # run from an honest low score.
    errors: dict[str, int] = {}
    # Errors printed inside a summary block are keyed by the label of the SUMMARY, not of the
    # banner.
    summary_errors: dict[str, int] = {}
    # Exception classes from the same error lines: a refused key (LLMAuthError) must be told apart
    # from a malformed answer (LLMValidationError).
    err_classes: dict[str, dict[str, int]] = {}
    collapsed: dict[str, dict[tuple[int, str], int]] = {}
    banners: list[tuple[str, int | None]] = []  # label, --batch-size from the cardinality banner
    exact: set[str] = set()  # labels printed by the probe verbatim (model_label)
    body_levels: dict[str, dict[int, int]] = {}  # levels N measured in the body
    delivery: dict[str, dict[str, int]] = {}
    timeouts: set[str] = set()
    versions: dict[str, dict[str, int]] = {}
    conditions: dict[str, dict[str, str]] = {}  # non-default probe parameters
    # Scenario of the run (react: base/branch), one per launch (--scenario). base and branch give
    # DIFFERENT axes: base native → react_structured, branch native → react_backtracking.
    scenario: str | None = None
    for ln in text.splitlines():
        if scenario is None:
            ms = _RE_SCENARIO.search(ln)
            if ms:
                scenario = ms.group(1)
        if seen_model and not _RE_LABEL.match(ln) and not _RE_CONDITIONS.match(ln):
            for name, v in _VALID.AXES._RE_VERSION.findall(ln):
                versions.setdefault(seen_model, {})[name] = int(v)
        m = _RE_SUMMARY.match(ln.strip())
        if m:
            cur = m.group(1)
            models.setdefault(cur, {"cases": [], "summary_lines": []})
            continue
        # A new "МОДЕЛЬ:" banner CLOSES the open summary block. Otherwise the output and errors of
        # the next run would be added to the previous model's summary.
        mb = _RE_MODEL.match(ln.strip())
        if mb:
            cur = None
            # "label  mode" (probe_runner.print_model_banner): the mode is separated by two spaces.
            # This is a guess for old logs; the next line, model_label, gives the exact label.
            seen_model = mb.group(1).split("  ")[0]
            b = _VALID._RE_BATCH.search(ln)
            banners.append((seen_model, int(b.group(1)) if b else None))
            continue
        if banners and (label := exact_label(ln)) is not None:
            seen_model = label
            banners[-1] = (label, banners[-1][1])
            exact.add(label)
            continue
        if seen_model and (mc := _RE_CONDITIONS.match(ln)):
            conditions[seen_model] = json.loads(mc[1])
            continue
        if cur is None:
            if seen_model:
                if (bl := _RE_BODY_LEVEL.match(ln)):
                    body_levels.setdefault(seen_model, {})[int(bl.group(1))] = 1
                # before the general search for "HTTP 5xx": the code is in this line too
                if (md_ := _RE_DELIVERY.search(ln)):
                    d = delivery.setdefault(seen_model, {})
                    for c, k in ast.literal_eval(md_.group(1)).items():
                        d[c] = d.get(c, 0) + int(k)
                elif "COLLAPSE" in ln:
                    # output_cardinality: a call failed at this N. Whose failure it is gets decided
                    # after the summary, see _collapse_infra. The class is stored with the N of the
                    # level.
                    mn = _RE_LEVEL_N.search(ln)
                    _count_classes(collapsed, seen_model, ln, int(mn.group(1)) if mn else 0)
                elif re.search(r"timed out|\[exit 124\]", ln):
                    timeouts.add(seen_model)
                # 5xx too: a dead endpoint returning 500/502/503 is a failed run, not an honest low
                # score.
                elif re.search(r"ERROR|HTTP [45][0-9]{2}|Too Many", ln):
                    errors[seen_model] = errors.get(seen_model, 0) + 1
                    _count_classes(err_classes, seen_model, ln)
                elif _RE_EXC_LINE.search(ln):
                    # "!!! OpenAIError: …" without the word ERROR: the class is needed, the errors
                    # counter is left alone.
                    _count_classes(err_classes, seen_model, ln)
            continue
        models[cur]["summary_lines"].append(ln.rstrip())
        # Failures printed INSIDE the summary. Some probes put repeats into detail={...} and show
        # the provider's refusal in the case line ("D1 … 0/5 = 0.00
        # detail={'ERROR:OpenAIError:openai HTTP 400: …': 5}"). They count as errors of that model,
        # or a refused run would look like an honest zero.
        if re.search(r"ERROR|HTTP [45][0-9]{2}|Too Many", ln):
            summary_errors[cur] = summary_errors.get(cur, 0) + 1
            _count_classes(err_classes, cur, ln)
        mc = _RE_CASE_METRIC.match(ln) or _RE_CASE_BARE.match(ln)
        if not mc:
            continue
        case = mc.group("case")
        if case in _SKIP_CASES or case.isupper():
            continue
        d = _RE_DETAIL.search(ln)
        models[cur]["cases"].append({
            "case": case,
            "metric": mc.groupdict().get("metric"),
            "ok": int(mc.group("ok")),
            "total": int(mc.group("total")),
            "detail": d.group(1) if d else None,
        })
    # A probe may print "МОДЕЛЬ:" and fail before its summary: record the run with an empty result
    # so that the interruption is VISIBLE. In a group run, for each started model without a summary.
    def owner(label: str) -> str | None:
        """The model a banner or summary label belongs to: the summary adds its own suffix to the exact
        label, "X (SCALING)".
        """
        if label in exact:
            return label
        return max((x for x in exact if label == x.strip() or label.startswith(x.strip() + " (")),
                   key=len, default=None)

    def same(a: str, b: str) -> bool:
        x, y = owner(a), owner(b)
        return x == y if x is not None and y is not None else _same_model(a, b)

    for b, _ in banners:
        if not any(same(b, k) for k in models):
            models[b] = {"cases": [], "summary_lines": [], "incomplete": True}
    for label, md in models.items():
        if (name := owner(label)) is not None:
            md["model_label"] = name
        # Failure counters are keyed by the banner label and the record by the summary label. In
        # probes with extra text these DIFFER ("X (max_tokens≥4096, auto-N, single-call)" against "X
        # (N_output@R95)"), and an exact comparison would lose errors and timed_out. They are joined
        # by their common head.
        n_err = max(errors.get(label, 0), summary_errors.get(label, 0))
        timed = label in timeouts
        if not n_err:
            n_err = max((v for k, v in errors.items() if same(k, label)),
                        default=0)
        if not timed:
            timed = any(same(k, label) for k in timeouts)
        if n_err:
            md["errors"] = n_err
        cls = _of_model(err_classes, label, same)
        coll = _of_model(collapsed, label, same)
        for c, n in _collapse_infra(coll, md["summary_lines"]).items():
            cls[c] = cls.get(c, 0) + n
        if cls:
            md["error_classes"] = cls
        if coll:
            flat: dict[str, int] = {}
            for (_, c), n in coll.items():
                flat[c] = flat.get(c, 0) + n
            md["collapse_classes"] = flat
        if refused := _refused_levels(coll, md["summary_lines"]):
            md["refused_levels"] = refused
        dlv = _of_model(delivery, label, same)
        if dlv:
            md["delivery_errors"] = dlv
        if (b := next((v for k, v in reversed(banners) if v and same(k, label)), None)):
            md["batch_size"] = b
        # The cardinality summary is printed in one piece at the end: a level measured in the body
        # and missing from it means the output was cut off.
        rows = {int(m.group(1)) for ln in md["summary_lines"]
                if (m := _VALID._RE_CARD_ROW.search(ln))}
        if rows and set(_of_model(body_levels, label, same)) - rows:
            md["incomplete"] = True
        if timed:
            md["timed_out"] = True
        if scenario:
            md["scenario"] = scenario
        if found := next((v for k, v in conditions.items() if same(k, label)), None):
            md["conditions"] = found
        md.update(next((v for k, v in versions.items() if same(k, label)), {}))
    return models


_RE_EXC_CLASS = re.compile(r"\b(LLM[A-Z][A-Za-z]*|[A-Z][A-Za-z]*(?:Error|Exception|Exceeded|Blocked))\b")
_RE_EXC_LINE = re.compile(
    r"\b[A-Z]\w*(?:Error|Exception|Exceeded|Blocked):|\bnetwork error\b"
    r"|All connection attempts failed")
_RE_NETWORK = re.compile(r"\bnetwork error\b|All connection attempts failed")
_RE_DELIVERY = re.compile(r"^\s*delivery_errors=\d+/\d+\s+classes=(\{.*\})\s*$")
_RE_BODY_LEVEL = re.compile(r"\s*N=\s*(\d+)\s+rep\d+\s+→")
_RE_LEVEL_N = re.compile(r"\bN=\s*(\d+)")
_RE_ANSWERED = re.compile(r"\b(?:recall|avg_returned)=(?=[0-9.]*[1-9])")
_RE_HTTP = re.compile(r"\bHTTP ([45][0-9]{2})\b")


def _count_classes(acc: dict[str, dict], label: str, line: str, level: int | None = None) -> None:
    """Exception classes and HTTP codes of an error line → the model's counter. With level the counter
    key is the pair (level N, class).
    """
    found = set(_RE_EXC_CLASS.findall(line)) | {f"HTTP {c}" for c in _RE_HTTP.findall(line)}
    if _RE_NETWORK.search(line):
        found.add("network")
    d = acc.setdefault(label, {})
    for c in found:
        k = c if level is None else (level, c)
        d[k] = d.get(k, 0) + 1


def _of_model(acc: dict[str, dict], label: str, same: Callable[[str, str], bool]) -> dict:
    """The model's counters, given that banner and summary are labelled differently."""
    out = dict(acc.get(label, {}))
    for k, v in acc.items():
        if k != label and same(k, label):
            for c, n in v.items():
                out[c] = out.get(c, 0) + n
    return out


# A refused key or budget does not depend on the size of the request: at any N it is not an answer.
_KEY_CLASSES = frozenset({"LLMAuthError", "LLMBudgetExceeded",
                          "HTTP 401", "HTTP 402", "HTTP 403"})


# A rate limit, a wrong route or a content filter are not explained by the size of the answer
# either. A timeout, the network and 5xx (overload) are.
_NOT_SIZE_CLASSES = _VALID.INFRA_ERROR_CLASSES - _KEY_CLASSES - {"LLMTimeoutError", "network"}


def _collapse_infra(classes: dict[tuple[int, str], int], summary: list[str]) -> dict[str, int]:
    """Which output_cardinality failures count as delivery failures.

    A timeout, 5xx or dropped connection at a large N, with answers at smaller ones, is a result
    ("the system cannot handle a large call") and stays a zero of that N. A refused key never is;
    nor are 429, 404 and a content filter unless a higher level passed. A failure at a grid level
    below which no level was answered is not explained by the size of the request: it is a delivery
    failure, unless a pass at a larger N of the grid already defines the score.
    """
    levels = {int(m.group(1)): bool(_RE_ANSWERED.search(ln))
              for ln in summary if (m := _RE_LEVEL_N.search(ln))}
    grid = [n for n, ok in levels.items() if ok and n in _VALID.CARD_GRID]
    lowest = min(grid, default=None)
    passed = _VALID.card_max_pass(summary) or 0

    def infra(n: int, c: str) -> bool:
        if c in _KEY_CLASSES or lowest is None:
            return True
        if c in _NOT_SIZE_CLASSES and n in _VALID.CARD_GRID:
            return n > passed  # the score is already defined by the pass above, so the failure does not change it
        return passed < n <= lowest

    out: dict[str, int] = {}
    for (n, c), k in classes.items():
        if infra(n, c):
            out[c] = out.get(c, 0) + k
    return out


def _refused_levels(classes: dict[tuple[int, str], int], summary: list[str]) -> list[int]:
    """Levels N at which at least one call got no answer from the model.

    The rule is the same as in _collapse_infra but applied to each level: the axis needs only the
    largest N passed, while the ladder needs the outcome of every step, and a 429
    at N=150 is a step not measured, not a ceiling.
    """
    answered = [int(m.group(1)) for ln in summary
                if _RE_ANSWERED.search(ln) and (m := _RE_LEVEL_N.search(ln))]
    lowest = min(answered, default=None)
    return sorted({n for n, c in classes if _VALID.infra_classes([c])
                   and (c in _KEY_CLASSES or c in _NOT_SIZE_CLASSES or lowest is None or n <= lowest)})


# Label suffixes: "(…)", "[…]" (react prints "[scenario=base]") and "— …".
_RE_LABEL_TAIL = re.compile(r"(\s*\([^()]*\)|\s*\[[^\[\]]*\]|\s+[—–-]\s+.*)\s*$")


def _label_head(label: str) -> str:
    """Label without extra suffixes: "X (openrouter) (N_output@R95)" → "X"."""
    prev, cur = None, label.strip()
    while cur and cur != prev:
        prev, cur = cur, _RE_LABEL_TAIL.sub("", cur).strip()
    return cur


def _same_model(banner_label: str, summary_label: str) -> bool:
    """Whether the banner and the summary name the same model. The catalogue comes first: if BOTH
    labels resolve, (id, provider) are compared, so two routes of one model in a run are not
    confused. If either does not resolve, the heads of the labels are compared without suffixes.
    """
    try:
        mc, ents = _catalog_at(os.stat(os.path.join(_ROOT, "models.json")).st_mtime_ns)
        a = mc.resolve_label(banner_label.strip(), ents)
        b = mc.resolve_label(summary_label.strip(), ents)
        if a != (None, None) and b != (None, None):
            return a == b
    except Exception:
        pass
    ha, hb = _label_head(banner_label), _label_head(summary_label)
    return bool(ha) and ha == hb


def normalize_probe(probe: str) -> str:
    """Historical probe name → the current file stem.

    Probes were renamed when groups changed (`near_miss_hallucination` →
    `halluc_near_miss_hallucination`). The mapping is derived from the files in scripts/, not from a
    fixed table.
    """
    stems = known_probes()
    if probe in stems:
        return probe
    if probe in _HISTORICAL:
        return _HISTORICAL[probe]
    # a name without its group prefix: near_miss_hallucination → halluc_near_miss_…
    hits = [s for s in stems if s.endswith("_" + probe)]
    if len(hits) == 1:
        return hits[0]
    # a name with an OLD group prefix: req_ambiguity_clarify → halluc_ambiguity_…
    if "_" in probe:
        bare = probe.split("_", 1)[1]
        if bare in stems:
            return bare
        if bare in _HISTORICAL:
            return _HISTORICAL[bare]
        hits = [s for s in stems if s.endswith("_" + bare)]
        if len(hits) == 1:
            return hits[0]
    return probe  # ambiguous: leave as is


def known_probes() -> set[str]:
    return {os.path.basename(p)[len("probe_"):-3]
            for p in glob.glob(os.path.join(_ROOT, "scripts", "probe_*.py"))} - {"runner"}


UNRESOLVED = "_unresolved"


def _free_path(d: str, ts: str) -> str:
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{ts}.json")
    n = 1
    while os.path.exists(path):  # two runs in one second
        path = os.path.join(d, f"{ts}__{n}.json")
        n += 1
    return path


# Flags whose value is a secret. The name of an environment variable (--api-key-env etc.) is not one
# and is kept. --extra-body may carry gateway keys, so it is hidden too.
_SECRET_FLAGS = ("--api-key", "--token", "--password", "--secret", "--auth-token",
                 "--extra-body")
_REDACTED = "<redacted>"


def _is_secret_flag(name: str) -> bool:
    """A secret flag or its abbreviation. model_cli forbids abbreviations, but masking must not depend
    on the probe's parser: "--extra-b" is a secret too.
    """
    return len(name) > 2 and name.startswith("--") and any(
        f.startswith(name) for f in _SECRET_FLAGS)


def redact_argv(argv: list[str] | None) -> list[str]:
    """Run argv without the values of secret flags (--api-key VALUE and --api-key=VALUE → <redacted>).
    Stored records are under git.
    """
    out: list[str] = []
    hide_next = False
    for a in [str(x) for x in (argv or [])]:
        if hide_next:
            out.append(_REDACTED)
            hide_next = False
            continue
        name, eq, _ = a.partition("=")
        if _is_secret_flag(name):
            if eq:
                out.append(f"{name}={_REDACTED}")
            else:
                out.append(a)
                hide_next = True
            continue
        out.append(a)
    return out


def write_routes(probe: str, routes: list[dict], argv: list[str] | None = None,
                 ts: str | None = None, store: str = STORE,
                 lang: str | None = None) -> list[str]:
    """Split routes into their models' directories. → paths of the created files.

    A model measured on two gateways in one run stays in ONE file: it is the same `id`. lang is the
    case language; if not given, it comes from argv, otherwise ru.
    """
    ts = ts or _dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    lang = lang or _LANG.from_argv(argv) or _LANG.DEFAULT
    by_model: dict[str, list[dict]] = {}
    for r in routes:
        by_model.setdefault(r.get("id") or UNRESOLVED, []).append(r)
    out = []
    for mid, rs in by_model.items():
        path = _free_path(os.path.join(store, mid, probe), ts)
        with open(path, "w", encoding="utf-8") as f:
            rec = {"schema": SCHEMA, "probe": probe, "model": mid,
                   "recorded_at": ts, "argv": redact_argv(argv), "routes": rs}
            if lang != _LANG.DEFAULT:
                rec["lang"] = lang  # no field means Russian (all earlier records)
            json.dump(rec,
                      f, ensure_ascii=False, indent=1)
        out.append(path)
    return out


def record(probe: str, text: str, argv: list[str] | None = None,
           ts: str | None = None, store: str = STORE) -> list[str]:
    """Store a run. → paths of the created files (one per model)."""
    probe = normalize_probe(probe)
    # The log header "lang=xx" overrides argv.
    return write_routes(probe, to_routes(parse_run(text)), argv=argv, ts=ts, store=store,
                        lang=_LANG.from_log(text))


# -- backfill of old logs --


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe")
    ap.add_argument("--log", help="Файл с выводом прогона (или '-' для stdin).")
    ap.add_argument("argv_rest", nargs=argparse.REMAINDER,
                    help="После «--» — аргументы прогона как есть, по элементам.")
    a = ap.parse_args()

    if not a.probe or not a.log:
        ap.error("нужны --probe и --log")
    import sys
    text = sys.stdin.read() if a.log == "-" else open(a.log, encoding="utf-8", errors="ignore").read()
    rest = a.argv_rest[1:] if a.argv_rest[:1] == ["--"] else a.argv_rest
    for p in record(a.probe, text, argv=rest):
        print(f"record_run: {p}")


if __name__ == "__main__":
    main()
