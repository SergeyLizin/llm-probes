"""Validity of a measurement: one definition for the comparison and the record.

A route of a stored record (an element of rec["routes"]) gets exactly one status:

    ok          the model answered; its score is taken, whatever it is. An honest zero, including
one from malformed answers (LLMValidationError), is ok;
    infra       the model's answer cannot be told apart from no answer: key refused, network,
timeout, provider HTTP error;
    unfinished  the run stopped before its summary;
    noscore     there is a summary but no axis score in it: it is cut off, has another grid of levels, or an older format.
"""
from __future__ import annotations

import importlib.util
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("axes", os.path.join(_HERE, "axes.py"))
AXES = importlib.util.module_from_spec(_s)
_s.loader.exec_module(AXES)

_s = importlib.util.spec_from_file_location("ui", os.path.join(_HERE, "ui.py"))
_UI = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_UI)
t = _UI.t

OK, INFRA, UNFINISHED, NOSCORE = "ok", "infra", "unfinished", "noscore"

# The provider refused the request before the model could answer: paused endpoint, no money (402),
# no route (404), rate limit (429), server error (5xx), a request field the gateway does not accept.
# NOT here: "Function tools with reasoning_effort" and other 400s about an unsupported feature;
# those are an honest zero of the route.
_RE_REFUSAL = re.compile(
    r"endpoint is paused|HTTP (?:402|404|429|5\d\d)\b|Invalid JSON payload")
# Transport failure or timeout of a single call: the client ran out of retries.
_RE_NETWORK = re.compile(
    r"\bnetwork error\b|All connection attempts failed|LLMTimeoutError")
# Classes of delivery failure: record_run puts them into error_classes (from the lines of the run)
# and delivery_errors (from the call site, probe_runner.open_client). "network" is a connection
# error: the client raises it as a general OpenAIError / AnthropicError / GeminiError, so the whole
# exception class cannot be listed here.
INFRA_ERROR_CLASSES = frozenset({
    "LLMAuthError", "LLMTimeoutError", "LLMBudgetExceeded", "LLMRequestBlocked",
    "network", "HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404", "HTTP 429"})
_RE_HTTP_5XX = re.compile(r"HTTP 5\d\d")


def infra_classes(classes) -> list[str]:
    """Delivery failure classes among classes. 5xx is the whole range: proxies return non-standard
    codes too (524 from Cloudflare).
    """
    return sorted(c for c in classes if c in INFRA_ERROR_CLASSES or _RE_HTTP_5XX.fullmatch(c))
# latency_wallclock: no call succeeded, there is no number in the summary.
_RE_ALL_FAILED = re.compile(r"ВСЕ \d+/\d+ вызовов упали")
# "infra_errors=K/N" (probe_runner.print_infra_errors): K calls got no answer from the model. K=0
# means every call was answered.
_RE_INFRA_LINE = re.compile(r"\s*infra_errors=(\d+)/\d+")


# -- output_cardinality: levels N --
CARD_MAX_N, CARD_GRID = AXES.CARD_MAX_N, AXES.CARD_GRID
_CARD_PROBES = ("output_cardinality", "structured_output_cardinality")
_RE_CARD_ROW = re.compile(r"N=\s*(\d+)\s+recall=([0-9.]+)\b(.*)")
# Explicit level status. Every version of the probe prints it, so a line without it is cut off:
# "recall=0.95" alone could be 105/110 or 104/110.
_RE_CARD_TAG = re.compile(r"\b(PASS\(>=0\.95\)|BELOW-0\.95|COLLAPSE\(0\))")
_RE_BATCH = re.compile(r"\bbatch_size=(\d+)")


def card_rows(lines: list[str]) -> list[tuple[int, bool]]:
    """[(N, passed)] of the CARD_GRID levels in ascending N; the order of the lines does not matter. A
    level outside the grid (109, 150) is diagnostic. The probe's mark (from the exact mean) decides,
    not the rounded recall.
    """
    rows = []
    for ln in lines:
        m = _RE_CARD_ROW.search(ln)
        if m and int(m.group(1)) in CARD_GRID and (t := _RE_CARD_TAG.search(m.group(3))):
            rows.append((int(m.group(1)), t.group(1).startswith("PASS")))
    return sorted(rows)


def card_cut(lines: list[str]) -> bool:
    """There is a level line without a status: the summary is cut off."""
    return any((m := _RE_CARD_ROW.search(ln)) and not _RE_CARD_TAG.search(m.group(3))
               for ln in lines)


def batched(route: dict, argv=()) -> bool:
    """Measured with a split input (--batch-size): N is assembled from several calls and says nothing
    about the limit of ONE call. Such a run does not count for the canonical score, coverage or
    completeness. The mode comes from the record and its summary, for old records from the
    arguments.
    """
    if route.get("batch_size"):
        return True
    if any(_RE_BATCH.search(ln) for ln in route.get("summary_lines") or []):
        return True
    # argparse accepts abbreviations too: --batch 15, --ba=15
    return any(len(f := str(a).split("=", 1)[0]) > 3 and "--batch-size".startswith(f)
               for a in argv or ())


def card_max_pass(lines: list[str]) -> int | None:
    """The largest N of the grid that passed; 0 if it was measured and nothing passed; None if nothing
    on the grid was measured.
    """
    rows = card_rows(lines)
    return max((n for n, ok in rows if ok), default=0) if rows else None


def card_partial(route: dict) -> bool:
    """The run skips levels of CARD_GRID and did not pass CARD_MAX_N, so it did not find the limit: a
    failure at 110 says nothing about 75. A passed CARD_MAX_N is the axis maximum and needs no other
    levels. An interrupted run is not covered here: it is unfinished.
    """
    lines = route.get("summary_lines") or []
    levels = dict(card_rows(lines))
    return (bool(levels) and not levels.get(CARD_MAX_N) and not set(CARD_GRID) <= set(levels)
            and not route.get("incomplete") and not card_cut(lines))


def card_out_of_scope(route: dict, argv=()) -> bool:
    """A cardinality measurement that does not determine the limit of one call. It does not count for
    the score, coverage or completeness and does not replace an earlier one.
    """
    return batched(route, argv) or card_partial(route)


def card_nonmonotone(lines: list[str]) -> tuple[int, int] | None:
    """(first failure, last pass) if there is a pass after a failure."""
    rows = card_rows(lines)
    fails = [n for n, ok in rows if not ok]
    later = [n for n, ok in rows if ok and fails and n > fails[0]]
    return (fails[0], later[-1]) if later else None


# Records made before the conditions line show their conditions only in the arguments. These are the
# probes with a ladder, where a parameter changes the difficulty or the set of steps. The token
# limit of cardinality is not listed: its default has grown, and an old record does not show whether
# it was the default then.
_SIZES = {"--sizes": "5,10,20,30,50", "--seeds": "1,2"}
_DEFAULTS = {
    "output_scalability": {"--skip-top": "False"},
    "graph_reconstruction": _SIZES, "reconstruction": _SIZES,
    "graph_dependency_planning": _SIZES, "dependency_planning": _SIZES,
    "position_robustness": {"--n-catalog": "50", "--k": "10", "--poslevels": "0,20,40,60,80,100"},
    "routing_scalability": {"--levels": "5,15,30,50,100,200", "--density": "None"},
    "representation_fidelity": {"--targets": "json_ir,dsl_python,dsl_bash,xml,tool_call"},
}
# Choice of steps: it does not change the cases themselves.
GRID_FLAGS = frozenset({"sizes", "levels", "poslevels", "klevels", "targets", "skip_top", "overlap", "drivers"})


def conditions(probe: str, route: dict, argv=()) -> dict[str, str]:
    """Non-default parameters of the measurement: {flag: value}. Empty means default conditions.
    Anything else is not comparable with other runs. The cardinality grid
    is checked by card_partial: extra sizes do not change the score.
    """
    card = probe in _CARD_PROBES
    if (own := route.get("conditions")) is not None:
        return _active({k: v for k, v in own.items() if not (card and k == "sizes")})
    return _given(_of_probe(_DEFAULTS, probe), argv)


def _active(given: dict[str, str]) -> dict[str, str]:
    """Without the flag of a mode that is switched off: in routing_scalability only --density reads
    --klevels, and only the normal mode reads --levels.
    """
    unused = "levels" if "density" in given else "klevels"
    return {k: v for k, v in given.items() if k != unused}


def _of_probe(table: dict[str, dict[str, str]], probe: str) -> dict[str, str]:
    return next((v for k, v in table.items() if probe in (k, f"tools_{k}", f"structured_{k}", f"retrieval_{k}")), {})


def _given(known: dict[str, str], argv) -> dict[str, str]:
    """{flag: value} of the arguments that differ from the values in known."""
    args, out = [str(a) for a in argv or ()], {}
    for i, a in enumerate(args):
        flag, eq, value = a.partition("=")
        if flag not in known:
            continue
        if not eq:
            value = args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else "True"
        if _parts(value) != _parts(known[flag]):
            out[flag.lstrip("-").replace("-", "_")] = value
    return out


def _parts(value: str) -> set[str]:
    return {x.strip() for x in value.split(",") if x.strip()}


# The full set of steps or cases of a probe: a measurement without some of them is partial.
_GRIDS = {"output_cardinality": {"--sizes": ",".join(map(str, CARD_GRID))},
          "needle": {"--overlap": "verbatim,semantic"}, "multi_tool": {"--drivers": "native,text"},
          "routing_scalability": {"--levels": _DEFAULTS["routing_scalability"]["--levels"], "--klevels": "0,3,10,20,30",
                                  "--density": "None"},
          **{p: {f: v for f, v in flags.items() if f.lstrip("-").replace("-", "_") in GRID_FLAGS}
             for p, flags in _DEFAULTS.items() if p != "routing_scalability"}}


def partial_grid(probe: str, route: dict, argv=()) -> bool:
    """Only part of the standard set was run (--overlap verbatim, --sizes 110): the measurement says
    nothing about the other cases. The standard set given explicitly, or with extra steps, is
    complete.
    """
    grid = _of_probe(_GRIDS, probe)
    given = _active(route["conditions"] if "conditions" in route else _given(grid, argv))
    full = {f.lstrip("-").replace("-", "_"): _parts(v) for f, v in grid.items()}
    return any(k not in full or full[k] - _parts(v) for k, v in given.items() if k in GRID_FLAGS)


_DIAGNOSTIC = "диагностика: измерены не все форматы"


def diagnostic(probe: str, route: dict, argv=()) -> bool:
    """A finished run that is not entitled to an axis score (--targets xml, --sizes 200): its case
    outcomes are real. It is finished if the last
    summary line is there; for cardinality, the lines of all requested sizes.
    """
    lines = route.get("summary_lines") or []
    if probe in _CARD_PROBES:
        given = route.get("conditions") or _given(_GRIDS["output_cardinality"], argv)
        seen = {m[1] for ln in lines if (m := _RE_CARD_ROW.search(ln)) and _RE_CARD_TAG.search(m[3])}
        return bool(want := _parts(given.get("sizes", ""))) and want <= seen
    return any(_DIAGNOSTIC in ln for ln in lines)


def verdict(probe: str, route: dict, path: str = "") -> tuple[str, str]:
    """(status, reason) of a route in a record. path is the record's file."""
    if route.get("timed_out"):
        return INFRA, t("таймаут прогона", "the run timed out")
    lines = route.get("summary_lines") or []
    # LLMAuthError is about the key, not the model (401/403, "usage limit"): the probe then prints
    # "axis = 0.000", just like a real failure.
    if any("LLMAuthError" in ln for ln in lines):
        return INFRA, t("LLMAuthError в сводке", "LLMAuthError in the summary")
    # A delivery failure on any call makes the record incomplete: the model's answer cannot be told
    # apart from its absence.
    cls = (set(route.get("error_classes") or {}) | set(route.get("delivery_errors") or {}))
    if bad := infra_classes(cls):
        return INFRA, t("отказ доставки: ", "delivery failed: ") + ", ".join(bad)
    if any((m := _RE_INFRA_LINE.match(ln)) and int(m.group(1)) for ln in lines):
        return INFRA, t("infra_errors в сводке", "infra_errors in the summary")
    if any(_RE_NETWORK.search(ln) for ln in lines):
        return INFRA, t("сеть или таймаут вызова", "network error or timeout of a call")
    if any(_RE_ALL_FAILED.search(ln) for ln in lines):
        return INFRA, t("упали все вызовы, измерения нет", "every call failed")
    if any(_RE_REFUSAL.search(ln) for ln in lines):
        return INFRA, t("отказ провайдера (пауза, 402/404/429/5xx, Invalid JSON payload)", "the provider refused (402/404/429/5xx, Invalid JSON payload)")
    if route.get("incomplete") or not lines:
        return UNFINISHED, t("прогон оборвался до сводки", "the run stopped before the summary")
    if probe in _CARD_PROBES and card_cut(lines):
        return UNFINISHED, t("строка уровня оборвана до статуса", "a summary line is cut off")
    if probe in _CARD_PROBES and not card_rows(lines):
        return NOSCORE, t(f"нет ни одного уровня сетки {CARD_GRID}", f"no level of the grid {CARD_GRID}")
    if probe not in _CARD_PROBES and not AXES.has_score(probe, lines):
        return NOSCORE, t("в сводке нет строки балла: оборвана или формат прежней версии пробы", "no score line: cut off, or written by an older version of the probe")
    return OK, ""
