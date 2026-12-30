"""Shared shell of a probe run, on top of model_cli: --n, iteration over ready models (the others are
skipped with a warning), the banners record_run parses, and the async client context with aclose.
"""
from __future__ import annotations

import argparse
import asyncio
import builtins
import contextvars
import importlib.util
import io
import json
import os
import re
import sys
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from typing import Any

try:
    import fcntl
except ImportError:  # Windows: no locking
    fcntl = None

from model_cli import (  # noqa: F401 — re-export for probes with extra CLI flags
    add_model_args,
    configs_from_args,
    make_client_factory,
)

_BANNER = 78

def add_probe_args(
    ap: argparse.ArgumentParser,
    *,
    n_default: int = 3,
    n_help: str = "Число повторов на кейс/ячейку.",
) -> None:
    """Add --n and the shared model flags (see model_cli.add_model_args)."""
    ap.add_argument("--n", type=int, default=n_default, help=n_help)
    add_model_args(ap)

def print_model_banner(label: str, extra: str = "") -> None:
    """The banner is for people. The exact label is in the model_label line: from the banner alone
    record_run cannot tell a probe mode ("X  POSITION") from a part of the name ("Local (QAT)").
    """
    suffix = f"  {extra}" if extra else ""
    print(f"\n{'=' * _BANNER}\nМОДЕЛЬ: {label}{suffix}\n{'=' * _BANNER}\n"
          f"  model_label={json.dumps(label, ensure_ascii=False)}")
    if _conditions:
        print(f"  conditions={json.dumps(_conditions, ensure_ascii=False, sort_keys=True)}")


# Flags that do not define measuring conditions or are recorded separately (versions, scenario).
_NOT_CONDITIONS = {"help", "n", "json", "json_dir", "protocol", "generator", "scenario", "batch_size"}
_conditions: dict[str, str] = {}


def run_conditions(args: argparse.Namespace) -> dict[str, str]:
    """{flag: value} of the probe's parameters that differ from the defaults.

    They go into the run record: runs with different conditions are not compared
    (core/validity.py). A new flag of a probe is included automatically.
    """
    ap = getattr(args, "_parser", None)
    if ap is None:
        return {}
    model = {a.dest for g in ap._action_groups if g.title == "model" for a in g._group_actions}

    def norm(v: Any) -> str:  # "2,1" and "1, 2" are the same set
        return ",".join(sorted(x.strip() for x in str(v).split(",") if x.strip()))
    return {a.dest: norm(v) for a in ap._actions if a.dest not in _NOT_CONDITIONS | model
            and norm(v := getattr(args, a.dest)) != norm(a.default)}

def apply_lang(g: dict, args: argparse.Namespace) -> str:
    """Replace the language-dependent objects in the probe's globals() (cases, prompts, schemas,
    refusal patterns) with their version for args.lang.

    The probe declares I18N = {"en": {"CASES": ..., "SYSTEM": ..., ...}}, where the keys are names
    of module globals; the Russian version is those variables themselves. So scoring functions do
    not change, and the language is chosen once before the run. Prints "  lang=xx" for the log and
    record_run.
    """
    lang = getattr(args, "lang", "ru") or "ru"
    if lang != "ru":
        table = (g.get("I18N") or {}).get(lang)
        if not table:
            raise SystemExit(f"Проба не поддерживает --lang {lang}.")
        missing = [k for k in table if k not in g]
        if missing:
            raise SystemExit(f"I18N[{lang!r}] подменяет несуществующие имена: {missing}")
        g.update(table)
    args._lang_applied = lang
    print(f"lang={lang}")
    return lang


def parse_scoring_args(g: dict, ap: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse the arguments of a probe whose protocol versions differ only in scoring: v1 looked for a
    substring, v2 matches the whole answer.

    Russian cases use the probe's PROTOCOL, and its use_protocol turns on the scoring. English ones
    run only on v2.
    """
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=None,
                    help="версия скоринга; кейсы и запросы в обеих одни и те же")
    args = ap.parse_args()
    lang = apply_lang(g, args)
    if lang != "ru" and args.protocol == 1:
        ap.error(f"--lang {lang}: только --protocol 2")
    args.protocol = args.protocol or (g["PROTOCOL"] if lang == "ru" else 2)
    if lang == "ru":
        g["use_protocol"](args.protocol)
    return args


def is_model_answer_failure(exc: BaseException) -> bool:
    """True if the exception is about the MODEL's answer (it came but was malformed:
    LLMValidationError), not about delivery (key, network, timeout, provider HTTP error).

    The first is an honest failure of the case; the second is "no answer" and must not enter the
    score.
    """
    from llm_mesh.types import LLMValidationError
    return isinstance(exc, LLMValidationError)


def describe_exc(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:80]}"


def print_infra_errors(errors: list[str], total: int) -> None:
    """Summary line with the number of calls that got no answer from the model and the classes of
    errors.

    It is ALWAYS printed, even with zero: the line itself marks the new record protocol, and without
    it an honest zero cannot be told apart from an old record.
    core/validity.py reads it: infra_errors>0 makes the record unreliable.
    """
    top = Counter(errors).most_common(3)
    print(f"  infra_errors={len(errors)}/{total}  "
          + "  ".join(f"[{n}× {e}]" for e, n in top))


def print_summary_banner(title: str) -> None:
    print(f"\n{'#' * _BANNER}\nИТОГ {title}\n{'#' * _BANNER}")

def warn_skip(cfg: dict) -> None:
    label = cfg.get("label", "?")
    env_hint = ""
    bu = cfg.get("base_url_env") or ""
    ak = cfg.get("api_key_env") or ""
    sc = cfg.get("scope_env") or ""
    mu = "" if cfg.get("model") else (cfg.get("model_env") or "")
    parts = [p for p in (bu, ak, sc, mu) if p]
    if parts:
        env_hint = f" ({'/'.join(parts)})"
    print(f"\n[WARN] креды для {label} не заданы{env_hint} — пропущен")

def iter_ready_models(args: argparse.Namespace) -> Iterator[tuple[dict, Callable[[], Any]]]:
    """(cfg, make_client) for configs with credentials; the others are skipped with a warning."""
    global _conditions
    _transcript.clear()
    _conditions = run_conditions(args)
    for cfg in configs_from_args(args):
        make_client = make_client_factory(cfg)
        if make_client is None:
            warn_skip(cfg)
            continue
        yield cfg, make_client

_INFRA_EXC = ("LLMAuthError", "LLMTimeoutError", "LLMBudgetExceeded", "LLMRequestBlocked")


def delivery_error_class(exc: BaseException) -> str | None:
    """Class of a delivery failure (as in core/validity.infra_classes), or None for a malformed
    answer and other errors.
    """
    if is_model_answer_failure(exc):
        return None
    for c in type(exc).__mro__:
        if c.__name__ in _INFRA_EXC:
            return c.__name__
    text = str(exc)
    m = re.search(r"\bHTTP (40[1-4]|429|5\d\d)\b", text)
    if m:
        return f"HTTP {m.group(1)}"
    if type(exc).__name__ == "ProxyError" or re.search(r"\bnetwork error\b|All connection attempts failed", text):
        return "network"
    return None


class _DeliveryMeter:
    """Wrapper client: counts model calls and delivery failures and passes exceptions through
    unchanged.

    Reading and writing other attributes goes to the client itself: a probe turns on strict mode
    with client._no_degrade = True, and that setting must not stay in the wrapper.
    """

    _OWN = frozenset({"_client", "calls", "failed"})

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._client, name, value)

    def __init__(self, client: Any) -> None:
        self._client = client
        self.calls = 0
        self.failed: Counter = Counter()

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if name not in ("generate_text", "generate_structured"):
            return attr

        async def call(*a: Any, **kw: Any) -> Any:
            self.calls += 1
            try:
                return await attr(*a, **kw)
            except Exception as exc:
                cls = delivery_error_class(exc)
                if cls:
                    self.failed[cls] += 1
                raise
        return call


@asynccontextmanager
async def open_client(make_client: Callable[[], Any],
                      delivery_log: bool = True) -> AsyncIterator[Any]:
    """Create a client and guarantee aclose().

    Delivery failures are counted at the call site, where their type and cause are known, and
    printed as "delivery_errors=K/N classes={…}" before the summary. So the class does not depend on
    what the probe printed about the exception. delivery_log=False is for output_cardinality, where
    a failure at a large N is a result (see COLLAPSE in record_run).
    """
    client = make_client()
    meter = _DeliveryMeter(client)
    try:
        yield meter if delivery_log else client
    finally:
        if meter.failed:
            print(f"  delivery_errors={sum(meter.failed.values())}/{meter.calls}  "
                  f"classes={dict(meter.failed)}")
        await client.aclose()


# -- parallel run of models (gather) --
#
# Providers rarely share a rate limit, so models can run concurrently. The danger is that
# record_run.py parses the CAPTURED STDOUT as a state machine by model banners: if output of
# different tasks interleaved, lines would silently be attributed to the wrong model.
#
# So builtins.print is patched through contextvars. Each asyncio.Task has its own COPY of the
# context, each model writes to its own io.StringIO, and the buffer goes to the real stdout IN ONE
# PIECE when the task ends.
_output_buffer: contextvars.ContextVar[io.StringIO | None] = contextvars.ContextVar(
    "_output_buffer", default=None)
_real_print = builtins.print


# Output of the run since its start: from it an artifact gets the same measurement status as a
# stored record (_mark_validity).
_transcript: list[str] = []


def _context_print(*args: Any, **kwargs: Any) -> None:
    buf = _output_buffer.get()
    if buf is None and kwargs.get("file") in (None, sys.stdout):
        copy = io.StringIO()
        _real_print(*args, **{**kwargs, "file": copy, "flush": False})
        _transcript.append(copy.getvalue())
    if buf is not None and kwargs.get("file") in (None, sys.stdout):
        kwargs = {k: v for k, v in kwargs.items() if k != "file"}
        _real_print(*args, file=buf, **kwargs)
    else:
        _real_print(*args, **kwargs)


builtins.print = _context_print  # type: ignore[assignment]


async def gather_ready_models(
    args: argparse.Namespace,
    run_one: Callable[[dict, Callable[[], Any]], Awaitable[tuple[str, Any]]],
    max_concurrency: int = 6,
) -> dict[str, Any]:
    """{label: result} for all ready models, with run_one running IN PARALLEL.

    run_one: async def run_one(cfg, make_client) -> (label, result). max_concurrency is a common
    limit on simultaneous tasks; the rate limit of a provider is handled by the client's semaphore
    in llm-mesh.
    """
    sem = asyncio.Semaphore(max_concurrency)
    ready = list(iter_ready_models(args))

    async def _wrapped(cfg: dict, make_client: Callable[[], Any]) -> tuple[str, Any]:
        buf = io.StringIO()
        token = _output_buffer.set(buf)
        try:
            async with sem:
                label, result = await run_one(cfg, make_client)
        finally:
            _output_buffer.reset(token)
        _transcript.append(buf.getvalue())
        sys.stdout.write(buf.getvalue())
        sys.stdout.flush()
        return label, result

    tasks = [asyncio.ensure_future(_wrapped(cfg, mc)) for cfg, mc in ready]
    out: dict[str, Any] = {}
    for coro in asyncio.as_completed(tasks):
        label, result = await coro
        out[label] = result
    return out


def write_by_level_artifact(
    probe_name: str,
    n: int,
    models: dict[str, dict],
    level_names: list[str],
    get_level_score: Callable[[str, dict], float | tuple[int, int]],
    variant: str = "",
) -> str:
    """Write a by_level artifact.

    Format: {"probe": "...", "n": int, "models": {label: {"overall": f, "by_level": {"<level>":
    {"pass_rate": f, "n": int}, ...}}}}

        probe_name       name of the artifact file, artifacts/<probe_name>.json
        n                number of repeats
        models           {label: per-model data}, as returned by probe_model
        level_names      ordered list of level names (L0..L_top / sizes / etc.)
        get_level_score  callback(model_data, level_name) → (passed, total), or a mean score if a
    level is not a share of passed repeats
        variant          conditions not comparable with the published ones (see save_by_level_artifact)

    Returns the path of the file.
    """
    artifact: dict = {"probe": probe_name, "n": n, "models": {}}
    for label, model_data in models.items():
        model_entry: dict = {"overall": 0.0, "by_level": {}}
        all_avgs = []
        for level in level_names:
            got = get_level_score(model_data, level)
            if isinstance(got, tuple):
                passed, total = got
                avg = passed / total if total else 0.0
                model_entry["by_level"][str(level)] = {"pass_rate": round(avg, 3), "n": n,
                                                       "passed": passed, "total": total}
            else:  # no rounding: 1/3 as 0.333 creates a step that is not there
                avg = got
                model_entry["by_level"][str(level)] = {"pass_rate": round(avg, 12), "n": n}
            all_avgs.append(avg)
        model_entry["overall"] = round(sum(all_avgs) / len(all_avgs), 3) if all_avgs else 0.0
        artifact["models"][label] = model_entry
    return save_by_level_artifact(artifact, variant)


_ARTIFACTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "artifacts")


def _stored_models(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            loaded = json.load(f)
        return dict(loaded["models"])
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError):
        # a broken artifact must not stop the run, but must not be overwritten either: set it aside
        if os.path.isfile(path):
            os.replace(path, path + ".broken")
            print(f"!!! артефакт не читается, отложен: {path}.broken")
        return {}


@contextmanager
def _locked(path: str) -> Iterator[None]:
    """One writer per artifact: with two runs started at once the second would erase the models of the
    first. The lock file lies next to the artifact, since processes may have different temporary
    directories, and stays after writing: deleting it would give two writers different files.
    """
    folder, name = os.path.split(os.path.realpath(path))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f".{name}.lock"), "a") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        yield  # closing the file releases the lock


def _merged(old: dict | None, new: dict) -> dict:
    """A model's entry after a repeat. A failed run does not replace the earlier one; a successful run
    replaces only the levels the model answered.
    """
    if old is None:
        return new
    if new.get("status") in ("infra", "unfinished"):
        return old
    if "by_level" not in new or old.get("status") in ("infra", "unfinished"):
        return new  # levels of a rejected measurement are not inherited
    before = old.get("by_level") or {}
    if "status" not in old:  # old format: it is unknown whether there were delivery failures
        before = {k: {**v, "unchecked": True} for k, v in before.items()}
    fresh = {k: v for k, v in new["by_level"].items() if not v.get("refused") or k not in before}
    return {**new, "by_level": {**before, **fresh}}


def mark_validity(artifact: dict) -> None:
    """Measurement status of each model by the rules of the store: record_run parses the output and
    core/validity.py decides. Otherwise a delivery failure (429) would look like an honest zero
    of a level.
    """
    text = "".join(_transcript)
    _transcript.clear()
    if not text:
        return
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core", "record_run.py")
    try:
        spec = importlib.util.spec_from_file_location("record_run", path)
        rr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rr)
        routes = rr.parse_run(text)
        for label, entry in artifact["models"].items():
            route = rr.route_of(routes, label)
            if route is not None:
                entry["status"], entry["reason"] = rr._VALID.verdict(artifact["probe"], route)
                for n in route.get("refused_levels") or []:
                    if str(n) in entry.get("by_level", {}):
                        entry["by_level"][str(n)]["refused"] = True
    except Exception as exc:  # a finished run is worth more than its mark: write the artifact without it
        print(f"!!! статус замеров не определён: {type(exc).__name__}: {exc}")


def artifact_variant(protocol: int = 1, generator: int = 3, lang: str = "ru") -> str:
    """Directory name for a run on versions other than those of the published artifacts (Russian,
    protocol 1, generator 3); empty for those.
    """
    parts = [lang] * (lang != "ru") + [f"generator{generator}"] * (generator != 3) + [f"protocol{protocol}"] * (protocol != 1)
    return "-".join(parts)


def _levels(models: dict) -> tuple | None:
    """The set of levels most models have: old artifacts keep single runs on another grid."""
    seen = Counter(tuple(m["by_level"]) for m in models.values() if m.get("by_level"))
    return seen.most_common(1)[0][0] if seen else None


def save_by_level_artifact(artifact: dict, variant: str = "", path: str = "") -> str:
    """Add the models of a run to the probe's artifact. → the path of the file.

    variant is another protocol or generator version, or another set of levels: such a run goes to
    artifacts/<variant>/ and leaves the main table alone. A run with other levels (--sizes) is
    separated automatically. path is a file given explicitly by the user.
    """
    mark_validity(artifact)
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    for entry in artifact["models"].values():
        for level in (entry.get("by_level") or {}).values():
            level["ts"] = now
    probe_name = artifact["probe"]
    out = path or os.path.join(_ARTIFACTS, variant, f"{probe_name}.json")
    with _locked(out):
        known, mine = _levels(_stored_models(out)), _levels(artifact["models"])
        if path or not known or not mine or set(mine) == set(known):
            return _append(artifact, variant, out)
        variant = "-".join([*filter(None, [variant]), "levels", *mine])
        out = os.path.join(_ARTIFACTS, variant, f"{probe_name}.json")
        with _locked(out):  # the same file may be given in --json
            return _append(artifact, variant, out)


def _append(artifact: dict, variant: str, out: str) -> str:
    """Read, merge and write under a lock on the file out."""
    probe_name = artifact["probe"]
    if variant:
        artifact["variant"] = variant
    # MERGE, not overwrite: models are measured in batches, and writing only the current ones would
    # erase the per-level history of the rest. A model measured again replaces its own entry.
    stored = _stored_models(out)
    artifact["models"] = {**stored, **{k: _merged(stored.get(k), v) for k, v in artifact["models"].items()}}
    # An EMPTY artifact is not written at all: a run where no model worked has no data, and an empty
    # file would look like a broken format.
    if not artifact["models"]:
        print(f"by_level-артефакт {probe_name}: ни одной модели — файл не пишу")
        return out
    real = os.path.realpath(out)  # a link stays a link
    with open(real + ".tmp", "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    os.replace(real + ".tmp", real)  # an interrupted write does not damage the earlier file
    print(f"JSON-артефакт → {out}")
    return out
