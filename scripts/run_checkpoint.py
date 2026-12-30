"""Run chosen cases of a probe and save their outcomes. A probe with even one undelivered call is not
saved, so repeating the command runs only what is missing.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import glob
import importlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_ROOT, os.path.join(_ROOT, "scripts")) if p not in sys.path]

from probe_runner import apply_lang  # noqa: E402
from core import case_outcomes, checkpoint_set, lang, record_run  # noqa: E402
from core.ui import t  # noqa: E402

# Arguments of probe_model beyond (make_client, label, n).
_EXTRA = {"retrieval_needle": lambda m: {"distractors": m._distractors(40)}}


def _pair_cases(cases: dict, wanted: str) -> dict:
    """The grammar pair "<case>_both" in both orders: always choosing the first option gives half, not
    a pass. The outcome is stored under the pair's name.
    """
    name = wanted.removesuffix("_both")
    if name == wanted or name not in cases:
        raise ValueError(f"lang_minimal_pairs: нет пары {wanted}")
    case = {**cases[name], "category": wanted}
    swapped = {**case, "v1": case["v2"], "v2": case["v1"], "gold": 3 - case["gold"]}
    return {f"{wanted}_1": case, f"{wanted}_2": swapped}


def pick(probe: str, cases: dict, wanted: list[str]) -> dict:
    if probe == "lang_minimal_pairs":
        return {k: v for w in wanted for k, v in _pair_cases(cases, w).items()}
    missing = [w for w in wanted if w not in cases]
    if missing:
        raise ValueError(f"{probe}: нет кейсов {', '.join(missing)}")
    return {k: cases[k] for k in wanted}


@contextlib.contextmanager
def _only(mod, probe: str, wanted: list[str], protocol: int | None):
    """The probe with only the requested cases. If the protocol version changes the cases themselves,
    _cases(protocol) supplies them; other probes use CASES.
    """
    if protocol and hasattr(mod, "_cases"):
        everything = mod._cases
        chosen = pick(probe, everything(protocol), wanted)
        mod._cases = lambda _: chosen
        try:
            yield
        finally:
            mod._cases = everything
        return
    everything = dict(mod.CASES)
    mod.CASES.clear()
    try:
        mod.CASES.update(pick(probe, everything, wanted))
        yield
    finally:
        mod.CASES.clear()
        mod.CASES.update(everything)


@contextlib.contextmanager
def _setup(mod, language: str, protocol: int | None):
    """Language and scoring of the probe for the duration of the run: both replace its global names."""
    before = dict(vars(mod))
    try:
        if language != lang.DEFAULT:
            apply_lang(vars(mod), argparse.Namespace(lang=language))
        elif protocol and hasattr(mod, "use_protocol"):
            mod.use_protocol(protocol)
        yield
    finally:
        vars(mod).update(before)


async def run_probe(probe: str, wanted: list[str], make_client, label: str, n: int,
                    language: str = lang.DEFAULT) -> str:
    """The probe on the selected cases → the text record_run parses."""
    mod = importlib.import_module(f"probe_{probe}")
    protocol = checkpoint_set.PROTOCOL.get(probe)
    version = {"protocol": protocol} if protocol else {}
    out = io.StringIO()
    with (contextlib.redirect_stdout(out), _setup(mod, language, protocol),
          _only(mod, probe, wanted, protocol)):
        extra = _EXTRA[probe](mod) if probe in _EXTRA else {}
        res = await mod.probe_model(make_client, label, n, **extra, **version)
        args = (label, res, n)[:len(inspect.signature(mod._summarize).parameters)]  # some probes have no n
        mod._summarize(*args, **version)
    return out.getvalue()


def save(probe: str, wanted: list[str], text: str, n: int, out: str, language: str = lang.DEFAULT,
         malformed: dict[str, dict] | None = None) -> str:
    """Save the record if it holds the outcome of every case. Returns the reason for a refusal, or ''.
    malformed: answers rejected for their form, {case: {count, reason}}.
    """
    with tempfile.TemporaryDirectory() as tmp:
        record_run.record(probe, text, argv=["--checkpoint-set", "--n", str(n)], store=tmp)
        for path in glob.glob(os.path.join(tmp, "**", "*.json"), recursive=True) if malformed else ():
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            for route in rec["routes"]:
                route["malformed"] = malformed
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
        runs, skipped = case_outcomes.load(tmp, tmp, language)
        if skipped:
            return "; ".join(skipped)
        got = runs[probe][-1].cases if probe in runs else {}
        if missing := [w for w in wanted if w not in got]:
            return t("нет исхода кейсов: ", "no outcome for cases: ") + ", ".join(missing)
        shutil.copytree(tmp, out, dirs_exist_ok=True)
    return ""


def resume(out: str, plan: dict, language: str = lang.DEFAULT) -> set[str]:
    """Probes already recorded in out under the same plan (set, repeats, model)."""
    path = os.path.join(out, "plan.json")
    if os.path.isdir(out) and os.listdir(out):
        try:
            with open(path, encoding="utf-8") as f:
                same = json.load(f) == plan
        except (OSError, ValueError):
            same = False
        if not same:
            raise ValueError(t(f"каталог {out} занят другим прогоном: прогоны не смешиваются",
                               f"{out} already holds a different run; choose another --out"))
        return set(case_outcomes.load(out, out, language)[0])
    os.makedirs(out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    return set()
