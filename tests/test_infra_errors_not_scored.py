"""A delivery failure (key, network, HTTP) must not become a class of answers. Otherwise a refused key
on every call gives the same summary as a model that missed everywhere.
"""
import asyncio
import contextlib
import io
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "scripts"), str(_ROOT)]

from llm_mesh.types import LLMAuthError, LLMValidationError  # noqa: E402
import probe_halluc_near_miss_hallucination as nm  # noqa: E402
import probe_lang_minimal_pairs as mp  # noqa: E402
from core import models_catalog, validity  # noqa: E402


class _Failing:
    def __init__(self, exc):
        self.exc = exc

    async def generate_structured(self, req):
        raise self.exc

    async def aclose(self):
        pass


def _run(probe, exc):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = asyncio.run(probe.probe_model(lambda: _Failing(exc), "X", 3))
        probe._summarize("X", res, 3)
    return buf.getvalue().splitlines()


def test_minimal_pairs_counts_every_rep():
    lines = _run(mp, LLMAuthError("401"))
    n = len(mp.CASES) * 3
    assert any(f"infra_errors={n}/{n}" in ln for ln in lines)


def test_auth_error_class_reaches_record_and_blocks_score():
    """probe_model with LLMAuthError → a store record → the ranking. The error class from the body of
    the run is kept and does not give the axis a score of 0.0.
    """
    import probe_halluc_coverage_critic as cc
    from core import record_run as rr
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runs = asyncio.run(cc.probe_model(lambda: _Failing(LLMAuthError("401 bad key")), "X (p)", 3))
        cc._summarize("X (p)", runs)
    models = rr.parse_run(buf.getvalue())
    md = models["X (p)"]
    assert md["error_classes"].get("LLMAuthError") >= 3
    assert validity.verdict("coverage_critic", md)[0] == validity.INFRA


# -- the full path: probe → record → ranking and coverage --

_LABEL = next(e["label"] for e in models_catalog.load() if not e.get("archived"))


def _store_run(probe_mod, stem, exc, ts, store):
    from core import record_run
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = asyncio.run(probe_mod.probe_model(lambda: _Failing(exc), _LABEL, 3))
        probe_mod._summarize(_LABEL, res, 3)
    record_run.record(stem, buf.getvalue(), ts=ts, store=str(store))


def _store_good(stem, summary, ts, store):
    from core import record_run
    record_run.record(stem, f"МОДЕЛЬ: {_LABEL}\n--- Сводка {_LABEL} ---\n{summary}\n",
                      ts=ts, store=str(store))


_CASES = [(nm, "halluc_near_miss_hallucination", "near_miss_hallucination",
           "  near_miss_hallucination axis = 1.000"),
          (mp, "lang_minimal_pairs", "minimal_pairs", "  OVERALL      72/72 = 1.00")]
