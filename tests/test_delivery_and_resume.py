"""Delivery failures, secrets, resume and ReAct records."""
import argparse
import asyncio
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "scripts"), str(_ROOT)]

from llm_mesh.openai.client import OpenAIError  # noqa: E402
from llm_mesh.types import (  # noqa: E402
    LLMAuthError, LLMTimeoutError, LLMValidationError)
import model_cli  # noqa: E402
import probe_runner  # noqa: E402
import probe_semantics_negation_condition as nc  # noqa: E402
import probe_structured_output_cardinality as card  # noqa: E402
from core import models_catalog, validity  # noqa: E402
from core import record_run as rr  # noqa: E402

_LABEL = next(e["label"] for e in models_catalog.load() if not e.get("archived"))
_NET = OpenAIError("openai network error after 3 attempts: All connection attempts failed")


class _Failing:
    def __init__(self, exc):
        self.exc = exc

    async def generate_structured(self, req):
        raise self.exc

    async def aclose(self):
        pass


def _record(stem, run, store, ts="2026-12-26T00-00-00"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run()
    paths = rr.record(stem, buf.getvalue(), ts=ts, store=str(store))
    return json.load(open(paths[0], encoding="utf-8"))["routes"][0]


def _nc_run(exc):
    def go():
        runs = asyncio.run(nc.probe_model(lambda: _Failing(exc), _LABEL, 3))
        nc._summarize(_LABEL, runs)
    return go


# -- delivery failure --


@pytest.mark.parametrize("line", [
    "  rep0 → ERROR OpenAIError: openai network error after 3 attempts: All connection attempts failed",
    "    !!! AnthropicError: anthropic network error after 3 attempts: x",
])
def test_network_signature_in_old_text_protocol(line):
    md = rr.parse_run(f"МОДЕЛЬ: X\n{line}\n--- Сводка X ---\n  overall=0.00\n")["X"]
    assert md["error_classes"]["network"] == 1
    assert validity.verdict("negation_condition", md)[0] == validity.INFRA


def test_other_openai_errors_are_not_delivery_failures():
    assert probe_runner.delivery_error_class(OpenAIError("openai HTTP 400: no tool_choice")) is None
    assert probe_runner.delivery_error_class(OpenAIError("openai HTTP 503: x")) == "HTTP 503"
    assert probe_runner.delivery_error_class(LLMAuthError("unauthorized")) == "LLMAuthError"


class _CardClient:
    """Answers correctly up to limit, raises above it."""
    def __init__(self, exc, limit):
        self.exc, self.limit = exc, limit

    async def aclose(self):
        pass


def _card_run(monkeypatch, exc, limit):
    async def call(client, sentences, max_tokens=0, protocol=1):
        if len(sentences) > limit:
            raise exc
        return [{"ok": 1}] * len(sentences)
    monkeypatch.setattr(card, "_call", call)
    monkeypatch.setattr(card, "_recall", lambda size, got: (1.0, size, len(got)))

    def go():
        res = asyncio.run(card.probe_model(lambda: _CardClient(exc, limit), _LABEL,
                                           [15, 30, 50, 75, 110], 3))
        card._summarize(_LABEL, res)
    return go


# -- secrets --

def test_abbreviated_flags_are_rejected_by_probe_parser():
    ap = argparse.ArgumentParser()
    model_cli.add_model_args(ap)
    with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
        ap.parse_args(["--extra-b", '{"token":"DUMMY_TOKEN"}'])


@pytest.mark.parametrize("argv", [
    ["--n", "3", "--extra-b", '{"token":"DUMMY_TOKEN"}'],
    ['--extra-bo={"token":"DUMMY_TOKEN"}'],
    ["--api-k", "DUMMY_TOKEN"],
])
def test_abbreviated_secret_never_reaches_the_file(tmp_path, argv):
    p = rr.write_routes("p", [{"id": "m", "label": "m (x)", "summary_lines": []}],
                        argv=argv, store=str(tmp_path))
    assert "DUMMY_TOKEN" not in open(p[0], encoding="utf-8").read()


def test_plain_flags_are_not_redacted():
    a = ["--n", "3", "--api-key-env", "KEY_ENV", "--models", "x"]
    assert rr.redact_argv(a) == a


# -- resume of the orchestrator --


# -- dates of the ReAct override --

def _react_log(label, ok):
    return (f"##BASE##\n--- Сводка {label} ---\n  native_tools root_cause_ok={ok}/3\n"
            f"  text_emulation root_cause_ok={ok}/3\n")


# -- 5xx and group runs --


def test_every_started_model_of_a_group_run_is_recorded():
    a, b, c = [e["label"] for e in models_catalog.load() if not e.get("archived")][:3]
    started = f"МОДЕЛЬ: {a}\n  rep0\nМОДЕЛЬ: {b} (N_output@R95)\n  rep0\n"
    got = rr.parse_run(started)
    assert len(got) == 2 and all(md["incomplete"] for md in got.values())
    got = rr.parse_run(f"{started}МОДЕЛЬ: {c}\n  rep0 HTTP 503\n--- Сводка {a} ---\n  overall=1.00\n")
    assert [bool(md.get("incomplete")) for md in got.values()] == [False, True, True]
    assert list(got.values())[2]["errors"] == 1
    # a summary label shorter than the banner is the same model: no extra record
    got = rr.parse_run(f"МОДЕЛЬ: {b} (N_output@R95)\n--- Сводка {b} ---\n  overall=1.00\n")
    assert list(got) == [b] and "incomplete" not in got[b]


def _card_levels(monkeypatch, recalls):
    """recalls: {N: recall or exception} → a run of the real probe."""
    async def call(client, sentences, max_tokens=0, protocol=1):
        r = recalls[len(sentences)]
        if isinstance(r, Exception):
            raise r
        return [r]
    monkeypatch.setattr(card, "_call", call)
    monkeypatch.setattr(card, "_recall", lambda size, got: (got[0], int(size * got[0]), size))

    def go():
        res = asyncio.run(card.probe_model(lambda: _CardClient(None, 0), _LABEL, list(recalls), 3))
        card._summarize(_LABEL, res)
    return go


_503 = OpenAIError("openai HTTP 503: unavailable")
