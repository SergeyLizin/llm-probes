"""Shared pytest setup: the repository root and scripts/ go to sys.path.

Probes import each other as neighbours (`from probe_runner import ...`), and tests import them as a
package (`from scripts import probe_*`), so both paths are needed.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS = os.path.join(_ROOT, "scripts")
for _p in (_ROOT, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)


import pytest

@pytest.fixture(autouse=True)
def isolated_llm_options(monkeypatch):
    """Factory calls assign LLM_OPTIONS directly; prevent cross-test route leakage."""
    monkeypatch.delenv("LLM_OPTIONS", raising=False)
    yield
    os.environ.pop("LLM_OPTIONS", None)
