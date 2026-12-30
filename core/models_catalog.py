#!/usr/bin/env python3
"""Model catalogue: `id`, `provider` routes.

- `id` is what is measured (weights, quantization, reasoning mode); different quantizations have
different ids.
- `provider` is what serves it; models.json lists `providers` by priority.
- The route label is `<id> (<provider>)`; runs are keyed by `id`.
"""
from __future__ import annotations

import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

ID_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")

# Suffixes that probes themselves used to append to the label ("… (self_consistency)" and so on).
# The list is closed: any other suffix is part of the name, for example "X (llamacpp) (A1)" is a
# fine-tuned checkpoint, not the base. New probes do not need it: the exact label comes from the
# model_label line (probe_runner.print_model_banner).
_TAIL = re.compile(
    r"\s*(?:\((?:self_consistency|SCALING|POSITION|DENSITY(?: N=\d+)?|N_output@R\d+"
    r"|max_tokens≥[^()]*|legacy functions ReAct)\)|\[scenario=[^\[\]]*\]"
    r"|[—–-]\s+лестница\b.*)\s*$")

# Suffix of the reasoning / tool-only mode in an id (`gpt-55-ron` → family `gpt-55`).
_FAMILY_SUFFIX = re.compile(r"-(?:ron|roff|rlow|rhigh(?:-textonly)?)$")


def family_id(mid: str) -> str:
    """Weight family: the id without its reasoning suffix. Quantizations (`…-q4qat`, `…-q6kxl`) are
    separate families: those are different weights.
    """
    return _FAMILY_SUFFIX.sub("", mid)


def model_name(label: str) -> str:
    """Label without probe suffixes: "A1 (SCALING)" and "A1 (N_output@R95)" are one model, A1."""
    while (bare := _TAIL.sub("", label).strip()) and bare != label:
        label = bare
    return label


def resolve_label(label: str, entries: list[dict] | None = None):
    """Run label → (id, provider), or (None, None) if unknown. Case does not matter: catalogue labels
    are lower case (`phi-4 (polza)`), while stored runs also have `Phi-4 (polza)`.
    """
    entries = entries if entries is not None else load()
    routes = {e["label"].casefold(): (e["id"], e["provider"]) for e in entries}
    key = label.casefold()
    if key in routes:
        return routes[key]
    bare = _TAIL.sub("", label).strip()
    if bare and bare != label.strip():
        got = resolve_label(bare, entries)
        if got != (None, None):
            return got
    return None, None


def load(path: str | None = None) -> list[dict]:
    """The catalogue expanded into ROUTES (one client config per row).

    It uses the same code as probe runs (scripts/model_cli.expand_catalog).
    """
    import importlib.util
    s = importlib.util.spec_from_file_location(
        "model_cli", os.path.join(_ROOT, "scripts", "model_cli.py"))
    mcli = importlib.util.module_from_spec(s)
    s.loader.exec_module(mcli)
    return mcli.load_models_config(path or os.path.join(_ROOT, "models.json"))
