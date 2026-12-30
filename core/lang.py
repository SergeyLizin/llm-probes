"""Case language of a run: one definition for records and runs.

A run on English cases (--lang en) is never mixed with a Russian one. Sources in order of
reliability: the lang field of the record → the "lang=xx" header in the log (printed by
probe_runner.apply_lang) → --lang in argv → ru. Records and logs without a mark are historical and
Russian.
"""
from __future__ import annotations

import ast
import glob
import os
import re

DEFAULT = "ru"
_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
_RE_HEADER = re.compile(r"^lang=([a-z]{2,3})\s*$", re.M)


def from_argv(argv: list[str] | None) -> str | None:
    """--lang X / --lang=X; None if there is no flag. The last one wins, as in argparse."""
    a = [str(x) for x in (argv or [])]
    found = None
    for i, x in enumerate(a):
        if x == "--lang" and i + 1 < len(a):
            found = a[i + 1]
        elif x.startswith("--lang="):
            found = x.split("=", 1)[1]
    return found


def from_log(text: str) -> str | None:
    """Language from the log header; None if there is no header (a probe without apply_lang, or a log
    older than the English version). The first such line is used.
    """
    m = _RE_HEADER.search(text or "")
    return m.group(1) if m else None


def of_record(rec: dict) -> str:
    """Language of a stored record."""
    return rec.get("lang") or from_argv(rec.get("argv")) or DEFAULT


def _i18n_langs(path: str) -> set[str]:
    """Keys of the probe's I18N dictionary, from the syntax tree, without importing the probe."""
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError):
        return set()
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        if any(isinstance(t, ast.Name) and t.id == "I18N" for t in targets) \
                and isinstance(node.value, ast.Dict):
            return {k.value for k in node.value.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    return set()


def probes(lang: str, scripts_dir: str = _SCRIPTS) -> list[str]:
    """Probes with cases in the language: all of them for ru, otherwise those with the key in I18N.
    apply_lang reads the same dictionary, so planning and launch agree.
    """
    out = []
    for p in sorted(glob.glob(os.path.join(scripts_dir, "probe_*.py"))):
        stem = os.path.basename(p)[len("probe_"):-3]
        if stem != "runner" and (lang == DEFAULT or lang in _i18n_langs(p)):
            out.append(stem)
    return out
