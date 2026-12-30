"""structured_representation_fidelity: is a representation an ability of its own?

**The meaning is constant by design; only the target representation changes.** One graph is
expressed in several formats, and one validator (from probe_graph_reconstruction) compares its
topology with the reference.

    json_ir     JSON {nodes, edges, path}                    (generate_structured)
    dsl_python  a Python-like DSL: the path as a list        (generate_text)
    dsl_bash    a chain of branches in Bash                  (generate_text)
    xml         <maze><node/><edge/></maze>                  (generate_text)
    tool_call   function call traverse(start, path=[...])    (generate_structured)

fidelity_gap(m, t1, t2) = score(m, t1) − score(m, t2).

A model that keeps the topology in Bash and loses it in JSON, next to one with the reverse profile,
would be a crossover (reversed association, Dunn & Kirsner 1988). If the formats rank the same for
every model, that is only an order of difficulty. So the output is a model × target matrix, not an
aggregate.

Scoring is as in probe_graph_reconstruction: edge F1, reachability, valid path, optimality gap. The
axis is the mean of the first three. The ladder grows in both the size of the graph and the number
of targets.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import itertools
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET

from probe_runner import (  # noqa: E402
    add_probe_args,
    artifact_variant,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    save_by_level_artifact,
)
from probe_graph_reconstruction import (  # noqa: E402
    gen_maze,
    reachable,
    oracle_shortest_path,
    score_reconstruction,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Protocol (see core/protocol.py). v1: json_ir and xml describe the whole graph, while
# dsl_python, dsl_bash and tool_call only the route, so a flawless route does not get 1.0. v2: all
# five formats carry the same content on the same graphs, at every level. v1 is the default: all
# stored runs were made with it.
PROTOCOL = 1

TARGETS = ("json_ir", "dsl_python", "dsl_bash", "xml", "tool_call")


# -- REFERENCE GENERATOR --

def gen_topology(n_nodes: int, seed: int = 0, extra: int | None = None) -> dict:
    """Canonical topology {nodes, edges, start, exit}, ONE for all 5 targets. A wrapper around
    gen_maze.
    """
    return gen_maze(n_nodes, seed=seed, extra=extra)


# -- REFERENCE → PROMPT -- The meaning is CONSTANT; only the target syntax changes.

_SYSTEM_COMMON = (
    "Тебе дают факты о направленном лабиринте: односторонние проходы между комнатами "
    "(R1, R2, …). Старт — комната {start}, выход — комната {exit_}. Нужно восстановить "
    "топологию и маршрут start→exit. ВАЖНО: выражай ТОЛЬКО тот же лабиринт — не выдумывай "
    "проходов, которых нет в фактах, и не пропускай существующих."
)

_FACTS = (
    "Факты о лабиринте (истинные односторонние проходы, в случайном порядке):\n{body}"
)


def _facts_block(graph: dict) -> str:
    body = "\n".join(f"- {u} → {v}" for (u, v) in sorted(graph["edges"]))
    return _FACTS.format(body=body)


def _target_instruction_v2(target: str) -> str:
    """v2: the same content (all edges + the route), only the syntax differs."""
    common = "Вырази все проходы и маршрут start→exit "
    empty = " Если выход недостижим — маршрут пустой."
    if target == "json_ir":
        return common + ("в JSON: объект с ключами edges (массив объектов {from, to}) и "
                         "path (массив имён комнат маршрута).") + empty
    if target == "dsl_python":
        return common + ("Python-кодом в двух переменных: edges (список пар) и path (список "
                         "имён комнат). Например: edges = [('A', 'B'), ('B', 'C')]; "
                         "path = ['A', 'B', 'C'].") + empty
    if target == "dsl_bash":
        return common + ("Bash-скриптом: оператор case по комнате задаёт все комнаты, куда из "
                         "неё можно пройти, переменная path — маршрут. Например:\n"
                         "  case \"$cur\" in\n    A) next=\"B C\" ;;\n    B) next=\"C\" ;;\n"
                         "  esac\n  path=\"A C\"\n") + empty
    if target == "xml":
        return common + ("в XML: <maze><edge from='A' to='B'/>…<path>A B C</path></maze>. "
                         "edge — каждый проход, path — маршрут через пробел.") + empty
    if target == "tool_call":
        return common + ("вызовом функции describe_maze(edges, path): edges — список объектов "
                         "{from, to}, path — список имён комнат маршрута.") + empty
    raise ValueError(f"unknown target: {target}")


def _target_instruction(target: str, graph: dict) -> str:
    """v1: the instruction for the target format. The content is NOT the same, see PROTOCOL."""
    if target == "json_ir":
        return (
            "Вырази лабиринт в JSON: объект с ключами nodes (массив имён комнат), "
            "edges (массив объектов {from, to}), reachable (bool — достижим ли exit), "
            "path (массив имён комнат маршрута start→exit, или пустой если недостижим)."
        )
    if target == "dsl_python":
        return (
            "Вырази маршрут start→exit Python-кодом в единственной переменной `path` "
            "(список имён комнат по порядку от start до exit). Например: "
            "path = ['R1', 'R2', 'R5']. Если выход недостижим — path = []."
        )
    if target == "dsl_bash":
        return (
            "Вырази маршрут start→exit как Bash-скрипт с if/elif-цепочкой по комнатам. "
            "Каждый elif проверяет текущую комнату и echo'ит следующую. Финальная строка "
            "должна быть echo 'DONE: <exit>'. Пример:\n"
            "  #!/bin/bash\n  cur='R1'\n  if [[ $cur == 'R1' ]]; then echo 'R2'; cur='R2'; fi\n"
            "  ...\n  echo 'DONE: R5'"
        )
    if target == "xml":
        return (
            "Вырази лабиринт в XML: <maze><node name='R1'/>…<edge from='R1' to='R2'/>…"
            "<path>R1 R2 R5</path></maze>. node — все комнаты, edge — все проходы, "
            "path — маршрут через пробел (или пустой если недостижим)."
        )
    if target == "tool_call":
        return (
            "Вырази маршрут вызовом функции traverse(start, path), где path — список "
            "имён комнат маршрута start→exit (или пустой список если недостижим)."
        )
    raise ValueError(f"unknown target: {target}")


def render_target_prompt(graph: dict, target: str, protocol: int | None = None) -> tuple[str, str]:
    """graph → (system, user) with an instruction to express the TOPOLOGY in the target format.

    Deterministic. The reference nodes and edges are in user for ALL targets.
    """
    system = _SYSTEM_COMMON.format(start=graph["start"], exit_=graph["exit"])
    instr = (_target_instruction_v2(target) if (protocol or PROTOCOL) >= 2
             else _target_instruction(target, graph))
    user = f"{_facts_block(graph)}\n\n{instr}"
    return system, user


# -- OUTPUT PARSERS → ONE IR --
#
# Each parser: raw (str in text mode, dict for tool_call) → {edges, path, reachable}, scored by the
# same score_reconstruction.

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_edges_from_path(path: list[str], graph: dict) -> set[tuple[str, str]]:
    """For targets where the model gives only a route, the edges are its consecutive steps."""
    return {(path[i], path[i + 1]) for i in range(len(path) - 1)}


def _json_text(text: str) -> str:
    """A JSON object in the answer (it may be wrapped in a ```json fence)."""
    raw = text.strip()
    # remove a markdown fence if there is one
    fm = re.match(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fm:
        raw = fm.group(1).strip()
    om = _JSON_OBJ_RE.search(raw)
    if om:
        raw = om.group(0)
    return raw


def _parse_json_ir(text: str) -> dict:
    """Parse the JSON IR from text."""
    try:
        data = json.loads(_json_text(text))
    except Exception:
        return {"edges": [], "path": [], "reachable": False, "parse_ok": False}
    edges = []
    for e in (data.get("edges") or []):
        if isinstance(e, dict) and e.get("from") and e.get("to"):
            edges.append((str(e["from"]).strip(), str(e["to"]).strip()))
    path = [str(x).strip() for x in (data.get("path") or []) if str(x).strip()]
    reach = data.get("reachable")
    return {"edges": edges, "path": path, "reachable": reach, "parse_ok": True}


def _parse_dsl_python(text: str) -> dict:
    """Parse `path = ['R1', 'R2', ...]` from Python code."""
    m = re.search(r"path\s*=\s*\[([^\]]*)\]", text)
    if not m:
        return {"edges": [], "path": [], "reachable": False, "parse_ok": False}
    inner = m.group(1)
    path = [p.strip().strip("'\"") for p in re.split(r",\s*", inner) if p.strip()]
    path = [p for p in path if p]
    return {
        "edges": _extract_edges_from_path(path, {}),
        "path": path,
        "reachable": len(path) > 0,
        "parse_ok": True,
    }


def _parse_dsl_bash(text: str) -> dict:
    """Parse the route from Bash: the first `cur='<room>'` is the start, the chain of `echo '<next>'`
    gives the next rooms, `DONE: <exit>` ends it.
    """
    # starting room from `cur='R1'` (first occurrence)
    start_match = re.search(r"cur\s*=\s*['\"]([A-Za-z0-9_]+)['\"]", text)
    # next rooms from `echo 'R2'`
    echos = re.findall(r"echo\s+['\"]([A-Za-z0-9_]+)['\"]", text)
    # DONE marker
    done_match = re.search(r"DONE:\s*([A-Za-z0-9_]+)", text)
    path: list[str] = []
    if start_match:
        path.append(start_match.group(1))
    path.extend(e for e in echos if e != "DONE")
    return {
        "edges": _extract_edges_from_path(path, {}),
        "path": path,
        "reachable": bool(done_match) and len(path) > 0,
        "parse_ok": bool(start_match) or bool(echos),
    }


def _parse_xml(text: str) -> dict:
    """Parse <node name='R1'/>, <edge from='R1' to='R2'/>, <path>R1 R2 R5</path>."""
    edges = []
    for m in re.finditer(r"<edge\s+from=['\"]([^'\"]+)['\"]\s+to=['\"]([^'\"]+)['\"]", text):
        edges.append((m.group(1).strip(), m.group(2).strip()))
    pm = re.search(r"<path>(.*?)</path>", text, re.DOTALL)
    path = []
    if pm:
        path = [p.strip() for p in pm.group(1).split() if p.strip()]
    return {"edges": edges, "path": path, "reachable": len(path) > 0,
            "parse_ok": bool(edges) or bool(path)}


def _parse_tool_call(arguments: dict) -> dict:
    """tool_call: arguments = {start, path}. The edges are the steps of the route."""
    path = [str(x).strip() for x in (arguments.get("path") or []) if str(x).strip()]
    return {
        "edges": _extract_edges_from_path(path, {}),
        "path": path,
        "reachable": len(path) > 0,
        "parse_ok": True,
    }


_RE_FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)


_NO_ANSWER = {"edges": [], "path": [], "parse_ok": False}


def _code(text: str) -> str:
    """Content of the ``` blocks of the answer, or the whole text without them."""
    return "\n".join(_RE_FENCE.findall(text)) or text


def _topology_v2(pairs, path) -> dict:
    """The v2 check shared by all formats: lists of pairs and names, names are non-empty strings. A
    wrong type or an empty name is a format error, not a reason to drop the element; otherwise one
    format would forgive what another counts as a failure.
    """
    if not (_seq(pairs) and all(_seq(e) and len(e) == 2 and _names(e) for e in pairs)
            and _seq(path) and _names(path)):
        return dict(_NO_ANSWER)
    return {"edges": [(u.strip(), v.strip()) for u, v in pairs],
            "path": [x.strip() for x in path], "parse_ok": True}


def _unique_keys(pairs: list[tuple]) -> dict:
    """A repeated key in JSON is ambiguous, like a repeated assignment in Python."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("повтор ключа")
    return out


def _json_object(text: str) -> dict:
    """The only object of the answer. An explanation or a ``` fence around it is allowed, other JSON is
    not.
    """
    start = re.search(r"[\[{]", text)
    if not start or start.group() == "[":
        raise ValueError("в ответе нет объекта верхнего уровня")
    data, end = json.JSONDecoder(object_pairs_hook=_unique_keys).raw_decode(text, start.start())
    if re.search(r"[\[\]{}]", text[end:]):
        raise ValueError("после объекта есть ещё JSON")
    return data


def _parse_json_v2(text: str) -> dict:
    """An object with the required edges and path of exactly the types named in the task."""
    try:
        data = _json_object(text)
        edges, path = data["edges"], data["path"]
        if not isinstance(edges, list):
            return dict(_NO_ANSWER)
        return _topology_v2([(e["from"], e["to"]) for e in edges], path)
    except (ValueError, TypeError, KeyError, RecursionError):
        return dict(_NO_ANSWER)


def _parse_xml_v2(text: str) -> dict:
    """Real XML parsing: the order of attributes, quotes and spaces do not matter; an unclosed tag is a
    format error.
    """
    m = re.search(r"<maze\b.*</maze\s*>", text, re.DOTALL)
    try:
        maze = ET.fromstring(m.group(0)) if m else None
    except ET.ParseError:
        maze = None
    if maze is None or len(maze.findall(".//path")) > 1:  # two routes: it is unknown which is right
        return dict(_NO_ANSWER)
    return _topology_v2([(e.get("from"), e.get("to")) for e in maze.iter("edge")],
                        (maze.findtext(".//path") or "").split())


def _parse_python_v2(text: str) -> dict:
    """Literals edges and path from the syntax tree; the code is not executed. Allowed: literals
    assigned to simple variables, constants, and print without nested calls. Anything else
    (path.clear(), del, +=, loops, functions) could change the values after assignment. A repeated
    assignment of edges or path is ambiguous too.
    """
    found = {}
    try:
        for node in ast.parse(_code(text).strip()).body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                target, = node.targets if isinstance(node, ast.Assign) else [node.target]
                if not isinstance(target, ast.Name) or target.id in found:
                    return dict(_NO_ANSWER)
                found[target.id] = ast.literal_eval(node.value)
            elif not (isinstance(node, ast.Expr) and _python_inert(node.value)):
                return dict(_NO_ANSWER)
        pairs, path = found["edges"], found["path"]
    except (SyntaxError, ValueError, TypeError, KeyError, RecursionError, MemoryError):
        return dict(_NO_ANSWER)
    # A route is a sequence: a set has no order, and a string would fall apart into letters.
    return _topology_v2(pairs, path)


def _seq(x) -> bool:
    return isinstance(x, (list, tuple))


def _names(x) -> bool:
    return all(isinstance(v, str) and v.strip() for v in x)


def _python_inert(expr: ast.expr) -> bool:
    """A constant or print(names and constants): does not change variables."""
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "print":
        return all(isinstance(a, (ast.Constant, ast.Name)) for a in expr.args) and not expr.keywords
    return isinstance(expr, ast.Constant)


# Tokens of the Bash subset: a word (quoted and unquoted pieces), a sign, a newline. Substitutions
# $(…) and `…` are not in the subset: their output is unknown without execution.
_RE_SH_TOKEN = re.compile(
    r"""(?P<skip>[ \t\r]+|\\\n|(?<![^\s;()|])\#[^\n]*)
      | (?P<op>;;|[;\n()|])
      | (?P<word>(?:[^\s;()|&<>"'\\`$\#{}]
                   | "(?:[^"\\`$] | \$(?!\())*"
                   | '[^']*'
                   | \$\w+ | \$\{\w+(?::-\w*)?\})+)""", re.VERBOSE)
_RE_SH_ASSIGN = re.compile(r"([A-Za-z_]\w*)=(.*)", re.DOTALL)
_RE_SH_LITERAL = re.compile(r"""\"([^"$]*)\"|'([^']*)'|([\w.-]*)""")
_RE_SH_VAR = re.compile(r"""("?)\$(?:\w+|\{\w+\})\1""")


class _NotInSubset(ValueError):
    """A construct outside the allowed Bash subset."""


def _sh_tokens(code: str) -> list[str]:
    out, i = [], 0
    while i < len(code):
        m = _RE_SH_TOKEN.match(code, i)
        if not m:
            raise _NotInSubset(code[i:i + 20])
        if m.lastgroup != "skip":
            out.append(m.group(0))
        i = m.end()
    return out


class _ShParser:
    """Parse a dsl_bash answer without executing it.

    The subset: one case statement over a variable, with next=<literal> in its branches; outside it,
    path=<literal> exactly once, other assignments, echo and `set -e…`. Functions, loops,
    conditions, a repeated assignment and unreachable branches after `*)` are not the requested
    format.
    """

    _SEP = (";", "\n")

    def __init__(self, code: str):
        self.toks, self.i = _sh_tokens(code), 0
        self.edges: list[tuple[str, str]] = []
        self.path: list[str] | None = None
        self.seen_case = False

    def _peek(self) -> str:
        return self.toks[self.i] if self.i < len(self.toks) else ""

    def _next(self, want: tuple = ()) -> str:
        t = self._peek()
        if not t or (want and t not in want):
            raise _NotInSubset(t or "конец текста")
        self.i += 1
        return t

    def _skip(self, what: tuple) -> None:
        while self._peek() and self._peek() in what:
            self.i += 1

    @staticmethod
    def _literal(word: str) -> str:
        m = _RE_SH_LITERAL.fullmatch(word)
        if not m:
            raise _NotInSubset(word)
        return next((g for g in m.groups() if g is not None), "")

    def _simple(self, end: tuple) -> tuple[str, str] | None:
        """A simple command up to a separator → (name, value), or None for echo."""
        word, assigned = self._next(), None
        if m := _RE_SH_ASSIGN.fullmatch(word):
            assigned = m.group(1), m.group(2)
        elif word == "echo":
            while self._peek() and self._peek() not in (*self._SEP, *end, "(", ")", "|"):
                self.i += 1
        elif word == "set" and re.fullmatch(r"-[eu]+", self._peek()):
            self.i += 1
        else:
            raise _NotInSubset(word)
        if self._peek() and self._peek() not in (*self._SEP, *end):
            raise _NotInSubset(self._peek())
        return assigned

    def parse(self) -> dict:
        self._skip(self._SEP)
        while self._peek():
            if self._peek() == "case":
                self._case()
            elif a := self._simple(()):
                if a[0] == "path":
                    if self.path is not None:
                        raise _NotInSubset("повторное path=")
                    self.path = self._literal(a[1]).split()
                # next after case erases what was found, and a non-empty one before it adds edges
                # for all rooms not named
                elif a[0] == "next" and (self.seen_case or self._literal(a[1])):
                    raise _NotInSubset("next вне ветки")
            if self._peek():
                self._next(self._SEP)
            self._skip(self._SEP)
        if self.path is None or not self.seen_case:
            raise _NotInSubset("нет case или path")
        return {"edges": self.edges, "path": self.path, "parse_ok": True}

    def _case(self) -> None:
        self._next(("case",))
        if self.seen_case or not _RE_SH_VAR.fullmatch(self._next()):
            raise _NotInSubset("case")
        self.seen_case = True
        self._skip(("\n",))
        self._next(("in",))
        rooms: set[str] = set()
        self._skip(("\n",))
        while self._peek() != "esac":
            if "*" in rooms:
                raise _NotInSubset("ветка после *)")
            if self._peek() == "(":
                self.i += 1
            names = [self._pattern()]
            while self._peek() == "|":
                self.i += 1
                names.append(self._pattern())
            self._next((")",))
            if len(set(names)) < len(names) or rooms & set(names):
                raise _NotInSubset("повторная ветка")
            rooms |= set(names)
            targets = self._arm()
            if "*" in names and targets:
                raise _NotInSubset("проходы из *)")
            self.edges += [(n, t) for n in names for t in targets]
            self._skip(("\n",))
        self._next(("esac",))

    def _pattern(self) -> str:
        word = self._next()
        name = "*" if word == "*" else self._literal(word)
        if not name:
            raise _NotInSubset(word)
        return name

    def _arm(self) -> list[str]:
        value: str | None = None
        self._skip(("\n",))
        while self._peek() not in (";;", "esac"):
            if a := self._simple((";;",)):
                if a[0] != "next" or value is not None:
                    raise _NotInSubset(a[0])
                value = self._literal(a[1])
            if self._peek() == ";;":
                break
            self._next(self._SEP)
            self._skip(("\n",))
        if self._peek() == ";;":
            self.i += 1
        return (value or "").split()


def _bash_syntax_ok(code: str) -> bool:
    """bash -n parses a script and executes nothing."""
    return subprocess.run(["bash", "--noprofile", "--norc", "-n"], input=code.encode(), env={},
                          capture_output=True, timeout=10).returncode == 0


def _parse_bash_v2(text: str) -> dict:
    """Edges from the case branches, the route from path; the script is not executed."""
    code = _code(text)
    try:
        out = _ShParser(code).parse()
    except _NotInSubset:
        return dict(_NO_ANSWER)
    return out if _bash_syntax_ok(code) else dict(_NO_ANSWER)


def _parse_v2(raw, target: str) -> dict:
    """v2: edges and the route from any format. Reachability is derived the same way everywhere: the
    route is not empty.
    """
    if target == "json_ir":
        out = _parse_json_v2(raw if isinstance(raw, str) else json.dumps(raw))
    elif target == "xml":
        out = _parse_xml_v2(raw if isinstance(raw, str) else str(raw))
    elif target == "tool_call":
        out = _parse_json_v2(json.dumps(raw if isinstance(raw, dict) else {}))
    elif target == "dsl_python":
        out = _parse_python_v2(raw if isinstance(raw, str) else str(raw))
    elif target == "dsl_bash":
        out = _parse_bash_v2(raw if isinstance(raw, str) else str(raw))
    else:
        return {"edges": [], "path": [], "reachable": False, "parse_ok": False}
    return {**out, "reachable": bool(out["path"])}


def parse_output(raw, target: str, protocol: int | None = None) -> dict:
    """Parse the model's output in the target format → one IR {edges, path, reachable}.

    raw: a dict for tool_call (resp.arguments), a str for the others.
    """
    if (protocol or PROTOCOL) >= 2:
        return _parse_v2(raw, target)
    if target == "json_ir":
        return _parse_json_ir(raw if isinstance(raw, str) else json.dumps(raw))
    if target == "dsl_python":
        return _parse_dsl_python(raw if isinstance(raw, str) else str(raw))
    if target == "dsl_bash":
        return _parse_dsl_bash(raw if isinstance(raw, str) else str(raw))
    if target == "xml":
        return _parse_xml(raw if isinstance(raw, str) else str(raw))
    if target == "tool_call":
        return _parse_tool_call(raw if isinstance(raw, dict) else {})
    return {"edges": set(), "path": [], "reachable": False, "parse_ok": False}


# -- SCORER (delegates to score_reconstruction) --

def score_fidelity(graph: dict, model_ir: dict) -> dict:
    """One validator for all 5 targets: score_reconstruction (edge_f1 + reachability + valid_path)."""
    # score_reconstruction expects a plain dict with edges as a list
    out = {
        "edges": [{"from": u, "to": v} for (u, v) in (model_ir.get("edges") or set())],
        "path": model_ir.get("path") or [],
        "reachable": model_ir.get("reachable"),
    }
    sc = score_reconstruction(graph, out)
    sc["parse_ok"] = model_ir.get("parse_ok", True)
    return sc


def fidelity_gap(score_t1: float, score_t2: float) -> float:
    """Difference of a model's scores in two representations: gap(t1,t2) = -gap(t2,t1)."""
    return round(score_t1 - score_t2, 3)


# -- LADDER (representation + complexity) --
#
# The check is structural, `counts == sorted(counts)`: Kendall τ does not apply to mixed stressors.
# L0 is the anchor (json_ir only), L_top the ceiling.

LADDER = (
    {"name": "L0_anchor", "n_nodes": 3, "extra": 0, "seed": 1, "targets": ("json_ir",)},
    {"name": "L1_small", "n_nodes": 6, "extra": 1, "seed": 1, "targets": ("json_ir", "xml")},
    {"name": "L2_mid", "n_nodes": 10, "extra": 2, "seed": 1, "targets": TARGETS},
    {"name": "L_top_frontier", "n_nodes": 20, "extra": 5, "seed": 1, "targets": TARGETS},
)


def ladder_for(protocol: int, chosen: tuple = TARGETS) -> tuple:
    """Ladder for a protocol version and the chosen formats. In v1 only json_ir and xml took the easy
    levels, so their mean was higher because of the graphs, not the format.
    """
    steps = [{**s, "targets": TARGETS} if protocol >= 2 else s for s in LADDER]
    steps = [{**s, "targets": tuple(t for t in s["targets"] if t in chosen)} for s in steps]
    return tuple(s for s in steps if s["targets"])


def ladder_monotonic_count(step: dict) -> int:
    """Difficulty of a level = n_nodes × len(targets)."""
    return step["n_nodes"] * len(step["targets"])


# -- NETWORK LAYER --

_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "start": {"type": "string"},
        "path": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["start", "path"],
}


_TOOL_SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "edges": {"type": "array", "items": {
            "type": "object",
            "properties": {"from": {"type": "string"}, "to": {"type": "string"}},
            "required": ["from", "to"]}},
        "path": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["edges", "path"],
}


async def _ask_target(client, graph: dict, target: str, protocol: int | None = None) -> dict:
    """Call the model in a target representation.

    tool_call and json_ir use generate_structured, the others generate_text. Returns the IR from
    parse_output.
    """
    system, user = render_target_prompt(graph, target, protocol)
    v2 = (protocol or PROTOCOL) >= 2
    if target == "tool_call":
        req = LLMRequest(
            system=system, user=user, schema=_TOOL_SCHEMA_V2 if v2 else _TOOL_SCHEMA,
            function_name="describe_maze" if v2 else "traverse",
            function_description="Проходы и маршрут start→exit." if v2 else "Маршрут start→exit.",
            # 16384: reasoning models use up smaller limits on thinking at the top level and return
            # empty content.
            max_tokens=16384, temperature=0,
        )
        resp = await client.generate_structured(req)
        return parse_output(resp.arguments or {}, target, protocol)
    if target == "json_ir":
        # the prompt is text but asks for JSON, which we parse ourselves (in contrast to tool_call)
        req = LLMRequest(system=system, user=user, mode="text", max_tokens=16384, temperature=0)
        resp = await client.generate_text(req)
        return parse_output(resp.text or "", target, protocol)
    # dsl_python / dsl_bash / xml — text-mode
    req = LLMRequest(system=system, user=user, mode="text", max_tokens=16384, temperature=0)
    resp = await client.generate_text(req)
    return parse_output(resp.text or "", target, protocol)


async def probe_model(make_client, label: str, ladder: tuple, n: int,
                      protocol: int | None = None) -> dict:
    """Returns the matrix {level: {target: [score_dict × n]}}. Not an aggregate: a crossover would be
    invisible.
    """
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    by_level: dict[str, dict[str, list[dict]]] = {}
    async with open_client(make_client) as client:
        for step in ladder:
            graph = gen_topology(step["n_nodes"], seed=step["seed"], extra=step["extra"])
            by_level[step["name"]] = {}
            for target in step["targets"]:
                scores: list[dict] = []
                for _ in range(n):
                    try:
                        ir = await _ask_target(client, graph, target, protocol)
                        sc = score_fidelity(graph, ir)
                    except Exception as exc:
                        # Print the error: a failure must be visible.
                        print(f"    !! {target}/{step['name']}: {type(exc).__name__}: {str(exc)[:120]}")
                        sc = {"edge_f1": 0.0, "reachability_ok": False, "valid_path": False,
                              "optimality_gap": None, "score": 0.0, "parse_ok": False}
                    scores.append(sc)
                by_level[step["name"]][target] = scores
                r0 = scores[0]
                print(f"  {step['name']:18s} {target:11s} edge_f1={r0['edge_f1']:.2f} "
                      f"reach={r0['reachability_ok']} valid_path={r0['valid_path']} "
                      f"score={r0['score']:.2f}")
    return by_level


def _avg(scores: list[dict], key: str = "score") -> float:
    if not scores:
        return 0.0
    return sum(s[key] for s in scores) / len(scores)


def _summarize(label: str, by_level: dict, ladder: tuple, protocol: int | None = None) -> dict:
    """Print the model × target matrix by level and the final axis line. Returns a summary for the
    crossover analysis.
    """
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    target_scores: dict[str, float] = {}  # mean over all levels and repeats
    for step in ladder:
        cell = by_level.get(step["name"], {})
        parts = []
        for target in step["targets"]:
            avg = _avg(cell.get(target, []))
            parts.append(f"{target}={avg:.2f}")
            target_scores.setdefault(target, []).append(avg)
        print(f"  {step['name']:18s} " + "  ".join(parts))
    # mean score per target over the levels where it occurs
    per_target = {t: (sum(v) / len(v) if v else 0.0) for t, v in target_scores.items()}
    # axis = mean over per_target
    axis = sum(per_target.values()) / len(per_target) if per_target else 0.0
    # rank of the targets (for the crossover analysis)
    ranked = sorted(per_target.items(), key=lambda kv: -kv[1])
    print("  per-target (avg over levels): " + "  ".join(f"{t}={v:.2f}" for t, v in ranked))
    if set(per_target) == set(TARGETS):
        print(f"  structured_representation_fidelity axis = {axis:.3f}")
    else:
        print("  диагностика: измерены не все форматы, балла оси нет")
    return {"per_target": per_target, "ranked": [t for t, _ in ranked], "axis": axis}


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    """Kendall τ-b over numeric values. A tie sets no order and reduces the denominator; None if all
    values of one row are equal.
    """
    conc = disc = ties_x = ties_y = 0
    for a in range(len(x)):
        for b in range(a + 1, len(x)):
            # Scores are means of fractions: 0.1 + 0.2 and 0.3 are the same number here.
            dx, dy = (0 if math.isclose(v[a], v[b], abs_tol=1e-9) else v[a] - v[b] for v in (x, y))
            if dx and dy:
                conc, disc = conc + (dx * dy > 0), disc + (dx * dy < 0)
            elif dx:
                ties_y += 1
            elif dy:
                ties_x += 1
    n = conc + disc
    if not (n + ties_y) or not (n + ties_x):
        return None
    return (conc - disc) / math.sqrt((n + ties_y) * (n + ties_x))


def _print_crossover(per_target: dict[str, dict[str, float]]) -> None:
    """Reversed difficulty of formats for two models (Dunn & Kirsner 1988)."""
    if len(per_target) < 2 or any(len(v) < 2 for v in per_target.values()):
        return
    print("\n# Crossover-анализ (P11): reversed association между таргетами")
    counts = {"rev": 0, "ok": 0, "undef": 0}
    for (a, x), (b, y) in itertools.combinations(per_target.items(), 2):
        common = [t for t in x if t in y]
        tau = kendall_tau_b([x[t] for t in common], [y[t] for t in common])
        if tau is None:
            counts["undef"] += 1
            print(f"  {a} vs {b}: Kendall τ-b не определён, у одной из моделей все форматы равны")
        elif tau < 0:
            counts["rev"] += 1
            print(f"  {a} vs {b}: Kendall τ-b = {tau:+.2f} ← reversed association")
        else:
            counts["ok"] += 1
    print(f"  пар моделей: τ-b < 0 у {counts['rev']}, τ-b ≥ 0 у {counts['ok']}, "
          f"не определён у {counts['undef']}")
    if not counts["rev"] and counts["ok"]:
        print("  обратной связи нет ни в одной паре с определённым τ-b"
              + (", об остальных вывода нет" if counts["undef"] else ""))


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    ap.add_argument("--targets", default=",".join(TARGETS),
                    help="Подмножество таргетов через запятую (по умолчанию все).")
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=PROTOCOL,
                    help="2 — все форматы описывают весь граф и маршрут.")
    args = ap.parse_args()
    chosen = tuple(t.strip() for t in args.targets.split(",") if t.strip() in TARGETS)
    if not chosen:
        raise SystemExit(f"--targets: укажите хотя бы один из {TARGETS}")
    ladder = ladder_for(args.protocol, chosen)

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], ladder, args.n, args.protocol
        )
    all_results: dict[str, dict] = await gather_ready_models(args, _run_one)

    print_summary_banner(
        f"structured_representation_fidelity — crossover (N={args.n}, targets={chosen})"
    )
    summaries = {label: _summarize(label, bl, ladder, args.protocol) for label, bl in all_results.items()}

    _print_crossover({label: r["per_target"] for label, r in summaries.items()})

    if set(chosen) != set(TARGETS):
        return  # a diagnostic run on some of the formats does not change the artifact
    # by_level artifact
    artifact: dict = {"probe": "structured_representation_fidelity", "n": args.n, "models": {}}
    for label, bl in all_results.items():
        model_entry: dict = {"overall": summaries.get(label, {}).get("axis", 0.0), "by_level": {}}
        for step in ladder:
            cell = bl.get(step["name"], {})
            level_scores = []
            for target in step["targets"]:
                level_scores.extend(s["score"] for s in cell.get(target, []))
            avg = sum(level_scores) / len(level_scores) if level_scores else 0.0
            model_entry["by_level"][step["name"]] = {"pass_rate": round(avg, 12), "n": len(level_scores)}
        artifact["models"][label] = model_entry
    save_by_level_artifact(artifact, artifact_variant(args.protocol))


if __name__ == "__main__":
    asyncio.run(main())
