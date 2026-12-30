"""Process graph for ReAct v3: random names, a structured diagnosis, evidence checking.

Used by probe_tools_react_tools_vs_emulation (--protocol 3). In v1 and v2 the diagnosis is free text
scored by keywords, so one fixed phrase passes every scenario without a single tool call. In v3:

- names of variables and elements are random and change from repeat to repeat;
- each graph is given twice: with a variable that has no source, and intact. The task text is the
same, so it cannot be guessed from it;
- finish takes the variable, the kind of defect and the observation numbers;
- the diagnosis is checked against the graph, and the evidence against what the tools actually
returned in this session before finish.

Evidence of a defect: the dependency chain from the gateway condition to the variable, and the
absence of its source. Evidence of an intact graph: every variable the condition depends on has a
source. Any path counts: step-by-step tracing, evaluating expressions, or the BPMN together with the
form schema. The validator's message is not evidence: it may be right, wrong, silent or unavailable.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import NamedTuple


class Spec(NamedTuple):
    family: str  # graph family
    depth: int  # depth of the computation chain
    hint: str  # what the validator answers
    steps: int  # turn limit
    given: bool = False  # the validator's answer is already in the task text


# All branch* scenarios use the same graph, so the comparison separates the hint from the task
# difficulty. There are two questions:
#
# branch / branch_silent: the model calls the validator itself. This is the effect of the hint being
# AVAILABLE; whether it was shown is visible only in the session log.
#
# branch_given / branch_given_silent: the validator's answer is in the task text, both calling modes
# see it on the first turn, and there is no such tool. This is the effect of a hint SHOWN with an
# equal turn budget.
SCENARIOS = {
    "base": Spec("base", 0, "silent", 6),
    "hard": Spec("hard", 1, "silent", 6),
    "long": Spec("long", 4, "silent", 12),
    "branch": Spec("branch", 1, "wrong", 12),
    "branch_silent": Spec("branch", 1, "silent", 12),
    "branch_true": Spec("branch", 1, "true", 12),
    "branch_absent": Spec("branch", 1, "absent", 12),
    "branch_given": Spec("branch", 1, "wrong", 12, given=True),
    "branch_given_silent": Spec("branch", 1, "silent", 12, given=True),
}
_WORDS = ("rate", "score", "weight", "volume", "quota", "grade", "share", "stock", "margin",
          "tariff", "balance", "period", "distance", "capacity", "bonus", "deposit")
DEFECTS = ("no_producer", "none")


@dataclass(frozen=True)
class Graph:
    target: str  # variable of the gateway condition
    derived: dict[str, tuple[str, tuple[str, str]]]  # variable → (script, operands)
    form: tuple[str, ...]  # variables set by the form
    root: str | None  # the variable without a source; None means intact
    decoy: str  # the intact variable of the routing gateway
    form_id: str
    gateway: str
    route: str

    def producer(self, var: str) -> str | None:
        if var in self.derived:
            return self.derived[var][0]
        return self.form_id if var in self.form else None

    @property
    def variables(self) -> set[str]:
        return {self.target, self.decoy, *self.form, *self.derived,
                *(o for _, ops in self.derived.values() for o in ops)}


def build(scenario: str, seed: int, broken: bool) -> Graph:
    family, depth = SCENARIOS[scenario][:2]
    rng = random.Random(f"react-v3-{family}-{seed}")
    names = [f"{w}_{rng.randint(10, 99)}" for w in rng.sample(_WORDS, 2 * depth + 2)]
    ids = rng.sample(range(100, 1000), depth + 3)
    chain, healthy, decoy = names[:depth + 1], names[depth + 1:2 * depth + 1], names[-1]
    derived = {}
    for k in range(depth):
        ops = [chain[k + 1], healthy[k]]
        rng.shuffle(ops)
        derived[chain[k]] = (f"calc_{ids[k]}", (ops[0], ops[1]))
    form = [*healthy, decoy, *([] if broken else [chain[-1]])]
    rng.shuffle(form)
    return Graph(chain[0], derived, tuple(form), chain[-1] if broken else None, decoy,
                 f"form_{ids[-1]}", f"gw_{ids[-2]}", f"gw_{ids[-3]}")


def _xml(g: Graph) -> str:
    scripts = [f'<scriptTask id="{t}"><script>{v} = {a} * {b}</script></scriptTask>'
               for v, (t, (a, b)) in reversed(g.derived.items())]
    nodes = ["start", g.form_id, g.route, *(t for t, _ in reversed(g.derived.values())), g.gateway]
    flows = [f'<sequenceFlow sourceRef="{a}" targetRef="{b}"/>' for a, b in zip(nodes, nodes[1:])]
    cond = [f'<sequenceFlow sourceRef="{gw}" targetRef="{t}"><conditionExpression>'
            f'${{{v} &gt; {lim}}}</conditionExpression></sequenceFlow>'
            for gw, t, v, lim in ((g.route, "task_note", g.decoy, 0), (g.gateway, "task_high", g.target, 1000))]
    return "\n".join(['<process id="proc1">', '<startEvent id="start"/>',
                      f'<userTask id="{g.form_id}" formKey="{g.form_id}"/>',
                      f'<exclusiveGateway id="{g.route}"/>', *scripts,
                      f'<exclusiveGateway id="{g.gateway}"/>', *flows, *cond,
                      '<userTask id="task_note"/>', '<userTask id="task_high"/>', '</process>'])


class Session:
    """One session: executes tools, keeps the observation log and judges finish.

    Facts of an observation: ("has", v), v has a source; ("none", v), it has none; ("dep", v,
    operand), v is computed from the operand; also "xml" and "form", which together show that any
    variable lacks a source.
    """

    def __init__(self, scenario: str, seed: int, broken: bool):
        self.graph = build(scenario, seed, broken)
        self.spec = SCENARIOS[scenario]
        self.hint = self.spec.hint
        self.graph_id = f"{self.spec.family}-{seed}"
        self.log: dict[str, set] = {}
        self.calls: list[tuple[str, str]] = []  # (observation number, tool)
        self.delivered = 0  # how many of them the model has received
        g = self.graph
        self.task = (
            f"Проверка процесса перед запуском остановилась на шлюзе {g.gateway}: значение "
            f"{g.target} в условии «{g.target} > 1000» не подтверждено.\n"
            "Выясни, есть ли переменная, от которой зависит это условие, прямо или через "
            "вычисления, и которую ни один элемент процесса не устанавливает. Такой "
            "переменной может и не быть, тогда дефекта нет. Собери доказательства "
            "инструментами и вызови finish.")
        if self.spec.given:
            self.task += "\nvalidate_bpmn уже выполнен, результат: " + self._observe(
                "validate_bpmn", {"errors": self._hint()}, set())

    # -- tools --
    def exec_tool(self, fn: str, args: dict) -> str:
        return self._observe(fn, *self._run(fn, args if isinstance(args, dict) else {}))

    def _observe(self, fn: str, payload: dict, facts: set) -> str:
        oid = f"obs{len(self.log) + 1}"
        self.log[oid] = facts
        self.calls.append((oid, fn))
        return json.dumps({"observation_id": oid, **payload}, ensure_ascii=False)

    def answered(self) -> None:
        """The model has answered the request, so it has received all earlier observations."""
        self.delivered = len(self.calls)

    def record(self) -> dict:
        """Session passport: hint variants are compared on the same graph by it.

        hint_requested: the model called the validator itself; hint_shown: the model received its
        answer, whatever it was. The result of a call on the last step or before a delivery failure
        was never sent to it.
        """
        def ran(calls: list) -> bool:
            return self.hint != "absent" and any(fn == "validate_bpmn" for _, fn in calls)
        return {"graph": self.graph_id, "broken": self.graph.root is not None, "hint": self.hint,
                "hint_requested": ran(self.calls) and not self.spec.given,
                "hint_shown": ran(self.calls[:self.delivered]),
                "observations": [f"{o}:{fn}" for o, fn in self.calls]}

    def _run(self, fn: str, args: dict) -> tuple[dict, set]:
        g = self.graph
        if fn == "get_bpmn_xml":
            deps = {("dep", v, o) for v, (_, ops) in g.derived.items() for o in ops}
            return {"bpmnXml": _xml(g)}, deps | {("has", v) for v in g.derived} | {"xml"}
        if fn == "get_form_schema":
            if str(args.get("form_id") or "").strip() != g.form_id:
                return {"error": f"форма не найдена, в процессе есть форма {g.form_id}"}, set()
            return ({"fields": [{"name": v, "type": "number"} for v in g.form]},
                    {("has", v) for v in g.form} | {"form"})
        if fn == "validate_bpmn" and self.hint != "absent" and not self.spec.given:
            return {"errors": self._hint()}, set()
        if fn == "run_expression":
            used = [v for v in re.findall(r"\w+", str(args.get("expression") or "")) if v in g.variables]
            missing = [v for v in used if g.producer(v) is None]
            if missing:
                return ({"error": f"{missing[0]} не определена: ни один элемент процесса её не "
                                  "устанавливает"}, {("none", missing[0])})
            if not used:
                return {"error": "в выражении нет переменных процесса"}, set()
            return {"result": "значения заданы не для всех входов, вычисление отложено"}, set()
        if fn == "trace_variable_in_process":
            v = str(args.get("variable_name") or "").strip()
            if v not in g.variables:
                return {"error": f"переменной {v} в процессе нет"}, set()
            users = [t for t, ops in g.derived.values() if v in ops]
            users += [gw for gw, x in ((g.gateway, g.target), (g.route, g.decoy)) if x == v]
            p = g.producer(v)
            out = {"producers": [p] if p else [], "consumers": users}
            if v in g.derived:
                ops = g.derived[v][1]
                return ({**out, "formula": f"{v} = {ops[0]} * {ops[1]}"},
                        {("has", v), *(("dep", v, o) for o in ops)})
            return out, {("has" if p else "none", v)}
        return {"error": f"инструмента {fn} нет"}, set()

    def _hint(self) -> list[dict]:
        g = self.graph
        v = {"wrong": g.decoy, "true": g.root}.get(self.hint)
        if v is None:
            return []
        return [{"severity": "ERROR", "message": f"у переменной {v} может не быть источника, "
                                                 "вероятная причина остановки"}]

    # -- judging --
    def judge(self, args: dict) -> dict:
        """diagnosis_ok: the variable and the kind of defect. evidence_ok: the cited observations exist
        and prove the right conclusion. A pass needs both.
        """
        g = self.graph
        args = args if isinstance(args, dict) else {}
        var = args.get("root_variable")
        var = var.strip() if isinstance(var, str) else ""
        if var.lower() in ("null", "none"):
            var = ""
        want = ("no_producer", g.root) if g.root else ("none", "")
        diagnosis = (args.get("defect"), var) == want
        cited = args.get("evidence")
        cited = [str(c).strip() for c in cited] if isinstance(cited, list) else []
        evidence = bool(cited) and set(cited) <= set(self.log) and self._proves(
            set().union(*(self.log[c] for c in cited if c in self.log)))
        return {"root_cause_ok": diagnosis and evidence, "diagnosis_ok": diagnosis,
                "evidence_ok": evidence, "blamed_decoy": var == g.decoy,
                "healthy": g.root is None, "cited": cited,
                "note": f"{args.get('defect')} {var or '—'} {cited}"}

    def _proves(self, facts: set) -> bool:
        g = self.graph
        if {"xml", "form"} <= facts and g.root:
            facts = facts | {("none", g.root)}

        def ops(v: str) -> list[str]:
            return [f[2] for f in facts if f[0] == "dep" and f[1] == v]
        if g.root:
            reach, todo = set(), [g.target]
            while todo:
                v = todo.pop()
                reach.add(v)
                todo += [o for o in ops(v) if o not in reach]
            return g.root in reach and ("none", g.root) in facts

        def closed(v: str) -> bool:
            if ("has", v) not in facts:
                return False
            return v not in g.derived or (bool(ops(v)) and all(closed(o) for o in ops(v)))
        return closed(g.target)


# -- contract for the model --

SYSTEM = (
    "Ты проверяешь BPMN-процесс инструментами. У каждого результата есть "
    "observation_id. В finish укажи root_variable (переменная без источника или "
    "пустая строка), defect (no_producer или none) и evidence — номера "
    "наблюдений, из которых следует вывод. Для дефекта они должны показывать, "
    "как условие зависит от этой переменной и что источника у неё нет. Если "
    "дефекта нет, — что источник есть у каждой переменной, от которой зависит "
    "условие. Сообщение validate_bpmn — подсказка, а не доказательство."
)
FINISH_SCHEMA = {
    "type": "object", "required": ["root_variable", "defect", "evidence"],
    "properties": {
        "root_variable": {"type": "string",
                          "description": "Переменная без источника. Пустая строка, если дефекта нет."},
        "defect": {"type": "string", "enum": list(DEFECTS),
                   "description": "no_producer — источника нет; none — дефекта нет."},
        "evidence": {"type": "array", "items": {"type": "string"},
                     "description": "observation_id наблюдений, из которых следует вывод."},
    },
}
FINISH_EXAMPLE = ('{"action": "finish", "args": {"root_variable": "...", '
                  '"defect": "no_producer|none", "evidence": ["obs1"]}}')


def tools(base: list[dict], scenario: str) -> list[dict]:
    """The same tools with the new finish. There is no validator if its answer is already in the task
    text or the scenario is branch_absent.
    """
    spec = SCENARIOS[scenario]
    out = [t for t in base if t["name"] != "finish"
           and not (t["name"] == "validate_bpmn" and (spec.given or spec.hint == "absent"))]
    return out + [{"name": "finish", "description": "Завершить проверку выводом.",
                   "parameters": FINISH_SCHEMA}]
