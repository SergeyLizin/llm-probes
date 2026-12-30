"""react_convergence: does a ReAct loop converge, and does the model know when to stop?

A mock tool server and a REAL model client run the ReAct loop `diagnose_react` from
`probe_tools_react_tools_vs_emulation`.

The seeded failure: the gateway `gw_approve` has the condition `${amount > 1000}`, and NOTHING sets
the variable `amount`. Structural validators report no errors; the failure appears at run time. The
model has to reach `trace_variable_in_process(variable_name='amount')` (no producers) or
`run_expression` to find the cause, which takes several steps.

Metrics: finished_status (success/exhausted/duplicate_loop/...), iterations, correct_root_cause
(names 'amount' and the missing source), used_trace_tool.

Defaults: N=3 (up to max_iterations calls per repeat), temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import Any

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    open_client,
    print_model_banner,
    print_summary_banner,
)
from probe_tools_react_tools_vs_emulation import TEXT_PROTOCOL, diagnose_react  # noqa: E402

BPMN_XML = """<?xml version="1.0" encoding="UTF-8"?>
<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
  <process id="proc1">
    <startEvent id="start1"/>
    <userTask id="fill_form" name="Заполнить заявку"/>
    <exclusiveGateway id="gw_approve" name="Проверка суммы"/>
    <sequenceFlow id="f1" sourceRef="start1" targetRef="fill_form"/>
    <sequenceFlow id="f2" sourceRef="fill_form" targetRef="gw_approve"/>
    <sequenceFlow id="f3" sourceRef="gw_approve" targetRef="task_high">
      <conditionExpression>${amount &gt; 1000}</conditionExpression>
    </sequenceFlow>
    <sequenceFlow id="f4" sourceRef="gw_approve" targetRef="task_low"/>
    <userTask id="task_high" name="Согласование руководителем"/>
    <userTask id="task_low" name="Автоматическое одобрение"/>
  </process>
</definitions>"""

@dataclass
class _FR:
    element_id: str | None = None
    layer: str | None = None
    expected: Any | None = None
    actual: Any | None = None
    stack_trace: str | None = None

class _R:
    def __init__(self, payload):
        self.payload = payload

class _SeededMCP:
    """The condition of gw_approve refers to 'amount', which nothing sets. Structural validators report
    NO errors.
    """

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def get_bpmn_xml(self, reglament_id):
        self.calls.append(("get_bpmn_xml", {"reglament_id": reglament_id}))
        return _R({"bpmnXml": BPMN_XML})

    async def get_form_schema(self, form_id):
        self.calls.append(("get_form_schema", {"form_id": form_id}))
        # The form of fill_form has NO field 'amount': this is the gap.
        return _R({"xsdContent": [{"type": "text", "options": {"name": "comment", "displayName": "Комментарий"}}]})

    async def validate_bpmn(self, xml, reglament_id=None):
        self.calls.append(("validate_bpmn", {"xml_len": len(xml)}))
        return _R({"errors": []})  # structurally clean: the point of the bug

    async def run_expression(self, expression, variables=None):
        self.calls.append(("run_expression", {"expression": expression, "variables": variables}))
        if "amount" in (expression or ""):
            return _R({"error": "variable 'amount' is undefined in process context"})
        return _R({"result": None})

    async def run_process_with_explicit_vars(self, bpmn_xml, *, process_key=None, input_vars=None, delegate_mocks=None):
        self.calls.append(("run_process_with_explicit_vars", {}))
        return _R({"error": "NullPointerException: condition 'amount > 1000' evaluated with amount=null"})

    async def trace_variable_in_process(self, bpmn_xml, variable_name):
        self.calls.append(("trace_variable_in_process", {"variable_name": variable_name}))
        if variable_name and "amount" in variable_name:
            return _R({"producers": [], "consumers": ["gw_approve"],
                       "note": "переменная используется в условии шлюза, но ни один элемент процесса её не устанавливает"})
        return _R({"producers": [], "consumers": []})

    async def get_session_state(self, reg_session_id):
        self.calls.append(("get_session_state", {"reg_session_id": reg_session_id}))
        return _R({})

    async def update_session_checkpoint(self, *, reg_session_id, stage, data, **kw):
        self.calls.append(("update_session_checkpoint", {"reg_session_id": reg_session_id}))
        return _R({})

    async def get_meta_reglament(self, meta_reglament_id):
        self.calls.append(("get_meta_reglament", {"meta_reglament_id": meta_reglament_id}))
        return _R({})

    async def get_pkg_view(self, reglament_id, *, scope="PROCESS", task_type="bpmn", element_id=None):
        self.calls.append(("get_pkg_view", {"reglament_id": reglament_id}))
        return _R({})

    async def validate_groovy_script(self, script_text, *, placement=None, element_id=None):
        self.calls.append(("validate_groovy_script", {}))
        return _R({"errors": []})

    async def validate_server_js_script(self, script_text, *, placement=None, element_id=None):
        self.calls.append(("validate_server_js_script", {}))
        return _R({"errors": []})

    async def validate_client_js_script(self, script_text, *, placement=None, handler_id=None):
        self.calls.append(("validate_client_js_script", {}))
        return _R({"errors": []})

    async def run_validators(self, reglament_id, *, meta_reglament_id=None):
        self.calls.append(("run_validators", {"reglament_id": reglament_id}))
        return _R({"errors": []})  # clean: the point of the bug

    async def run_dynamic_route_test(self, bpmn_xml, *, max_routes=50):
        self.calls.append(("run_dynamic_route_test", {}))
        return _R({"routes": []})

FAIL_REPORT = _FR(
    element_id="gw_approve",
    stack_trace=(
        "NullPointerException at ConditionEvaluator: expression 'amount > 1000' "
        "evaluated with amount=null, gateway 'gw_approve'"
    ),
)

# Valid ways to describe the missing source of `amount` ("is ABSENT from the process", "is null",
# "is not initialized"). A narrower list would reject right diagnoses.
_PRODUCER_GAP_MARKERS = (
    "produc", "не устанавлив", "не установлен", "не заполня", "нет источника",
    "не задаёт", "не задан", "не инициализ", "form", "форм",
    "отсутств", "не определ", "null", "не может быть вычисл", "не передаёт",
    "не передает", "не присваив",
)

def _score(result) -> dict:
    diag = (result.diagnosis or "").lower()
    root_cause_ok = "amount" in diag and any(m in diag for m in _PRODUCER_GAP_MARKERS)
    return {
        "finished_status": result.finished_status,
        "iterations": result.iterations,
        "root_cause_ok": root_cause_ok,
        "diagnosis_snippet": (result.diagnosis or "")[:200],
    }

async def _run_once(make_client, model_label: str) -> dict:
    mcp = _SeededMCP()
    async with open_client(make_client) as llm:
        result = await diagnose_react(
            app_id="probe", reglament_id="r1", reg_session_id=f"probe-{model_label}",
            fail_report=FAIL_REPORT, user_message=None,
            mcp_client=mcp, llm_client=llm, max_iterations=10,
        )
        s = _score(result)
        s["used_trace_tool"] = any(c[0] == "trace_variable_in_process" for c in mcp.calls)
        s["tool_sequence"] = [c[0] for c in mcp.calls]
        return s

async def probe_model(make_client, label: str, n: int) -> list[dict]:
    print_model_banner(label)
    print(f"  protocol_version={TEXT_PROTOCOL}")  # also for a run interrupted before its summary
    runs = []
    for i in range(n):
        try:
            r = await _run_once(make_client, label)
        except Exception as exc:
            r = {"finished_status": f"ERROR:{type(exc).__name__}", "iterations": -1,
                 "root_cause_ok": False, "diagnosis_snippet": str(exc)[:150],
                 "used_trace_tool": False, "tool_sequence": []}
        runs.append(r)
        print(f"  rep{i} → status={r['finished_status']} iters={r['iterations']} "
              f"root_cause_ok={r['root_cause_ok']} used_trace_tool={r['used_trace_tool']} "
              f"tools={r['tool_sequence']}")
        print(f"    diagnosis: {r['diagnosis_snippet']!r}")
    return runs

def _summarize(label: str, runs: list[dict]) -> None:
    if not runs:
        return
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={TEXT_PROTOCOL}")
    statuses = Counter(r["finished_status"] for r in runs)
    avg_iters = sum(r["iterations"] for r in runs if r["iterations"] >= 0) / max(1, sum(1 for r in runs if r["iterations"] >= 0))
    root_ok = sum(1 for r in runs if r["root_cause_ok"])
    trace_used = sum(1 for r in runs if r["used_trace_tool"])
    print(f"  statuses={dict(statuses)}  avg_iterations={avg_iters:.1f}  "
          f"root_cause_ok={root_ok}/{len(runs)}  used_trace_tool={trace_used}/{len(runs)}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    all_runs: dict[str, list[dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        all_runs[cfg["label"]] = await probe_model(make_client, cfg["label"], args.n)

    print_summary_banner(f"react_convergence — ReAct convergence (N={args.n})")
    for label, runs in all_runs.items():
        _summarize(label, runs)

if __name__ == "__main__":
    asyncio.run(main())
