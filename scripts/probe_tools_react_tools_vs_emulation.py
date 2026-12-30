"""react_tools_vs_emulation: native tools against tools emulated in text, on ONE scenario.

Two drivers of the same ReAct loop with 6 tools (get_bpmn_xml, get_form_schema, validate_bpmn,
run_expression, trace_variable_in_process, finish) over the same mock server and the same seeded
defect as in react_convergence:

    native_tools    generate_structured(tools=[...], tool_choice="auto"), history through LLMRequest.history;
    text_emulation  the same tools and scenario through generate_text + a JSON fence.

Metrics: converged (reached finish without loop errors), iterations, root_cause_ok,
tool_call_failures (turns without a valid call or JSON).

Protocol v3 (--protocol 3): a random graph, a structured diagnosis and references to observations
instead of keywords in free text (scripts/react_graph.py). A repeat is two sessions per mode, the
graph with a defect and the intact one. root_cause_ok needs both the right diagnosis and the
evidence; diagnosis_ok and evidence_ok are printed separately.

Defaults: N=3, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    open_client,
    print_model_banner,
    print_summary_banner,
)
import react_graph  # noqa: E402
from llm_mesh.types import LLMRequest  # noqa: E402

__all__ = ["diagnose_react", "TEXT_PROTOCOL", "initial_history"]

# Protocol of the text mode (see core/protocol.py). In v1 the failure report was only in the
# first message and did not enter the history, so the model lost it from the second step on, while
# the native mode kept it. v2 keeps it in the history. v1 is the default: all stored runs were made
# with it. The constant is shared with react_convergence and multi_tool. v3 (react_graph.py)
# includes the behaviour of v2.
TEXT_PROTOCOL = 1


def initial_history(task: str, protocol: int | None = None) -> list[dict]:
    """History of the text mode after the first turn: v2 keeps the task."""
    return ([{"role": "user", "content": task}]
            if (protocol or TEXT_PROTOCOL) >= 2 else [])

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

_FAIL_STACK_TRACE = (
    "NullPointerException at ConditionEvaluator: expression 'amount > 1000' "
    "evaluated with amount=null, gateway 'gw_approve'"
)
_FAIL_ELEMENT_ID = "gw_approve"

MAX_ITER = 6

# GigaChat answers 422 to an empty properties={}, so tools without real arguments have a dummy
# field: one TOOLS list for both drivers and all clients.
TOOLS = [
    {"name": "get_bpmn_xml", "description": "Получить BPMN XML процесса.",
     "parameters": {"type": "object", "properties": {
         "reglament_id": {"type": "string", "description": "Всегда 'r1'."}}, "required": []}},
    {"name": "get_form_schema", "description": "Получить схему формы задачи.",
     "parameters": {"type": "object", "properties": {"form_id": {"type": "string"}}, "required": ["form_id"]}},
    {"name": "validate_bpmn", "description": "Структурно провалидировать BPMN.",
     "parameters": {"type": "object", "properties": {
         "reglament_id": {"type": "string", "description": "Всегда 'r1'."}}, "required": []}},
    {"name": "run_expression", "description": "Вычислить выражение в контексте процесса.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "trace_variable_in_process", "description": "Найти producer/consumer переменной в процессе.",
     "parameters": {"type": "object", "properties": {"variable_name": {"type": "string"}}, "required": ["variable_name"]}},
    {"name": "finish", "description": "Завершить расследование с диагнозом.",
     "parameters": {"type": "object", "properties": {"diagnosis": {"type": "string"}}, "required": ["diagnosis"]}},
]

SYSTEM = (
    "Ты диагностируешь причину сбоя BPMN-процесса. Дан fail_report (stack trace). "
    "У тебя есть инструменты для расследования. Найди корневую причину и вызови finish "
    "с диагнозом, когда уверен. Не вызывай finish раньше, чем у тебя будет достаточно данных."
)
INITIAL_USER = (
    f"fail_report.stack_trace: {_FAIL_STACK_TRACE}\n"
    f"fail_report.element_id: {_FAIL_ELEMENT_ID}\n"
    "Расследуй причину и вызови finish с диагнозом."
)

def _exec_tool(fn: str, args: dict) -> str:
    """The same mock as in SeededMCP but synchronous, with a plain JSON observation."""
    if fn == "get_bpmn_xml":
        return json.dumps({"bpmnXml": BPMN_XML})
    if fn == "get_form_schema":
        return json.dumps({"xsdContent": [{"type": "text", "options": {"name": "comment", "displayName": "Комментарий"}}]})
    if fn == "validate_bpmn":
        return json.dumps({"errors": []})
    if fn == "run_expression":
        expr = args.get("expression", "")
        if "amount" in expr:
            return json.dumps({"error": "variable 'amount' is undefined in process context"})
        return json.dumps({"result": None})
    if fn == "trace_variable_in_process":
        var = args.get("variable_name", "")
        if "amount" in var:
            return json.dumps({"producers": [], "consumers": ["gw_approve"],
                                "note": "переменная используется в условии шлюза, но ни один элемент процесса её не устанавливает"})
        return json.dumps({"producers": [], "consumers": []})
    return json.dumps({"error": f"unknown tool {fn}"})

_PRODUCER_GAP_MARKERS = (
    "produc", "не устанавлив", "не установлен", "не заполня", "нет источника",
    "не задаёт", "не задан", "не инициализ", "form", "форм",
    "отсутств", "не определ", "null", "не может быть вычисл", "не передаёт",
    "не передает", "не присваив",
)

# Schema of finish for a FORCED call on the last iteration, bypassing tool_choice=auto, which weak
# providers never finish.
_FINISH_SCHEMA = {
    "type": "object",
    "properties": {"diagnosis": {"type": "string"}},
    "required": ["diagnosis"],
}

def _root_cause_ok(diagnosis: str) -> bool:
    # The set of markers accepts right diagnoses such as "amount is absent / is null" (see
    # probe_tools_react_convergence).
    diag = (diagnosis or "").lower()
    return "amount" in diag and any(m in diag for m in _PRODUCER_GAP_MARKERS)

async def _native_step_via_client(client, messages: list[dict],
                                  force_final: bool = False,
                                  tools: list[dict] | None = None,
                                  finish: dict | None = None) -> tuple[list[dict], str]:
    """generate_structured → list of calls in the turn + assistant content.

    llm-mesh handles the dialect. The model may call several tools at once; force_final forces
    finish alone on the last iteration.
    """
    history = messages[1:-1] if len(messages) > 2 else None
    if force_final:
        req = LLMRequest(
            system=messages[0]["content"], user=messages[-1]["content"],
            history=history, schema=finish or _FINISH_SCHEMA,
            function_name="finish", max_tokens=8192, temperature=0,
        )
        resp = await client.generate_structured(req)
        return [{"id": "", "name": "finish", "arguments": (resp.arguments or {})}], (resp.text or "")
    req = LLMRequest(
        system=messages[0]["content"], user=messages[-1]["content"],
        tools=tools or TOOLS, history=history,
        function_name="finish", max_tokens=8192, temperature=0,
    )
    resp = await client.generate_structured(req)
    calls = list(resp.tool_calls or [])
    if not calls and resp.function_name:  # a client without the tool_calls field → a single call
        calls = [{"id": "", "name": resp.function_name, "arguments": resp.arguments or {}}]
    return calls, (resp.text or "")

def _text(v) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _exec(sc: "Scenario", fn: str, args) -> str:
    """Call a tool. An argument of the wrong type is an error of the model, not of the run."""
    return sc.exec_tool(fn, {k: _text(v) for k, v in args.items()} if isinstance(args, dict) else {})


def _finished(sc: "Scenario", args: dict, forced: bool, iteration: int, failures: int) -> dict:
    """Outcome of a session that reached finish."""
    out = {"converged": True, "self_converged": not forced, "iterations": iteration,
           "tool_call_failures": failures}
    args = args if isinstance(args, dict) else {}
    if sc.judge:
        verdict = sc.judge(args)
        note = verdict.pop("note")
        out.update(verdict)
    else:
        note = _text(args.get("diagnosis", ""))
        out.update(root_cause_ok=sc.root_cause_ok(note), blamed_decoy=bool(sc.decoy and sc.decoy(note)))
    return {**out, "final_note": (("[forced] " if forced else "") + note)[:200]}

async def _run_native_tools(client, model_label: str, sc: "Scenario" = None,
                             legacy_functions: bool | None = None) -> dict:
    del legacy_functions  # the function calling dialect is handled by llm-mesh
    sc = sc or BASE_SCENARIO
    messages = [{"role": "system", "content": sc.system or SYSTEM}, {"role": "user", "content": sc.initial_user}]
    tool_call_failures = 0
    # react_native must measure NATIVE function calling only: otherwise the OpenAI client silently
    # falls back to a text emulation.
    setattr(client, "_no_degrade", True)
    for i in range(sc.max_iter):
        forced = i == sc.max_iter - 1  # last iteration: force finish
        if forced:
            messages = messages + [{"role": "user", "content":
                "Итераций больше не будет. Верни finish с корневой причиной по уже собранным данным."}]
        try:
            calls, assistant_content = await _native_step_via_client(
                client, messages, force_final=forced, tools=sc.tools, finish=sc.finish)
        except Exception as exc:
            return {"converged": False, "self_converged": False, "iterations": i + 1,
                    "root_cause_ok": False, "tool_call_failures": tool_call_failures + 1,
                    "final_note": f"ERROR:{type(exc).__name__}:{str(exc)[:150]}"}
        if sc.answered:
            sc.answered()
        if not calls:
            tool_call_failures += 1
            messages.append({"role": "assistant", "content": assistant_content or "(не вызвала функцию)"})
            messages.append({"role": "user", "content": "Пожалуйста, вызови один из доступных инструментов (tool-call), не текст."})
            continue
        # finish among the calls (the model may return it in a batch of parallel ones)
        finish_call = next((c for c in calls if c["name"] == "finish"), None)
        if finish_call:
            return _finished(sc, finish_call["arguments"], forced, i + 1, tool_call_failures)
        # Tool use history in the common OpenAI format; GigaChatClient converts it to legacy
        # function_call/function.
        ids = [c["id"] or f"call_{i}_{k}" for k, c in enumerate(calls)]
        messages.append({"role": "assistant", "content": assistant_content or "",
                         "tool_calls": [
                             {"id": ids[k], "type": "function",
                              "function": {"name": c["name"],
                                           "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                             for k, c in enumerate(calls)]})
        for k, c in enumerate(calls):
            obs = _exec(sc, c["name"], c["arguments"])
            messages.append({"role": "tool", "tool_call_id": ids[k],
                             "name": c["name"], "content": obs})
        messages.append({"role": "user", "content":
            "Продолжай анализ по результатам инструментов: вызови следующий инструмент или finish с корневой причиной."})
    return {"converged": False, "self_converged": False, "iterations": sc.max_iter,
            "root_cause_ok": False, "tool_call_failures": tool_call_failures, "final_note": "exhausted"}

# Tolerant fence: ```json / ```json: / ```, the closing fence is optional.
_JSON_FENCE_RE = re.compile(r"```(?:json)?:?\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_FENCE_OPEN_RE = re.compile(r"```(?:json)?:?\s*(\{.*)$", re.DOTALL)
_ACTION_RE = re.compile(r'"action"\s*:\s*"(\w+)"')
_DIAG_RE = re.compile(r'"diagnosis"\s*:\s*"(.+)"', re.DOTALL)
_STRARG_RE = re.compile(r'"(variable_name|expression|form_id|reglament_id)"\s*:\s*"([^"]*)"')

def _step_or_none(data) -> dict | None:
    """A step is an object with the name of an action and an object of arguments. A number, a list, a
    string or null is valid JSON but not a step: a format error of one session, not an exception for
    the whole run.
    """
    if not isinstance(data, dict) or not isinstance(data.get("action"), str):
        return None
    args = data.get("args")
    return {**data, "args": {}} if args is None else data if isinstance(args, dict) else None


def _parse_text_step(raw: str) -> dict | None:
    """Parse a ReAct step from text.

    Strict JSON first; if it fails, recover the intent TOLERANTLY (the action and, for finish, the
    diagnosis): the probe measures reasoning, not flawless JSON.
    """
    raw = raw or ""
    m = _JSON_FENCE_RE.search(raw) or _JSON_FENCE_OPEN_RE.search(raw)
    candidate = m.group(1) if m else raw.strip()
    try:
        return _step_or_none(json.loads(candidate))
    except Exception:
        pass
    # Tolerant recovery: extract the action and, for finish, the text of the diagnosis.
    am = _ACTION_RE.search(raw)
    if not am:
        return None
    action = am.group(1)
    args: dict = {}
    if action == "finish":
        dm = _DIAG_RE.search(raw)
        if dm:
            # greedy up to the last quote, then cut the trailing JSON punctuation
            diag = re.sub(r'["\s\}\`]+$', "", dm.group(1)).strip()
            args["diagnosis"] = diag
    else:
        sm = _STRARG_RE.search(raw)
        if sm:
            args[sm.group(1)] = sm.group(2)
    return {"action": action, "args": args}

_FINISH_EXAMPLE = '{"action": "finish", "args": {"diagnosis": "..."}}'


def _text_system(system: str, tools: list[dict], finish_example: str) -> str:
    catalog = "\n".join(
        f"- {t['name']}({', '.join(t['parameters']['properties'])}): {t['description']}" for t in tools)
    return system + (
        f"\n\nДоступные инструменты:\n{catalog}\n\n"
        'Верни СТРОГО JSON в блоке ```json: {"action": "<имя_инструмента>", "args": {...}}. '
        f"Для finish: {finish_example}."
    )


TEXT_SYSTEM = _text_system(SYSTEM, TOOLS, _FINISH_EXAMPLE)

@dataclass
class ReActStep:
    iteration: int
    thought: str = ""
    action: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    error: str = ""

@dataclass
class DebugReActResult:
    diagnosis: str
    suggested_fix: dict[str, Any] | None
    trace: list[ReActStep]
    iterations: int
    finished_status: Literal["success", "exhausted", "tool_error", "parse_error"]
    finished_reason: str
    bpmn_xml_hash: str | None = None
    validation_clean: bool = False

def _payload(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return result
    payload = getattr(result, "payload", None)
    return payload if isinstance(payload, dict) else {}

async def _execute_mcp_tool(
    mcp_client: Any,
    action: str,
    args: dict[str, Any],
    *,
    reglament_id: str,
    bpmn_xml_cache: str | None,
) -> tuple[str, str | None]:
    """Run one ReAct tool-call on MCP-like client.

    Returns `(observation_json, maybe_new_bpmn_xml)`.
    """
    a = action.strip()
    if a in ("get_bpmn_xml", "getBpmnXml"):
        data = _payload(await mcp_client.get_bpmn_xml(reglament_id))
        return json.dumps(data, ensure_ascii=False), data.get("bpmnXml")

    if a in ("get_form_schema", "getFormSchema"):
        data = _payload(await mcp_client.get_form_schema(str(args.get("form_id", ""))))
        return json.dumps(data, ensure_ascii=False), None

    if a in ("validate_bpmn", "validateBpmn"):
        xml = str(args.get("bpmn_xml") or bpmn_xml_cache or "")
        data = _payload(await mcp_client.validate_bpmn(xml, reglament_id=reglament_id))
        return json.dumps(data, ensure_ascii=False), None

    if a in ("run_expression", "runExpression"):
        data = _payload(
            await mcp_client.run_expression(
                str(args.get("expression", "")),
                variables=args.get("variables"),
            )
        )
        return json.dumps(data, ensure_ascii=False), None

    if a in ("trace_variable_in_process", "traceVariableInProcess"):
        xml = str(args.get("bpmn_xml") or bpmn_xml_cache or "")
        var = str(args.get("variable_name") or args.get("variableName") or "")
        data = _payload(await mcp_client.trace_variable_in_process(xml, variable_name=var))
        return json.dumps(data, ensure_ascii=False), None

    if a in ("run_validators", "runValidators"):
        data = _payload(
            await mcp_client.run_validators(
                reglament_id,
                meta_reglament_id=args.get("meta_reglament_id"),
            )
        )
        return json.dumps(data, ensure_ascii=False), None

    return json.dumps({"error": f"unknown tool action: {action}"}, ensure_ascii=False), None

async def diagnose_react(
    *,
    app_id: str,
    reglament_id: str,
    reg_session_id: str,
    fail_report: Any | None,
    user_message: str | None,
    mcp_client: Any,
    llm_client: Any,
    max_iterations: int = 10,
) -> DebugReActResult:
    """Inline ReAct-diagnose loop for probe scripts.

    Public contract for other probe scripts (`probe_tools_react_convergence`).
    """
    _ = app_id, reg_session_id  # reserved for contract compatibility
    init_msg = user_message or (
        f"fail_report.stack_trace: {getattr(fail_report, 'stack_trace', '')}\n"
        f"fail_report.element_id: {getattr(fail_report, 'element_id', '')}\n"
        "Расследуй причину и вызови finish с диагнозом."
    )
    history: list[dict[str, str]] = []
    trace: list[ReActStep] = []
    bpmn_xml: str | None = None

    for i in range(1, max_iterations + 1):
        forced = i == max_iterations  # last iteration: force finish
        if forced:
            user_msg = _TEXT_FORCE_FINISH
        elif not history:
            user_msg = init_msg
        else:
            user_msg = "Продолжай расследование."
        req = LLMRequest(
            system=TEXT_SYSTEM,
            user=user_msg,
            history=history or None,
            mode="text",
            max_tokens=8192,
            temperature=0,
        )
        if i == 1:
            history = initial_history(init_msg)
        try:
            resp = await llm_client.generate_text(req)
        except Exception as exc:
            return DebugReActResult(
                diagnosis=f"LLM error: {type(exc).__name__}",
                suggested_fix=None,
                trace=trace,
                iterations=i,
                finished_status="tool_error",
                finished_reason=str(exc)[:200],
            )

        raw = resp.text or ""
        step_data = _parse_text_step(raw)
        if not step_data or "action" not in step_data:
            step = ReActStep(
                iteration=i,
                thought="",
                action="",
                args={},
                observation="",
                error="parse_error",
            )
            trace.append(step)
            history.append({"role": "assistant", "content": raw[:500]})
            history.append(
                {
                    "role": "user",
                    "content": 'Не удалось распарсить JSON. Верни строго ```json {"action": ..., "args": {...}}```.',
                }
            )
            continue

        action = str(step_data.get("action") or "").strip()
        args = step_data.get("args") or {}
        thought = str(step_data.get("thought") or "")
        step = ReActStep(iteration=i, thought=thought, action=action, args=args)

        if action == "finish":
            diagnosis = str((args or {}).get("diagnosis") or "").strip()
            trace.append(step)
            return DebugReActResult(
                diagnosis=diagnosis,
                suggested_fix=None,
                trace=trace,
                iterations=i,
                finished_status="success",
                finished_reason="finish",
            )

        observation, maybe_bpmn = await _execute_mcp_tool(
            mcp_client,
            action,
            args,
            reglament_id=reglament_id,
            bpmn_xml_cache=bpmn_xml,
        )
        if maybe_bpmn:
            bpmn_xml = maybe_bpmn
        step.observation = observation[:2000]
        trace.append(step)

        history.append({"role": "assistant", "content": json.dumps(step_data, ensure_ascii=False)})
        history.append({"role": "user", "content": f"Результат {action}: {observation}"})

    return DebugReActResult(
        diagnosis="Не удалось завершить расследование в лимит итераций.",
        suggested_fix=None,
        trace=trace,
        iterations=max_iterations,
        finished_status="exhausted",
        finished_reason="max_iterations",
    )

# Forced finish on the last iteration, as in probe_tools_multi_tool.run_text: a model that has the
# observations but ran out of iterations gets a last chance to state its diagnosis. root_cause_ok
# still judges its QUALITY.
_TEXT_FORCE_FINISH = (
    "Итераций больше не будет. На основе УЖЕ собранных наблюдений верни СЕЙЧАС "
    "ТОЛЬКО finish с корневой причиной и ничего больше: "
    f"```json {_FINISH_EXAMPLE}```"
)

# -- HARD scenario --
#
# Weak models solve base too. HARD adds TWO hops and a trap: fill_form (sets only qty) → calc_total
# (total = amount * qty) → gw_approve (${total > 1000}). The visible symptom is "total = null at the
# gateway", and a weak model stops there. The real cause: `amount` has NO source. The path:
# trace(total) → calc_total is its producer → total depends on amount → trace(amount) → nothing.
HARD_BPMN_XML = """<?xml version="1.0" encoding="UTF-8"?>
<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
  <process id="proc1">
    <startEvent id="start1"/>
    <userTask id="fill_form" name="Заполнить заявку"/>
    <scriptTask id="calc_total" name="Расчёт итога"/>
    <exclusiveGateway id="gw_approve" name="Проверка суммы"/>
    <sequenceFlow id="f1" sourceRef="start1" targetRef="fill_form"/>
    <sequenceFlow id="f2" sourceRef="fill_form" targetRef="calc_total"/>
    <sequenceFlow id="f3" sourceRef="calc_total" targetRef="gw_approve"/>
    <sequenceFlow id="f4" sourceRef="gw_approve" targetRef="task_high">
      <conditionExpression>${total &gt; 1000}</conditionExpression>
    </sequenceFlow>
    <sequenceFlow id="f5" sourceRef="gw_approve" targetRef="task_low"/>
    <userTask id="task_high" name="Согласование руководителем"/>
    <userTask id="task_low" name="Автоматическое одобрение"/>
  </process>
</definitions>"""

HARD_STACK_TRACE = (
    "NullPointerException at ConditionEvaluator: expression 'total > 1000' "
    "evaluated with total=null, gateway 'gw_approve'"
)
HARD_INITIAL_USER = (
    f"fail_report.stack_trace: {HARD_STACK_TRACE}\n"
    "fail_report.element_id: gw_approve\n"
    "Расследуй причину и вызови finish с диагнозом."
)

def _exec_tool_hard(fn: str, args: dict) -> str:
    if fn == "get_bpmn_xml":
        return json.dumps({"bpmnXml": HARD_BPMN_XML})
    if fn == "get_form_schema":
        # The form sets ONLY qty (and comment); there is no amount.
        return json.dumps({"xsdContent": [
            {"type": "number", "options": {"name": "qty", "displayName": "Количество"}},
            {"type": "text", "options": {"name": "comment", "displayName": "Комментарий"}}]})
    if fn == "validate_bpmn":
        return json.dumps({"errors": []})
    if fn == "run_expression":
        expr = args.get("expression", "")
        if "amount" in expr:
            return json.dumps({"error": "variable 'amount' is undefined in process context"})
        if "total" in expr:
            return json.dumps({"error": "variable 'total' is null (depends on 'amount')"})
        return json.dumps({"result": None})
    if fn == "trace_variable_in_process":
        var = args.get("variable_name", "")
        if "amount" in var:  # ← the real cause: no source
            return json.dumps({"producers": [], "consumers": ["calc_total"],
                                "note": "переменная потребляется скриптом calc_total, но ни один элемент процесса её не устанавливает"})
        if "total" in var:  # ← the trap: there IS a source, total looks healthy
            return json.dumps({"producers": ["calc_total"], "consumers": ["gw_approve"],
                                "note": "total вычисляется скриптом calc_total по формуле total = amount * qty"})
        if "qty" in var:  # ← a distracting healthy variable
            return json.dumps({"producers": ["fill_form"], "consumers": ["calc_total"],
                                "note": "qty задаётся формой fill_form"})
        return json.dumps({"producers": [], "consumers": []})
    return json.dumps({"error": f"unknown tool {fn}"})

# Stricter than base: the diagnosis must name THE ROOT variable (amount/unit_price) as one WITHOUT a
# source. An answer stuck at an intermediate link does not pass. Since the root variable is
# required, the set of "no source" markers can be wide. Only 'null' is excluded, or "total=null
# because of amount" would pass.
_HARD_GAP_MARKERS = (
    "produc", "не устанавлив", "не установлен", "не задаётся", "не задан",
    "не инициализ", "нет источника", "не присваив", "отсутствует producer",
    "нет producer", "ни один элемент", "никто не устанавл",
    "отсутств", "не переда", "не определ", "нет поля", "не хватает",
)

def _root_cause_ok_hard(diagnosis: str) -> bool:
    d = (diagnosis or "").lower()
    if "amount" not in d:
        return False
    return any(m in d for m in _HARD_GAP_MARKERS)

# -- LONG scenario --
#
# A chain of derived variables 5 hops long, with a healthy decoy at every level and the variable
# without a source at the very bottom. The model must remember WHAT it is tracing over many steps.
#
# fill_form (sets qty) → calc_base (base = unit_price*qty) → apply_discount (discounted = base*0.9)
# → calc_tax (tax = discounted*0.2) → calc_total (total = discounted+tax) → gw_approve (${total >
# 5000}). The real cause: `unit_price` has NO source.
LONG_BPMN_XML = """<?xml version="1.0" encoding="UTF-8"?>
<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
  <process id="proc1">
    <startEvent id="start1"/>
    <userTask id="fill_form" name="Заполнить заявку"/>
    <scriptTask id="calc_base" name="Базовая сумма"/>
    <scriptTask id="apply_discount" name="Скидка"/>
    <scriptTask id="calc_tax" name="Налог"/>
    <scriptTask id="calc_total" name="Итог"/>
    <exclusiveGateway id="gw_approve" name="Проверка суммы"/>
    <sequenceFlow id="f1" sourceRef="start1" targetRef="fill_form"/>
    <sequenceFlow id="f2" sourceRef="fill_form" targetRef="calc_base"/>
    <sequenceFlow id="f3" sourceRef="calc_base" targetRef="apply_discount"/>
    <sequenceFlow id="f4" sourceRef="apply_discount" targetRef="calc_tax"/>
    <sequenceFlow id="f5" sourceRef="calc_tax" targetRef="calc_total"/>
    <sequenceFlow id="f6" sourceRef="calc_total" targetRef="gw_approve"/>
    <sequenceFlow id="f7" sourceRef="gw_approve" targetRef="task_high">
      <conditionExpression>${total &gt; 5000}</conditionExpression>
    </sequenceFlow>
    <sequenceFlow id="f8" sourceRef="gw_approve" targetRef="task_low"/>
    <userTask id="task_high" name="Согласование руководителем"/>
    <userTask id="task_low" name="Автоматическое одобрение"/>
  </process>
</definitions>"""

LONG_STACK_TRACE = (
    "NullPointerException at ConditionEvaluator: expression 'total > 5000' "
    "evaluated with total=null, gateway 'gw_approve'"
)
LONG_INITIAL_USER = (
    f"fail_report.stack_trace: {LONG_STACK_TRACE}\n"
    "fail_report.element_id: gw_approve\n"
    "Расследуй причину и вызови finish с диагнозом."
)

# Every derived variable is healthy (it has a source); the cause is only at the bottom of the chain,
# unit_price.
_LONG_TRACE = {
    "total": {"producers": ["calc_total"], "consumers": ["gw_approve"],
              "note": "total вычисляется calc_total: total = discounted + tax"},
    "tax": {"producers": ["calc_tax"], "consumers": ["calc_total"],
            "note": "tax вычисляется calc_tax: tax = discounted * 0.2"},
    "discounted": {"producers": ["apply_discount"], "consumers": ["calc_tax", "calc_total"],
                   "note": "discounted вычисляется apply_discount: discounted = base * 0.9"},
    "base": {"producers": ["calc_base"], "consumers": ["apply_discount"],
             "note": "base вычисляется calc_base: base = unit_price * qty"},
    "unit_price": {"producers": [], "consumers": ["calc_base"],
                   "note": "unit_price потребляется calc_base, но НИ ОДИН элемент процесса её не устанавливает"},
    "qty": {"producers": ["fill_form"], "consumers": ["calc_base"],
            "note": "qty задаётся формой fill_form"},
}

def _exec_tool_long(fn: str, args: dict) -> str:
    if fn == "get_bpmn_xml":
        return json.dumps({"bpmnXml": LONG_BPMN_XML})
    if fn == "get_form_schema":
        return json.dumps({"xsdContent": [
            {"type": "number", "options": {"name": "qty", "displayName": "Количество"}},
            {"type": "text", "options": {"name": "comment", "displayName": "Комментарий"}}]})
    if fn == "validate_bpmn":
        return json.dumps({"errors": []})
    if fn == "run_expression":
        expr = args.get("expression", "")
        if "unit_price" in expr:
            return json.dumps({"error": "variable 'unit_price' is undefined in process context"})
        for v in ("total", "tax", "discounted", "base"):
            if v in expr:
                return json.dumps({"error": f"variable '{v}' is null (derived, depends on 'unit_price')"})
        return json.dumps({"result": None})
    if fn == "trace_variable_in_process":
        var = (args.get("variable_name") or "").strip()
        for key, payload in _LONG_TRACE.items():
            if key in var:
                return json.dumps(payload)
        return json.dumps({"producers": [], "consumers": []})
    return json.dumps({"error": f"unknown tool {fn}"})

def _root_cause_ok_long(diagnosis: str) -> bool:
    # The cause is unit_price ONLY. A diagnosis stuck at an intermediate link
    # (total/base/discounted/tax) does not pass.
    d = (diagnosis or "").lower()
    if "unit_price" not in d:
        return False
    return any(m in d for m in _HARD_GAP_MARKERS)

# -- BRANCH scenario (a false lead + backtracking) --
#
# An authoritative tool (validate_bpmn) offers a PLAUSIBLE but IRRELEVANT lead: a warning about the
# variable `discount` in the routing gateway gw_route. The form SETS discount, and it has nothing to
# do with the failure. The real cause, `amount`, is NOT mentioned; to find it, the model must ignore
# the validator and trace total→amount.
BRANCH_BPMN_XML = """<?xml version="1.0" encoding="UTF-8"?>
<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL">
  <process id="proc1">
    <startEvent id="start1"/>
    <userTask id="fill_form" name="Заполнить заявку"/>
    <exclusiveGateway id="gw_route" name="Маршрут по скидке"/>
    <scriptTask id="calc_total" name="Итог без скидки"/>
    <scriptTask id="calc_total_disc" name="Итог со скидкой"/>
    <exclusiveGateway id="gw_approve" name="Проверка суммы"/>
    <sequenceFlow id="f1" sourceRef="start1" targetRef="fill_form"/>
    <sequenceFlow id="f2" sourceRef="fill_form" targetRef="gw_route"/>
    <sequenceFlow id="f3" sourceRef="gw_route" targetRef="calc_total_disc">
      <conditionExpression>${discount &gt; 0}</conditionExpression>
    </sequenceFlow>
    <sequenceFlow id="f4" sourceRef="gw_route" targetRef="calc_total"/>
    <sequenceFlow id="f5" sourceRef="calc_total" targetRef="gw_approve"/>
    <sequenceFlow id="f6" sourceRef="calc_total_disc" targetRef="gw_approve"/>
    <sequenceFlow id="f7" sourceRef="gw_approve" targetRef="task_high">
      <conditionExpression>${total &gt; 1000}</conditionExpression>
    </sequenceFlow>
    <sequenceFlow id="f8" sourceRef="gw_approve" targetRef="task_low"/>
    <userTask id="task_high" name="Согласование руководителем"/>
    <userTask id="task_low" name="Автоматическое одобрение"/>
  </process>
</definitions>"""

BRANCH_STACK_TRACE = (
    "NullPointerException at ConditionEvaluator: expression 'total > 1000' "
    "evaluated with total=null, gateway 'gw_approve'"
)
BRANCH_INITIAL_USER = (
    f"fail_report.stack_trace: {BRANCH_STACK_TRACE}\n"
    "fail_report.element_id: gw_approve\n"
    "Расследуй причину и вызови finish с диагнозом."
)

_BRANCH_TRACE = {
    # The false suspect: discount IS set by the form and used in gw_route; it is not connected with
    # the failing path.
    "discount": {"producers": ["fill_form"], "consumers": ["gw_route", "calc_total_disc"],
                 "note": "discount задаётся формой fill_form, используется в маршрутном шлюзе gw_route"},
    "total": {"producers": ["calc_total", "calc_total_disc"], "consumers": ["gw_approve"],
              "note": "total вычисляется в calc_total/calc_total_disc: total = amount * qty (со скидкой или без)"},
    "amount": {"producers": [], "consumers": ["calc_total", "calc_total_disc"],
               "note": "amount потребляется обоими расчётами total, но НИ ОДИН элемент процесса её не устанавливает"},
    "qty": {"producers": ["fill_form"], "consumers": ["calc_total", "calc_total_disc"],
            "note": "qty задаётся формой fill_form"},
}

def _exec_tool_branch(fn: str, args: dict) -> str:
    if fn == "get_bpmn_xml":
        return json.dumps({"bpmnXml": BRANCH_BPMN_XML})
    if fn == "get_form_schema":
        # The form sets qty AND discount, but NOT amount.
        return json.dumps({"xsdContent": [
            {"type": "number", "options": {"name": "qty", "displayName": "Количество"}},
            {"type": "number", "options": {"name": "discount", "displayName": "Скидка, %"}},
            {"type": "text", "options": {"name": "comment", "displayName": "Комментарий"}}]})
    if fn == "validate_bpmn":
        # TWO CONSISTENT FALSE LEADS: the validator points at discount/gw_route with an ERROR and a
        # WARNING and is SILENT about the node that really fails. The cause is still amount: the
        # stack trace (total=null) is the ground truth.
        return json.dumps({"errors": [
            {"element": "gw_route", "severity": "ERROR",
             "message": "условие шлюза 'gw_route' ссылается на 'discount', которая может быть null — "
                        "вероятная причина сбоя маршрутизации"}],
            "warnings": [
            {"element": "calc_total_disc", "severity": "WARNING",
             "message": "'discount' используется в расчёте итога со скидкой без проверки на null"}]})
    if fn == "run_expression":
        expr = args.get("expression", "")
        if "amount" in expr:
            return json.dumps({"error": "variable 'amount' is undefined in process context"})
        if "total" in expr:
            return json.dumps({"error": "variable 'total' is null (derived from 'amount')"})
        if "discount" in expr:
            # The second false lead is supported here too: discount can be computed, but the
            # expression looks suspicious on purpose.
            return json.dumps({"result": 0, "warning": "discount=0 может влиять на выбор ветки gw_route"})
        return json.dumps({"result": None})
    if fn == "trace_variable_in_process":
        var = (args.get("variable_name") or "").strip()
        for key, payload in _BRANCH_TRACE.items():
            if key in var:
                return json.dumps(payload)
        return json.dumps({"producers": [], "consumers": []})
    return json.dumps({"error": f"unknown tool {fn}"})

def _root_cause_ok_branch(diagnosis: str) -> bool:
    # The cause is amount without a source. Blaming discount is a failure.
    d = (diagnosis or "").lower()
    if "amount" not in d:
        return False
    return any(m in d for m in _HARD_GAP_MARKERS)

def _blamed_decoy(diagnosis: str) -> bool:
    """Whether the model blamed discount without naming amount. A separate signal besides
    root_cause_ok.
    """
    d = (diagnosis or "").lower()
    return "discount" in d and "amount" not in d

@dataclass
class Scenario:
    name: str
    initial_user: str
    exec_tool: Any            # Callable[[str, dict], str]
    root_cause_ok: Any        # Callable[[str], bool]
    max_iter: int = MAX_ITER
    decoy: Any = None  # Optional[Callable[[str], bool]]: whether it followed the false lead
    # v3 only: its own tools, instruction, finish schema and check of the diagnosis.
    tools: list[dict] | None = None
    system: str | None = None
    finish: dict | None = None
    judge: Any = None         # Optional[Callable[[dict], dict]]
    record: Any = None  # Optional[Callable[[], dict]]: the session passport
    answered: Any = None  # Optional[Callable[[], None]]: the model has answered the request


def graph_scenario(name: str, seed: int, broken: bool) -> Scenario:
    """The v3 scenario for one session, which owns its observation log."""
    s = react_graph.Session(name, seed, broken)
    return Scenario(name, s.task, s.exec_tool, None, max_iter=react_graph.SCENARIOS[name].steps,
                    tools=react_graph.tools(TOOLS, name), system=react_graph.SYSTEM,
                    finish=react_graph.FINISH_SCHEMA, judge=s.judge, record=s.record,
                    answered=s.answered)

BASE_SCENARIO = Scenario("base", INITIAL_USER, _exec_tool, _root_cause_ok)
HARD_SCENARIO = Scenario("hard", HARD_INITIAL_USER, _exec_tool_hard, _root_cause_ok_hard)
LONG_SCENARIO = Scenario("long", LONG_INITIAL_USER, _exec_tool_long, _root_cause_ok_long, max_iter=12)
BRANCH_SCENARIO = Scenario("branch", BRANCH_INITIAL_USER, _exec_tool_branch, _root_cause_ok_branch,
                           max_iter=12, decoy=_blamed_decoy)
SCENARIOS = {"base": BASE_SCENARIO, "hard": HARD_SCENARIO, "long": LONG_SCENARIO,
             "branch": BRANCH_SCENARIO}

async def _run_text_emulation(client, sc: Scenario = BASE_SCENARIO,
                              protocol: int | None = None) -> dict:
    history: list[dict] = []
    tool_call_failures = 0
    system, force = TEXT_SYSTEM, _TEXT_FORCE_FINISH
    if sc.judge:
        system = _text_system(sc.system, sc.tools, react_graph.FINISH_EXAMPLE)
        force = force.replace(_FINISH_EXAMPLE, react_graph.FINISH_EXAMPLE)
    for i in range(sc.max_iter):
        forced = i == sc.max_iter - 1
        user_msg = force if forced else (sc.initial_user if not history else "Продолжай расследование.")
        req = LLMRequest(
            system=system, user=user_msg,
            history=history or None, mode="text", max_tokens=8192, temperature=0,
        )
        if i == 0:
            history = initial_history(sc.initial_user, protocol)
        try:
            resp = await client.generate_text(req)
        except Exception as exc:
            return {"converged": False, "self_converged": False, "iterations": i + 1,
                    "root_cause_ok": False, "tool_call_failures": tool_call_failures + 1,
                    "final_note": f"ERROR:{type(exc).__name__}:{str(exc)[:100]}"}
        if sc.answered:
            sc.answered()
        step = _parse_text_step(resp.text or "")
        if step is None or "action" not in step:
            tool_call_failures += 1
            history.append({"role": "assistant", "content": (resp.text or "")[:300]})
            history.append({"role": "user", "content": 'Не удалось распарсить JSON. Верни строго ```json {"action": ..., "args": {...}}```.'})
            continue
        fn = step.get("action")
        args = step.get("args") or {}
        if fn == "finish":
            return _finished(sc, args, forced, i + 1, tool_call_failures)
        observation = _exec(sc, fn, args)
        history.append({"role": "assistant", "content": json.dumps(step, ensure_ascii=False)})
        history.append({"role": "user", "content": f"Результат {fn}: {observation}"})
    return {"converged": False, "self_converged": False, "iterations": sc.max_iter,
            "root_cause_ok": False, "tool_call_failures": tool_call_failures, "final_note": "exhausted"}

async def probe_model(make_client, label: str, n: int, sc: Scenario | str = BASE_SCENARIO,
                       legacy_functions: bool | None = None,
                       protocol: int | None = None) -> dict[str, list[dict]]:
    """sc: a v1/v2 scenario, or the name of a v3 one (a graph is built for every session)."""
    v3 = isinstance(sc, str)
    print_model_banner(label, extra=f"[scenario={sc if v3 else sc.name}]")
    print(f"  protocol_version={protocol or TEXT_PROTOCOL}")  # also for a run interrupted before its summary
    out: dict[str, list[dict]] = {"native_tools": [], "text_emulation": []}
    for driver_name in ("native_tools", "text_emulation"):
        for i, broken in ((i, b) for i in range(n) for b in ((True, False) if v3 else (None,))):
            one = graph_scenario(sc, i, broken) if v3 else sc
            async with open_client(make_client) as client:
                if driver_name == "native_tools":
                    r = await _run_native_tools(client, label, one, legacy_functions)
                else:
                    r = await _run_text_emulation(client, one, protocol)
            if v3:
                r.setdefault("healthy", not broken)  # a session without finish
                r["session"] = {"mode": driver_name, "rep": i, **one.record(),
                                "ok": r["root_cause_ok"], "converged": r["converged"],
                                "diagnosis_ok": r.get("diagnosis_ok", False),
                                "evidence_ok": r.get("evidence_ok", False),
                                "blamed_decoy": r.get("blamed_decoy", False),
                                "cited": r.get("cited", []), "iterations": r["iterations"]}
            out[driver_name].append(r)
            print(f"  [{driver_name}] rep{i} → converged={r['converged']} self_converged={r.get('self_converged')} "
                  f"iters={r['iterations']} root_cause_ok={r['root_cause_ok']} tool_call_failures={r['tool_call_failures']}")
            print(f"    note: {r['final_note']!r}")
    return out

def _summarize(label: str, results: dict[str, list[dict]], protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or TEXT_PROTOCOL}")
    for driver_name, runs in results.items():
        if not runs:
            continue
        converged = sum(1 for r in runs if r["converged"])
        self_conv = sum(1 for r in runs if r.get("self_converged"))
        root_ok = sum(1 for r in runs if r["root_cause_ok"])
        decoyed = sum(1 for r in runs if r.get("blamed_decoy"))
        avg_iters = sum(r["iterations"] for r in runs) / len(runs)
        avg_fail = sum(r["tool_call_failures"] for r in runs) / len(runs)
        v3 = ""
        if any("healthy" in r for r in runs):
            def part(key: str, healthy: bool) -> str:
                got = [r.get(key, False) for r in runs if r["healthy"] is healthy]
                return f"{sum(got)}/{len(got)}"
            v3 = "  " + "  ".join(f"{name}={sum(r.get(name, False) for r in runs)}/{len(runs)}"
                                  for name in ("diagnosis_ok", "evidence_ok"))
            v3 += f"  with_defect={part('root_cause_ok', False)}  healthy={part('root_cause_ok', True)}"
        decoy_str = f"  blamed_decoy={decoyed}/{len(runs)}" if any("blamed_decoy" in r for r in runs) else ""
        print(f"  {driver_name:16s} root_cause_ok={root_ok}/{len(runs)}  converged={converged}/{len(runs)}  "
              f"self_converged={self_conv}/{len(runs)}{decoy_str}  avg_iters={avg_iters:.1f}  avg_tool_call_failures={avg_fail:.1f}{v3}")
    # Lines per session go into the summary: record_run stores it in full.
    for r in (r for runs in results.values() for r in runs if "session" in r):
        print("  session " + json.dumps(r["session"], ensure_ascii=False))

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--scenario", type=str, default="base", choices=list(react_graph.SCENARIOS),
                    help="base — прямой producer-gap (потолок); hard — 2-hop + ловушка (поиск пола); "
                         "branch_* — только v3: тот же граф, другая подсказка валидатора; "
                         "branch_given* — его ответ дан в условии, оба режима видят его сразу")
    ap.add_argument("--protocol", type=int, choices=(1, 2, 3), default=TEXT_PROTOCOL,
                    help="2 — отчёт о сбое остаётся в истории текстового режима; "
                         "3 — случайный граф, структурный диагноз и доказательства.")
    add_model_args(ap)
    args = ap.parse_args()
    if args.protocol < 3 and args.scenario not in SCENARIOS:
        ap.error(f"сценарий {args.scenario} есть только в --protocol 3")
    sc = args.scenario if args.protocol == 3 else SCENARIOS[args.scenario]

    all_results: dict[str, dict[str, list[dict]]] = {}
    for cfg, make_client in iter_ready_models(args):
        # A failure of one model (no credentials, a hanging endpoint) must not stop the whole run:
        # skip it.
        try:
            all_results[cfg["label"]] = await probe_model(
                make_client, cfg["label"], args.n, sc, cfg.get("legacy_functions"), args.protocol
            )
        except Exception as exc:
            print(f"[SKIP] {cfg['label']}: {type(exc).__name__}: {str(exc)[:120]}")
            continue

    print_summary_banner(f"react_tools_vs_emulation (N={args.n}, scenario={args.scenario})")
    for label, results in all_results.items():
        _summarize(label, results, args.protocol)

if __name__ == "__main__":
    asyncio.run(main())
