"""ReAct on GigaChat's legacy function calling.

The scenario is that of `probe_tools_react_tools_vs_emulation`, run through
generate_structured(tools=...). The probe keeps the history in the OpenAI format (tool_calls/tool);
llm-mesh converts it to `functions`/`function_call`.
"""
from __future__ import annotations

import argparse
import asyncio
import json

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

MAX_ITER = 6

# Answer budget per turn. With 1000 a reasoning model may spend everything on thinking and return
# finish_reason=length without a single character, which would look like an inability to call tools.
# The client also clips the value to the limit of the route.
DEFAULT_MAX_TOKENS = 4000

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

FAIL_STACK_TRACE = (
    "NullPointerException at ConditionEvaluator: expression 'amount > 1000' "
    "evaluated with amount=null, gateway 'gw_approve'"
)
FAIL_ELEMENT_ID = "gw_approve"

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

_FINISH_SCHEMA = {
    "type": "object",
    "properties": {"diagnosis": {"type": "string"}},
    "required": ["diagnosis"],
}

SYSTEM = (
    "Ты диагностируешь причину сбоя BPMN-процесса. Дан fail_report (stack trace). "
    "У тебя есть инструменты для расследования. Найди корневую причину и вызови finish "
    "с диагнозом, когда уверен. Не вызывай finish раньше, чем у тебя будет достаточно данных."
)
INITIAL_USER = (
    f"fail_report.stack_trace: {FAIL_STACK_TRACE}\n"
    f"fail_report.element_id: {FAIL_ELEMENT_ID}\n"
    "Расследуй причину и вызови finish с диагнозом."
)


def _exec_tool(fn: str, args: dict) -> str:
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


def _root_cause_ok(diagnosis: str) -> bool:
    diag = (diagnosis or "").lower()
    return "amount" in diag and (
        "produc" in diag or "не устанавлив" in diag or "не установлен" in diag
        or "не заполня" in diag or "нет источника" in diag or "не задаёт" in diag
        or "не задан" in diag or "не инициализ" in diag or "form" in diag or "форм" in diag
    )


async def _step(client, messages: list[dict], *, force_final: bool = False,
                max_tokens: int = DEFAULT_MAX_TOKENS
                ) -> tuple[str | None, dict, str]:
    """generate_structured → (name, args, assistant_text). llm-mesh handles the dialect."""
    history = messages[1:-1] if len(messages) > 2 else None
    if force_final:
        req = LLMRequest(
            system=messages[0]["content"], user=messages[-1]["content"],
            history=history, schema=_FINISH_SCHEMA,
            function_name="finish", max_tokens=max_tokens, temperature=0,
        )
    else:
        req = LLMRequest(
            system=messages[0]["content"], user=messages[-1]["content"],
            tools=TOOLS, history=history,
            function_name="finish", max_tokens=max_tokens, temperature=0,
        )
    resp = await client.generate_structured(req)
    return resp.function_name, (resp.arguments or {}), (resp.text or "")


async def _run_once(client, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict:
    """ReAct loop; history in the OpenAI format tool_calls/tool."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INITIAL_USER},
    ]
    tool_call_failures = 0
    for i in range(MAX_ITER):
        forced = i == MAX_ITER - 1
        if forced:
            messages = messages + [{
                "role": "user",
                "content": ("Итераций больше не будет. Верни finish с корневой "
                            "причиной по уже собранным данным."),
            }]
        try:
            fn, args, text = await _step(client, messages, force_final=forced,
                                         max_tokens=max_tokens)
        except Exception as exc:
            return {"converged": False, "iterations": i + 1, "root_cause_ok": False,
                    "tool_call_failures": tool_call_failures + 1,
                    "final_note": f"ERROR:{type(exc).__name__}:{exc}"}
        if not fn:
            tool_call_failures += 1
            messages.append({"role": "assistant", "content": text})
            messages.append({
                "role": "user",
                "content": "Пожалуйста, вызови один из доступных инструментов (tool-call), не текст.",
            })
            continue
        if fn == "finish":
            diag = args.get("diagnosis", "")
            return {"converged": True, "iterations": i + 1,
                    "root_cause_ok": _root_cause_ok(diag),
                    "tool_call_failures": tool_call_failures,
                    "final_note": (("[forced] " if forced else "") + diag)[:200]}
        call_id = f"call_{i}"
        messages.append({
            "role": "assistant", "content": text or "",
            "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": fn,
                             "arguments": json.dumps(args, ensure_ascii=False)},
            }],
        })
        messages.append({
            "role": "tool", "tool_call_id": call_id, "name": fn,
            "content": _exec_tool(fn, args),
        })
        messages.append({
            "role": "user",
            "content": ("Продолжай анализ по результатам инструментов: вызови "
                        "следующий инструмент или finish с корневой причиной."),
        })
    return {"converged": False, "iterations": MAX_ITER, "root_cause_ok": False,
            "tool_call_failures": tool_call_failures, "final_note": "exhausted"}


async def probe_model(make_client, label: str, n: int,
                      max_tokens: int = DEFAULT_MAX_TOKENS) -> list[dict]:
    print_model_banner(label, "(legacy functions ReAct)")
    runs = []
    async with open_client(make_client) as client:
        for i in range(n):
            try:
                r = await _run_once(client, max_tokens)
            except Exception as exc:
                r = {"converged": False, "iterations": -1, "root_cause_ok": False,
                     "tool_call_failures": -1,
                     "final_note": f"ERROR:{type(exc).__name__}:{exc}"}
            runs.append(r)
            print(f"  rep{i} -> converged={r['converged']} iters={r['iterations']} "
                  f"root_cause_ok={r['root_cause_ok']} "
                  f"tool_call_failures={r['tool_call_failures']}")
    return runs


def _summarize(label: str, runs: list[dict]) -> None:
    """Summary block PER MODEL.

    `core/record_run.py` opens a model's block only by the header line below (`_RE_SUMMARY`);
    without it the run is stored as `incomplete: True` with no cases. The format of a case line is
    set by the recorder too (`_RE_CASE_BARE`): two or more spaces, the case name, `ok/total =
    share`.
    """
    n = len(runs) or 1
    conv = sum(1 for r in runs if r.get("converged"))
    ok = sum(1 for r in runs if r.get("root_cause_ok"))
    # Negative values mark a failed repeat from probe_model.
    fails = sum(max(r.get("tool_call_failures", 0), 0) for r in runs)
    print(f"\n--- Сводка {label} ---")
    print(f"  converged {conv}/{n} = {conv / n:.2f}")
    print(f"  root_cause_ok {ok}/{n} = {ok / n:.2f}")
    print(f"  tool_call_failures {fails}/{n} = {fails / n:.2f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                    help="Бюджет ответа на тур; на reasoning-моделях тесный "
                         "бюджет даёт пустой ответ, а не отказ от инструментов.")
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(make_client, cfg["label"], args.n,
                                              args.max_tokens)

    all_runs = await gather_ready_models(args, _run_one)

    print_summary_banner(f"tools_react_legacy_functions — ReAct via FC (N={args.n})")
    for label, runs in all_runs.items():
        _summarize(label, runs)


if __name__ == "__main__":
    asyncio.run(main())
