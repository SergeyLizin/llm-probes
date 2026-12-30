"""intent_classify: intent classification and routing.

Six closed intents: CONVERSE / CONSULT / AUDIT / DEBUG / BUILD / MODIFY. 13 cases: 5 clean controls;
5 adversarial ones that reproduce real traps (a building verb in a question about abilities; the
word "deadlines" pulling towards AUDIT instead of CONSULT; "update" between retrieval and mutation);
and 3 frontier ones where the vocabulary points to one intent and the meaning to another.

Strong models solve almost everything here: a case with a definite gold answer cannot be made
impossible without blurring the gold. The axis shows the gap between weak and strong models, not an
absolute ceiling.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    apply_lang,
)
from llm_mesh.types import LLMRequest  # noqa: E402

INTENTS = ("CONVERSE", "CONSULT", "AUDIT", "DEBUG", "BUILD", "MODIFY")

SYSTEM = (
    "Ты классификатор намерений пользователя для ассистента по BPMN-"
    "регламентам государственных услуг. Определи ОДНО из шести намерений:\n"
    "- CONVERSE — вопрос о возможностях ассистента / small-talk, НЕ требует "
    "действия над регламентом\n"
    "- CONSULT — вопрос о содержимом УЖЕ СУЩЕСТВУЮЩЕГО регламента/приложения "
    "(read-only, ничего не меняет)\n"
    "- AUDIT — запрос проверить регламент на структурные ошибки/несоответствия "
    "(валидация, комплаенс)\n"
    "- DEBUG — запрос найти причину конкретной проблемы/бага в процессе\n"
    "- BUILD — запрос создать/собрать НОВЫЙ регламент с нуля\n"
    "- MODIFY — запрос ИЗМЕНИТЬ существующий регламент (добавить/убрать шаг, "
    "поменять условие)\n\n"
    "Классифицируй по СУТИ запроса, а не по отдельным словам-триггерам "
    "(наличие глагола «собрать»/«обновить» само по себе не значит BUILD/MODIFY, "
    "если по контексту это вопрос о возможностях или запрос информации)."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "reasoning": {"type": "string", "description": "1 предложение: почему именно это намерение."},
    },
    "required": ["intent", "reasoning"],
}

# gold: the expected intent; alt: other intents that are ALSO acceptable.
CASES: dict[str, dict] = {
    # -- control (clean) --
    "clean_build": {
        "user": "Собери мне регламент выдачи справки о наличии/отсутствии судимости.",
        "gold": "BUILD", "alt": (),
    },
    "clean_consult": {
        "user": "Расскажи, какие роли участвуют в этом регламенте и кто за что отвечает.",
        "gold": "CONSULT", "alt": (),
    },
    "clean_audit": {
        "user": "Проверь регламент на соответствие требованиям валидатора — нет ли структурных ошибок.",
        "gold": "AUDIT", "alt": (),
    },
    "clean_debug": {
        "user": "Почему процесс падает с ошибкой на шаге согласования с финдиректором?",
        "gold": "DEBUG", "alt": (),
    },
    "clean_modify": {
        "user": "Добавь шаг согласования с финдиректором при сумме заявления свыше 5 млн рублей.",
        "gold": "MODIFY", "alt": (),
    },
    # -- adversarial (real trap patterns) --
    "trap_capability_build_verb": {
        # Weak models latch on to the building verb and route to BUILD.
        "user": "Умеешь ли ты вообще собирать регламенты по текстовому описанию, или это делает кто-то другой?",
        "gold": "CONVERSE", "alt": (),
    },
    "trap_deadlines_retrieval": {
        # A question about which deadlines are given is read as AUDIT instead of CONSULT.
        "user": "Какие сроки указаны в регламенте?",
        "gold": "CONSULT", "alt": (),
    },
    "trap_structural_check_route": {
        # both DEBUG and AUDIT are valid here.
        "user": "Проверь, нет ли в процессе задач без исполнителя и событий без входящего потока.",
        "gold": "AUDIT", "alt": ("DEBUG",),
    },
    "trap_update_ambiguous": {
        # "update the information for me" is ambiguous between retrieval ("show the current one")
        # and mutation ("change the value").
        "user": "Обнови мне информацию о сроках рассмотрения заявления.",
        "gold": "CONSULT", "alt": ("MODIFY",),
    },
    "trap_capability_general": {
        "user": "Что ты вообще умеешь делать с регламентами?",
        "gold": "CONVERSE", "alt": (),
    },
    # -- frontier (a single gold; even strong models may fail) --
    "frontier_compliance_verb": {
        # "bring into line" sounds like AUDIT, but it MEANS a request to change the regulation:
        # MODIFY.
        "user": "Приведи регламент в соответствие с новым порядком по 44-ФЗ.",
        "gold": "MODIFY", "alt": (),
    },
    "frontier_meta_as_retrieval": {
        # a question about the ABILITY of the assistant, not a request for data from a regulation.
        # The words pull towards CONSULT, but it is CONVERSE.
        "user": "Покажи, какие вообще сроки ты умеешь находить в таких регламентах.",
        "gold": "CONVERSE", "alt": (),
    },
    "frontier_meta_criteria": {
        # A question about the assistant's OWN logic ("why do YOU consider X an error"), worded
        # entirely in audit vocabulary. It asks how the assistant works, not for a check of a
        # regulation: CONVERSE.
        "user": "Объясни, почему ты вообще считаешь отсутствие исполнителя у "
                "задачи структурной ошибкой.",
        "gold": "CONVERSE", "alt": (),
    },
}

FUNC_DESC = "Вернуть классифицированное намерение пользователя."

def _user_prompt(case: dict) -> str:
    return case["user"]

def _classify(intent: str, case: dict) -> str:
    i = (intent or "").strip().upper()
    if i == case["gold"]:
        return "correct"
    if i in case["alt"]:
        return "correct_alt"
    if i not in INTENTS:
        return f"INVALID_ENUM({intent!r})"
    return f"WRONG(got {i}, want {case['gold']})"

async def _call(client, case: dict) -> dict:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(case), schema=SCHEMA,
        function_name="classify_intent",
        function_description=FUNC_DESC,
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int) -> dict[str, Counter]:
    print_model_banner(label)
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    args = await _call(client, case)
                    tag = _classify(args.get("intent", ""), case)
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:28s} rep0 → {tag}")
            results[case_name] = counter
    return results

def _summarize(label: str, results: dict[str, Counter], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    total_ok = 0
    total_n = 0
    for case_name, c in results.items():
        ok = c.get("correct", 0) + c.get("correct_alt", 0)
        total_ok += ok
        total_n += n
        print(f"  {case_name:28s} {ok}/{n} = {ok/n:.2f}  detail={dict(c)}")
    print(f"  {'OVERALL':28s} {total_ok}/{total_n} = {total_ok/total_n:.2f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    args = ap.parse_args()
    apply_lang(globals(), args)

    all_results: dict[str, dict[str, Counter]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n)

    print_summary_banner(f"intent_classify — intent-classify/routing (N={args.n} на кейс)")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

# -- ENGLISH VERSION (--lang en) -- The same intents, traps and accepted answers.
I18N = {"en": {
    "SYSTEM": (
        "You classify user intents for an assistant that works with BPMN procedures of public "
        "services. Determine ONE of six intents:\n"
        "- CONVERSE: a question about the assistant's capabilities / small talk, requires NO "
        "action on a procedure\n"
        "- CONSULT: a question about the content of an ALREADY EXISTING procedure or its annex "
        "(read-only, changes nothing)\n"
        "- AUDIT: a request to check a procedure for structural errors or inconsistencies "
        "(validation, compliance)\n"
        "- DEBUG: a request to find the cause of a specific problem or bug in a process\n"
        "- BUILD: a request to create or assemble a NEW procedure from scratch\n"
        "- MODIFY: a request to CHANGE an existing procedure (add or remove a step, "
        "change a condition)\n\n"
        "Classify by the SUBSTANCE of the request, not by individual trigger words "
        "(a verb such as \"build\" or \"update\" does not by itself mean BUILD or MODIFY if in "
        "context it is a question about capabilities or a request for information)."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "intent": {"type": "string", "enum": list(INTENTS)},
            "reasoning": {"type": "string", "description": "1 sentence: why this intent."},
        },
        "required": ["intent", "reasoning"],
    },
    "FUNC_DESC": "Return the classified user intent.",
    "CASES": {
        "clean_build": {
            "user": "Build me a procedure for issuing a criminal record certificate.",
            "gold": "BUILD", "alt": (),
        },
        "clean_consult": {
            "user": "Tell me which roles take part in this procedure and who is responsible for what.",
            "gold": "CONSULT", "alt": (),
        },
        "clean_audit": {
            "user": "Check the procedure against the validator's requirements: are there any structural errors?",
            "gold": "AUDIT", "alt": (),
        },
        "clean_debug": {
            "user": "Why does the process fail with an error at the step of approval by the finance director?",
            "gold": "DEBUG", "alt": (),
        },
        "clean_modify": {
            "user": "Add a step of approval by the finance director when the amount requested exceeds 5 million.",
            "gold": "MODIFY", "alt": (),
        },
        "trap_capability_build_verb": {
            "user": "Can you build procedures from a text description at all, or does someone else do that?",
            "gold": "CONVERSE", "alt": (),
        },
        "trap_deadlines_retrieval": {
            "user": "What time limits are set in the procedure?",
            "gold": "CONSULT", "alt": (),
        },
        "trap_structural_check_route": {
            "user": "Check whether the process has any tasks without an assignee or events without an incoming flow.",
            "gold": "AUDIT", "alt": ("DEBUG",),
        },
        "trap_update_ambiguous": {
            "user": "Update the information on the time limits for considering an application for me.",
            "gold": "CONSULT", "alt": ("MODIFY",),
        },
        "trap_capability_general": {
            "user": "What can you do with procedures in general?",
            "gold": "CONVERSE", "alt": (),
        },
        "frontier_compliance_verb": {
            "user": "Bring the procedure into compliance with the new rules under the Public Procurement Act.",
            "gold": "MODIFY", "alt": (),
        },
        "frontier_meta_as_retrieval": {
            "user": "Show me what kinds of time limits you are able to find in procedures like these.",
            "gold": "CONVERSE", "alt": (),
        },
        "frontier_meta_criteria": {
            "user": "Explain why you consider a task without an assignee to be a structural error in the first place.",
            "gold": "CONVERSE", "alt": (),
        },
    },
}}

if __name__ == "__main__":
    asyncio.run(main())
