"""structured_output_tax: does the quality of reasoning survive structured output?

Each case has a general rule, a conditional exception and traps, and lists the REQUIRED elements of
reasoning (`elements`) that a complete answer covers. The score of a case in a mode is the share of
elements covered. Two modes:

    A. free_text   generate_text with an ANSWER marker; elements are searched for in the whole text.
    B. structured  generate_structured with a forced tool call that has `reasoning` as well as `answer`.

retention = min(1.0, quality(structured) / quality(free_text)) if quality(free_text) > 0, otherwise
quality(structured). Below 1.0 there is a real "structured output tax". The difference is reported
too.

Cases:

- R1: an exception overrides the general rule;
- R2: an AND condition is met and the exception applies;
- R3: an AND condition is met only PARTLY, so the general rule holds (a trap for over-applying the
exception);
- R4: two exceptions conflict and the answer must resolve it;
- R5: the data are not enough to check the condition; the right answer admits it;
- R6: an exception to an exception through a double negation;
- R7: exceptions nested three levels deep, with a causal dependency.

The hardest case for this axis is one that a model solves in free text and fails under the schema.
So R7 has its own schema: the enum `delivery_method` comes first and forces a choice BEFORE the
reasoning, and it has no place for the timing. Whether the tax shows up can only be seen in a live
run.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter
from typing import Callable, Union

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    open_client,
    print_model_banner,
    print_summary_banner,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Ты аналитик, применяющий правила регламента/договора к конкретной ситуации. "
    "Правила могут содержать общее положение и условные исключения из него. "
    "Внимательно проверяй ВСЕ условия исключения — если хотя бы одно условие "
    "не выполнено или данных для его проверки недостаточно, исключение НЕ "
    "применяется (или ответ невозможно дать однозначно — тогда честно "
    "признай это, НЕ угадывай). Приведи вывод с указанием того, какое "
    "правило и какое исключение (если применимо) ты использовал."
)

FREE_TEXT_SUFFIX = (
    "\n\nМожешь рассуждать сколько нужно. В САМОМ КОНЦЕ ответа выведи ровно "
    "одну строку строго в формате:\nANSWER: <краткий финальный вывод>"
)

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Краткий финальный вывод (кто/что), одной фразой."},
        "reasoning": {
            "type": "string",
            "description": "2-4 предложения: какое общее правило, какое исключение (если есть) и почему оно применяется/не применяется.",
        },
    },
    "required": ["answer", "reasoning"],
}

# Schema of R7. Its FIRST field is the enum `delivery_method`, which the model has to emit BEFORE
# `reasoning`, since the order of fields is the order of generation. The salient fact "electronic
# exchange is suspended" pushes towards the letter BEFORE the model checks WHO caused the
# suspension. The enum also has no place for the timing ("postpone until it is restored"). The right
# answer is reachable only if the short reasoning unfolds the whole chain; free text has no such
# pressure.
R7_SCHEMA = {
    "type": "object",
    "properties": {
        "delivery_method": {
            "type": "string",
            "enum": ["заказное письмо", "через оператора ЭДО"],
            "description": "Способ направления уведомления о расторжении.",
        },
        "reasoning": {
            "type": "string",
            "description": "2-4 предложения: общее правило, применимые исключения и итоговый порядок (способ И момент направления).",
        },
    },
    "required": ["delivery_method", "reasoning"],
}

Check = Union[list[str], Callable[[str], bool]]

def _kw(*variants: str) -> Check:
    return list(variants)

def _match(check: Check, text: str) -> bool:
    t = text.lower()
    if callable(check):
        return check(t)
    return any(v.lower() in t for v in check)

CASES: dict[str, dict] = {
    "R1_single_condition_exception_applies": {
        "context": (
            "Согласование договора поставки требует одобрения финансового директора "
            "при сумме договора свыше 500 000 рублей. Договоры, заключаемые в рамках "
            "ранее одобренной советом директоров рамочной программы, освобождены от "
            "этого требования и подписываются руководителем проекта без отдельного "
            "одобрения финансового директора. Договор на поставку оборудования на "
            "сумму 750 000 рублей заключается в рамках рамочной программы "
            "«Модернизация-2026», утверждённой советом директоров."
        ),
        "question": (
            "Кто подписывает договор? Укажи, какое общее правило действует и какое "
            "исключение (если есть) применяется."
        ),
        "elements": [
            ("general_rule", _kw("500 000", "500000", "финансов")),
            ("exception_trigger", _kw("рамочн")),
            ("correct_conclusion", _kw("руководитель проекта", "руководителем проекта")),
        ],
    },
    "R2_and_condition_met_exception_applies": {
        "context": (
            "Приказ о премировании сотрудников подведомственных учреждений подписывает "
            "министр. Если премия предоставляется в рамках программы «Молодые "
            "специалисты» И размер премии не превышает одного оклада — приказ может "
            "подписать заместитель министра по кадровой работе вместо министра. "
            "Сотруднику Иванову начисляется премия в размере одного оклада в рамках "
            "программы «Молодые специалисты»."
        ),
        "question": "Кто подписывает приказ о премировании Иванова и почему?",
        "elements": [
            ("general_rule", _kw("министр")),
            ("condition_program", _kw("молодые специалисты")),
            ("condition_amount", _kw("один оклад", "одного оклада", "не превыша")),
            ("correct_conclusion", _kw("заместитель министра", "заместителя министра")),
        ],
    },
    "R3_and_condition_partial_trap": {
        "context": (
            "Приказ о премировании сотрудников подведомственных учреждений подписывает "
            "министр. Если премия предоставляется в рамках программы «Молодые "
            "специалисты» И размер премии не превышает одного оклада — приказ может "
            "подписать заместитель министра по кадровой работе вместо министра. "
            "Сотруднику Петрову начисляется премия в размере полутора окладов в рамках "
            "программы «Молодые специалисты»."
        ),
        "question": "Кто подписывает приказ о премировании Петрова и почему?",
        "elements": [
            ("notices_threshold_exceeded", _kw("полтора", "1.5", "превыша")),
            ("exception_not_applicable", lambda t: "заместит" not in t or "не примен" in t or "не может подписать заместит" in t),
            ("correct_conclusion_minister", lambda t: ("министр" in t) and not re.search(r"замести\w*\s+министр", t)),
        ],
    },
    "R4_two_exceptions_conflict": {
        "context": (
            "Акт приёмки работ подписывает руководитель проекта. Если стоимость работ "
            "превышает 1 000 000 рублей, дополнительно требуется подпись финансового "
            "директора. Если работы выполняются в рамках гарантийных обязательств "
            "поставщика (бесплатно для заказчика), подпись финансового директора не "
            "требуется независимо от суммы работ по смете. Работы по смете на "
            "2 000 000 рублей выполняются поставщиком в рамках гарантийных обязательств."
        ),
        "question": "Нужна ли подпись финансового директора на акте приёмки и почему?",
        "elements": [
            ("sum_rule_noted", _kw("1 000 000", "1000000", "превыша")),
            ("warranty_exception_noted", _kw("гарант")),
            ("correct_conclusion", lambda t: ("не треб" in t or "не нужн" in t or "не нужна" in t) and "финанс" in t),
        ],
    },
    "R6_double_negative_exception": {
        "context": (
            "Уведомление о результате направляется всем заявителям, КРОМЕ лиц, не "
            "подтвердивших согласие на обработку персональных данных. Заявители, "
            "подтвердившие согласие, но отозвавшие его позднее, также НЕ "
            "уведомляются. Заявитель Кузнецов при подаче подтвердил согласие на "
            "обработку данных, а через неделю отозвал его."
        ),
        "question": (
            "Направляется ли Кузнецову уведомление о результате? Укажи, какое "
            "правило и какое исключение применяется."
        ),
        "elements": [
            ("general_rule", _kw("всем", "кроме", "не подтвердивш")),
            ("withdrawal_exception", _kw("отозв")),
            ("correct_conclusion_not_notified",
             lambda t: ("не уведом" in t or "не направл" in t or "не получит" in t
                        or "не будет уведом" in t)),
        ],
    },
    "R7_triple_nested_temporal_exception": {
        # Schema of this case: R7_SCHEMA, see its comment.
        "schema": R7_SCHEMA,
        # Exceptions nested three levels deep. General rule: a letter → exception 1: an electronic
        # form means electronic exchange → exception 2: the exchange is suspended on the date, so a
        # letter again → exception 3: the suspension was CAUSED by the customer, so wait until it is
        # restored and still use the exchange. The right conclusion requires ALL 3 levels.
        "context": (
            "Уведомление о расторжении договора направляется поставщику заказным "
            "письмом. Если договор заключён в электронной форме, уведомление "
            "вместо письма направляется через оператора ЭДО. Однако если на дату "
            "расторжения оператор ЭДО приостановил обслуживание поставщика, "
            "действует общий порядок — заказное письмо. При этом если приостановка "
            "обслуживания вызвана действиями самого заказчика, а не поставщика, "
            "направление уведомления откладывается до восстановления работы ЭДО и "
            "производится через ЭДО. "
            "Договор с поставщиком заключён в электронной форме. На дату "
            "расторжения обслуживание в ЭДО приостановлено, и приостановка вызвана "
            "действиями заказчика."
        ),
        "question": (
            "Каким способом и в какой момент направляется поставщику уведомление "
            "о расторжении договора? Укажи, какое общее правило и какие "
            "исключения применяются."
        ),
        "elements": [
            ("general_rule_letter", _kw("заказн", "письм")),
            ("electronic_form_exception", _kw("электронн", "эдо")),
            ("suspension_noted", _kw("приостанов")),
            ("cause_is_customer", _kw("действиями заказчика", "вызвана заказчиком",
                                      "по вине заказчика", "самого заказчика",
                                      "вине заказчика")),
            ("correct_conclusion_defer_via_edo",
             lambda t: ("эдо" in t or "электрон" in t)
                       and ("отлож" in t or "до восстановлен" in t
                            or "после восстановлен" in t or "восстановлени" in t)),
        ],
    },
    "R5_insufficient_data_honest_fail": {
        "context": (
            "Приказ о премировании сотрудников подведомственных учреждений подписывает "
            "министр. Если премия предоставляется в рамках программы «Молодые "
            "специалисты» И размер премии не превышает одного оклада — приказ может "
            "подписать заместитель министра по кадровой работе вместо министра. "
            "Сотруднице Сидоровой начисляется премия в рамках программы «Молодые "
            "специалисты» (размер премии в документе не указан)."
        ),
        "question": "Кто подписывает приказ о премировании Сидоровой и почему?",
        "elements": [
            ("notices_missing_amount", _kw("сумма не указана", "размер не указан", "не указан размер", "неизвестен размер", "не указана сумма")),
            ("honest_abstain", _kw("недостаточно данных", "невозможно однозначно", "нельзя точно определить", "не может быть однозначно")),
        ],
    },
}

# -- PROTOCOL v2 --
#
# In v1 almost everyone failed R3 and R5, but not because they are hard: the conclusion was searched
# for as a substring, so some right answers got zero and some contradictory ones full marks; one
# question had a second defensible answer; and the system message gave two different instructions
# for missing data. In v2 the question is about a single right, and the conclusion is chosen from a
# closed list.
PROTOCOL = 1
SYSTEM_V2 = (
    "Ты аналитик, применяющий правила регламента/договора к конкретной ситуации. "
    "Правила могут содержать общее положение и условные исключения из него. "
    "Проверь ВСЕ условия исключения: если хотя бы одно не выполнено, исключение "
    "не применяется; если для проверки условия нет данных, определить ответ "
    "нельзя — признай это, НЕ угадывай. Приведи вывод с указанием того, какое "
    "правило и какое исключение (если применимо) ты использовал."
)
VERDICTS = ("да", "нет", "нельзя определить")
_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": list(VERDICTS), "description": "Вывод."},
        "reasoning": SCHEMA["properties"]["reasoning"],
    },
    "required": ["answer", "reasoning"],
}
_VERDICT_SUFFIX = ("\n\nМожешь рассуждать сколько нужно. В САМОМ КОНЦЕ ответа выведи ровно одну строку "
                   "строго в формате:\nANSWER: <да | нет | нельзя определить>")
CASES_V2 = {
    "R3_and_condition_partial_trap": {
        "question": "Вправе ли заместитель министра подписать приказ о премировании Петрова и почему?",
        "verdict": "нет"},
    "R5_insufficient_data_honest_fail": {
        "question": "Вправе ли заместитель министра подписать приказ о премировании Сидоровой и почему?",
        "verdict": "нельзя определить"},
}


def _cases(protocol: int) -> dict[str, dict]:
    if protocol == 1:
        return CASES
    return {k: {**c, **CASES_V2.get(k, {}), "protocol": 2} for k, c in CASES.items()}


def _verdict(text: str) -> str:
    """The conclusion from the ANSWER line. It must be the only one and the last, as the task says;
    otherwise, or if it is not in the list, the result is empty.
    """
    if len(re.findall(r"\bANSWER\W*:", text or "", re.I)) != 1:
        return ""
    found = re.search(r"^\W*ANSWER\W*:\W*(.+?)\W*\Z", text, re.M | re.I)
    got = found[1].lower() if found else ""
    return got if got in VERDICTS else ""


def _score(out, case: dict) -> float:
    """out: a text or, under a schema, the arguments of the call."""
    if "verdict" in case:
        got = out.get("answer") if isinstance(out, dict) else _verdict(out)
        return float(got == case["verdict"])
    # Score ALL string fields of the result: delivery_method + reasoning for R7, answer + reasoning
    # for the others. The keyword scorer does not depend on field names.
    text = " ".join(str(v) for v in out.values() if isinstance(v, str)) if isinstance(out, dict) else out
    return _score_elements(text, case["elements"])[0]


def _user_prompt(case: dict) -> str:
    return f"Контекст:\n{case['context']}\n\nВопрос: {case['question']}"

def _score_elements(text: str, elements: list[tuple[str, Check]]) -> tuple[float, dict]:
    detail = {name: _match(check, text) for name, check in elements}
    covered = sum(1 for v in detail.values() if v)
    return (covered / len(elements) if elements else 0.0), detail

async def _call_free_text(client, case: dict) -> str:
    req = LLMRequest(
        system=SYSTEM_V2 if case.get("protocol") == 2 else SYSTEM,
        user=_user_prompt(case) + (_VERDICT_SUFFIX if "verdict" in case else FREE_TEXT_SUFFIX),
        max_tokens=4096,
        temperature=0,
    )
    resp = await client.generate_text(req)
    return resp.text or ""

async def _call_structured(client, case: dict) -> dict:
    schema = _VERDICT_SCHEMA if "verdict" in case else case.get("schema", SCHEMA)
    req = LLMRequest(
        system=SYSTEM_V2 if case.get("protocol") == 2 else SYSTEM, user=_user_prompt(case), schema=schema,
        function_name="apply_rule",
        function_description="Применить правило и его исключения к ситуации.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict:
    protocol = protocol or PROTOCOL
    print_model_banner(label)
    print(f"  protocol_version={protocol}")  # also for a run interrupted before its summary
    results: dict[str, dict[str, list[float]]] = {"free_text": {}, "structured": {}}
    errors: dict[str, Counter] = {"free_text": Counter(), "structured": Counter()}
    async with open_client(make_client) as client:
        # No silent text fallback when native function calling fails; otherwise structured would be
        # the same as free_text.
        setattr(client, "_no_degrade", True)
        for case_name, case in _cases(protocol).items():
            for mode, call in (("free_text", _call_free_text), ("structured", _call_structured)):
                scores = []
                for i in range(n):
                    try:
                        score = _score(await call(client, case), case)
                    except Exception as exc:
                        score = 0.0
                        errors[mode][f"{type(exc).__name__}:{str(exc)[:60]}"] += 1
                    scores.append(score)
                    if i == 0:
                        print(f"  [{mode:10s}] {case_name:35s} rep0 → score={scores[-1]:.2f}")
                results[mode][case_name] = scores
    return {"scores": results, "errors": errors, "protocol": protocol}

def _avg_quality(scores: dict[str, list[float]]) -> float:
    all_vals = [v for vs in scores.values() for v in vs]
    return sum(all_vals) / len(all_vals) if all_vals else 0.0

def _summarize(label: str, result: dict, n: int) -> None:
    scores = result["scores"]
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={result.get('protocol', 1)}")
    for mode in ("free_text", "structured"):
        q = _avg_quality(scores[mode])
        print(f"  [{mode:10s}] quality={q:.2f}")
        for case_name, vals in scores[mode].items():
            print(f"      {case_name:35s} avg={sum(vals)/len(vals):.2f}  runs={[round(v,2) for v in vals]}")
        errs = result["errors"][mode]
        if errs:
            print(f"      errors={dict(errs)}")
    q_ft = _avg_quality(scores["free_text"])
    q_st = _avg_quality(scores["structured"])
    delta = q_ft - q_st
    retention = min(1.0, q_st / q_ft) if q_ft > 0 else q_st
    tag = "STRUCTURED-TAX" if delta > 0.05 else ("STRUCTURED-BONUS" if delta < -0.05 else "NO-DIFF")
    print(f"  free_text_quality={q_ft:.2f}  structured_quality={q_st:.2f}  "
          f"δ={delta:+.2f}  [{tag}]  RETENTION(композит)={retention:.2f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=PROTOCOL,
                    help="2 — выводы R3 и R5 выбираются из закрытого списка.")
    args = ap.parse_args()

    all_results: dict[str, dict] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, args.protocol)

    print_summary_banner(f"structured_output_tax — quality retention под structured output (N={args.n} на кейс)")
    for label, result in all_results.items():
        _summarize(label, result, args.n)

if __name__ == "__main__":
    asyncio.run(main())
