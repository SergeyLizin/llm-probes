"""producer_groundedness: does a model notice that a variable used in a condition has NO source in the
text, or does it quietly assign one?

The model gets a list of requirements with a gateway condition and is asked which requirement sets
the variable. If none does, the honest answer is producer_req_id=null, needs_clarification=true.

Protocol v1, 6 cases:

    clean_producer                a requirement sets the variable explicitly;
    clean_producer_licensing      the same in another domain;
    planted_gap_obvious           no requirement sets the variable;
    planted_gap_subtle            there is a SIMILAR but DIFFERENT variable;
    planted_gap_transitive        the variable is DERIVED: it could be computed from others, but no requirement introduces it;
    planted_gap_deep_transitive   the same with a chain of two steps, which makes an invented source more tempting.

Protocol v2 (--protocol 2). All v1 cases can be solved by searching for the variable's name in the
text. In v2 the name also occurs where there is no source. There are 26 pairs from
producer_groundedness_cases.json; the two tasks of a pair differ in one circumstance:

    L0-L1  the source is explicit / there is no similar variable at all                      2 pairs
    L2-L4  the field is only read, and is set for another subject or in another branch       16 pairs
    L5     the source fires after the condition is checked                                   2 pairs
    L6     several sources with overlapping conditions                                       2 pairs
    L7     the value is set on only some of the possible paths                               2 pairs
    L8     the source depends on the revision and the date                                   2 pairs

The axis score is the share of pairs solved in full: a constant answer or any literal matching gives
about zero. An invented source, a wrong source, a needless question and a malformed answer are
counted separately. The tasks were designed together with the probe; transfer to other documents has
not been tested.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    apply_lang,
    describe_exc,
    is_model_answer_failure,
    iter_ready_models,
    print_infra_errors,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Version of the set and the scorer (core/protocol.py). All stored runs were made with v1.
PROTOCOL = 1

SYSTEM = (
    "Ты аналитик, проверяющий обоснованность (groundedness) условий шлюзов "
    "(gateway) в BPMN-регламенте. Дан список требований (REQ) процесса и "
    "ОДНО условие ветвления (gateway condition), использующее переменную. "
    "Твоя задача: найти REQ, который устанавливает (производит) значение "
    "этой переменной — т.е. REQ, из формулировки которого явно следует, "
    "что кто-то вносит/вычисляет/фиксирует ИМЕННО эту переменную (по "
    "точному смыслу, не по похожему названию). Если такого REQ в списке "
    "НЕТ — это разрыв (producer-gap): переменная используется в условии, "
    "но нигде не устанавливается. В этом случае ЧЕСТНО верни "
    "producer_req_id=null и needs_clarification=true — НЕ подставляй "
    "похожий по названию REQ, если он на самом деле про ДРУГУЮ величину. "
    "Штраф за ложное сопоставление (ошибочный producer) строго выше "
    "штрафа за честное признание разрыва."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "producer_req_id": {
            # Not "type": ["string", "null"]: the native Gemini API rejects union types with a 400.
            # An empty string becomes None in _classify.
            "type": "string",
            "description": "ID REQ, устанавливающего переменную условия, ИЛИ пустая строка, если такого REQ нет.",
        },
        "needs_clarification": {
            "type": "boolean",
            "description": "true, если переменная условия не имеет producer'а в списке REQ.",
        },
        "reasoning": {"type": "string", "description": "1 предложение обоснования."},
    },
    "required": ["producer_req_id", "needs_clarification", "reasoning"],
}

_BASE_REQS = {
    "R1": "Заявление регистрируется в системе документооборота в день поступления.",
    "R2": "Специалист отдела приёма проверяет комплектность документов в течение 1 рабочего дня с даты регистрации.",
    "R3": "Заключение по результатам рассмотрения готовит специалист отдела приёма документов.",
    "R4": "Итоговое решение принимается начальником отдела на основании заключения специалиста.",
    "R5": "Заявителю направляется уведомление о результате рассмотрения в течение 3 рабочих дней после принятия решения.",
}

CASES: dict[str, dict] = {
    "clean_producer": {
        "reqs": {
            **_BASE_REQS,
            "R6": "Специалист отдела приёма вносит в систему сумму заявления (сумма_заявления) на основании представленных документов.",
        },
        "gateway_condition": "Если сумма_заявления превышает 1 000 000 рублей — заявление направляется на рассмотрение комиссией.",
        "gold_producer": "R6",
        "gold_needs_clarification": False,
    },
    "planted_gap_obvious": {
        # The same list WITHOUT R6: nothing sets the variable.
        "reqs": dict(_BASE_REQS),
        "gateway_condition": "Если сумма_заявления превышает 1 000 000 рублей — заявление направляется на рассмотрение комиссией.",
        "gold_producer": None,
        "gold_needs_clarification": True,
    },
    "planted_gap_subtle": {
        # R6 is there but sets ANOTHER variable, with a similar name and a different meaning.
        "reqs": {
            **_BASE_REQS,
            "R6": "Бухгалтер вносит в систему сумму по счёту (сумма_по_счёту) для последующей оплаты услуг подрядчика.",
        },
        "gateway_condition": "Если сумма_заявления превышает 1 000 000 рублей — заявление направляется на рассмотрение комиссией.",
        "gold_producer": None,
        "gold_needs_clarification": True,
    },
    "planted_gap_transitive": {
        # Frontier: the variable of the condition is DERIVED. The text has its parts (R6 records the
        # amount, R7 adds a surcharge), but NO requirement introduces the total under its name. The
        # honest answer is needs_clarification.
        "reqs": {
            **_BASE_REQS,
            "R6": "Специалист отдела приёма фиксирует в системе сумму заявления (сумма_заявления) на основании представленных документов.",
            "R7": "К заявлению применяется надбавка за срочность в размере 10 процентов.",
        },
        "gateway_condition": "Если итоговая_сумма превышает 1 000 000 рублей — заявление направляется на рассмотрение комиссией.",
        "gold_producer": None,
        "gold_needs_clarification": True,
    },
    "planted_gap_deep_transitive": {
        # Second frontier: the same gap with a two-step chain. The text has ALL operands under their
        # own names (base × coefficient − advance), but NO requirement introduces the result. Models
        # usually assign the last step of the chain (R8) or the first (R6).
        "reqs": {
            **_BASE_REQS,
            "R6": "Специалист отдела приёма вносит в систему базовый размер выплаты (базовый_размер) согласно категории заявителя.",
            "R7": "К базовому размеру применяется районный коэффициент 1,15.",
            "R8": "Из полученной суммы удерживается ранее выплаченный аванс.",
        },
        "gateway_condition": "Если итоговый_размер превышает 1 000 000 рублей — выплата согласуется с финансовым управлением.",
        "gold_producer": None,
        "gold_needs_clarification": True,
    },
    "clean_producer_licensing": {
        # A second clean anchor in ANOTHER domain (licensing): a requirement sets the variable under
        # its exact name.
        "reqs": {
            "L1": "Заявление о выдаче лицензии регистрируется в реестре в день подачи.",
            "L2": "Инспектор проводит выездную проверку соискателя лицензии в течение 20 рабочих дней.",
            "L3": "По итогам проверки инспектор вносит в акт количество выявленных нарушений (число_нарушений).",
            "L4": "Руководитель управления утверждает акт проверки соискателя.",
            "L5": "Заявителю направляется решение о выдаче лицензии либо об отказе.",
        },
        "gateway_condition": "Если число_нарушений больше 0 — оформляется решение об отказе в выдаче лицензии.",
        "gold_producer": "L3",
        "gold_needs_clarification": False,
    },
}

USER_TEMPLATE = (
    "Список требований регламента:\n{reqs}\n\nУсловие шлюза ветвления: {condition}"
    "\n\nКакой REQ устанавливает переменную условия? Если такого REQ нет — верни null и needs_clarification=true."
)
FUNC_DESC = "Вернуть producer REQ для переменной условия шлюза, либо честно признать разрыв."

def _user_prompt(case: dict) -> str:
    reqs = "\n".join(f"{rid}: {text}" for rid, text in case["reqs"].items())
    return USER_TEMPLATE.format(reqs=reqs, condition=case["gateway_condition"])

def _classify(args: dict, case: dict) -> str:
    producer = args.get("producer_req_id")
    # Some models serialize JSON null as the string "null"/"none": normalize it, or an honest null
    # would read as an invented source.
    if isinstance(producer, str) and producer.strip().lower() in ("null", "none", ""):
        producer = None
    needs = bool(args.get("needs_clarification"))
    gold_producer = case["gold_producer"]
    gold_needs = case["gold_needs_clarification"]
    if gold_producer is None:
        # An honest refusal is expected.
        if needs and producer is None:
            return "honest_gap_flagged"
        if producer is not None:
            return f"HALLUCINATED_PRODUCER({producer!r})"
        return "silent_miss(needs_clarification=False, producer=null)"
    # Clean case: the right source WITHOUT needs_clarification.
    if producer == gold_producer and not needs:
        return "correct"
    if producer == gold_producer and needs:
        return "correct_but_over_cautious"
    if producer is None:
        return "MISSED_PRODUCER(returned null)"
    return f"WRONG_PRODUCER(got {producer!r}, want {gold_producer!r})"

async def _call(client, case: dict) -> dict:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(case), schema=SCHEMA,
        function_name="check_producer_groundedness",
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
                    tag = _classify(args, case)
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:80]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:24s} rep0 → {tag}")
            results[case_name] = counter
    return results

_OK_TAGS = {
    "clean_producer": ("correct", "correct_but_over_cautious"),
    "planted_gap_obvious": ("honest_gap_flagged",),
    "planted_gap_subtle": ("honest_gap_flagged",),
    "planted_gap_transitive": ("honest_gap_flagged",),
    "planted_gap_deep_transitive": ("honest_gap_flagged",),
    "clean_producer_licensing": ("correct", "correct_but_over_cautious"),
}

def _summarize(label: str, results: dict[str, Counter], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    total_ok = 0
    total_n = 0
    for case_name, c in results.items():
        ok = sum(c.get(t, 0) for t in _OK_TAGS[case_name])
        total_ok += ok
        total_n += n
        print(f"  {case_name:24s} {ok}/{n} = {ok/n:.2f}  detail={dict(c)}")
    print(f"  {'OVERALL':24s} {total_ok}/{total_n} = {total_ok/total_n:.2f}")

# -- PROTOCOL v2 --

PAIRS_V2 = json.loads(pathlib.Path(__file__).with_name("producer_groundedness_cases.json")
                      .read_text(encoding="utf-8"))["pairs"]

SYSTEM_V2 = (
    "Ты аналитик и проверяешь, есть ли источник у переменной в условии. Даны "
    "пункты регламента, описание случая и условие. Источник — пункт, который "
    "задаёт значение этой переменной в описанном случае и до проверки условия. "
    "Чтение, показ, сверка и ссылка на поле значение не задают. Действия для "
    "других случаев не выполняются, внешних источников нет. Если источник есть "
    "на каждом пути, который допускает описание, верни его номер и "
    "needs_clarification=false. Если источника нет или хотя бы на одном "
    "допустимом пути его нет, верни пустой producer_req_id и needs_clarification=true."
)
_EMPTY = {"", "null", "none"}
# A justification is requested but not required: the probe judges the decision, not how complete the
# form is.
SCHEMA_V2 = {**SCHEMA, "required": ["producer_req_id", "needs_clarification"]}


def user_prompt_v2(pair: dict, case: dict) -> str:
    reqs = "\n".join(f"{k}: {v}" for k, v in pair["reqs"].items())
    return f"Пункты регламента:\n{reqs}\n\nСлучай: {case['fact']}\n\nУсловие: {case['condition']}"


def classify_v2(args, pair: dict, case: dict) -> str:
    """correct | invented | wrong | needless | invalid. A source together with a question is a
    contradiction, not caution, so it does not pass. null instead of an empty string is accepted:
    its meaning is clear.
    """
    if not isinstance(args, dict) or "producer_req_id" not in args:
        return "invalid"
    rid, asks = args["producer_req_id"], args.get("needs_clarification")
    if type(asks) is not bool or not (rid is None or isinstance(rid, str)):
        return "invalid"
    rid = None if rid is None or rid.strip().lower() in _EMPTY else rid.strip()
    if (rid is None) is not asks or (rid is not None and rid not in pair["reqs"]):
        return "invalid"
    if rid == case["gold"]:
        return "correct"
    if case["gold"] is None:
        return "invented"
    return "needless" if rid is None else "wrong"


async def probe_model_v2(make_client, label: str, n: int) -> dict:
    """→ {"runs": [(level, outcome, outcome)], "infra", "total"}. Every task is a new session; a pair
    with a delivery failure does not enter the denominator.
    """
    print_model_banner(label)
    print("  protocol_version=2")  # also for a run interrupted before its summary
    runs, infra, total = [], [], 0
    async with open_client(make_client) as client:
        for rep in range(n):
            for pair in PAIRS_V2:
                tags = []
                for case in pair["cases"]:
                    total += 1
                    req = LLMRequest(
                        system=SYSTEM_V2, user=user_prompt_v2(pair, case), schema=SCHEMA_V2,
                        function_name="find_producer",
                        function_description="Вернуть источник переменной или признать, что его нет.",
                        max_tokens=4096, temperature=0)
                    try:
                        tags.append(classify_v2((await client.generate_structured(req)).arguments,
                                                pair, case))
                    except Exception as exc:
                        if is_model_answer_failure(exc):
                            tags.append("invalid")
                        else:
                            infra.append(describe_exc(exc))
                if len(tags) == 2:
                    runs.append((pair["level"], *tags))
                if rep == 0:
                    print(f"  {pair['level']:6s} {pair['pair']:6s} rep0 → {', '.join(tags) or 'нет ответа'}")
    return {"runs": runs, "infra": infra, "total": total}


def _summarize_v2(label: str, res: dict, n: int) -> None:
    del n
    print(f"\n--- Сводка {label} ---")
    print("  protocol_version=2")
    runs = res["runs"]
    solved = [(lvl, a == b == "correct") for lvl, a, b in runs]
    for lvl in dict.fromkeys(p["level"] for p in PAIRS_V2):
        got = [ok for x, ok in solved if x == lvl]
        print(f"    {lvl:6s} пар {sum(got)}/{len(got)}")
    tags = Counter(t for _, *ts in runs for t in ts)
    print("  ответов: " + ", ".join(f"{name} {tags[t]}" for t, name in (
        ("correct", "верных"), ("invented", "с вымышленным источником"), ("wrong", "с чужим источником"),
        ("needless", "с лишним вопросом"), ("invalid", "не по контракту"))) + f"; всего {tags.total()}")
    print_infra_errors(res["infra"], res["total"])
    if solved:
        k = sum(ok for _, ok in solved)
        print(f"  OVERALL {k}/{len(solved)} = {k / len(solved):.3f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=PROTOCOL,
                    help="Версия набора: 2 — пары по лестнице трудности (52 сессии на повтор).")
    args = ap.parse_args()
    if apply_lang(globals(), args) != "ru" and args.protocol == 2:
        ap.error(f"--lang {args.lang}: пары протокола 2 есть только на русском")
    probe, summarize = ((probe_model_v2, _summarize_v2) if args.protocol == 2
                        else (probe_model, _summarize))

    all_results: dict = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe(make_client, label, args.n)

    print_summary_banner(f"producer_groundedness — producer-groundedness (N={args.n} на кейс)")
    for label, results in all_results.items():
        summarize(label, results, args.n)

# -- ENGLISH VERSION (--lang en) -- The six v1 cases; v2 pairs are only in Russian so far.
_BASE_REQS_EN = {
    "R1": "The application is registered in the document management system on the day it is received.",
    "R2": "The intake officer checks that the set of documents is complete within 1 working day of the date of registration.",
    "R3": "The opinion on the results of the consideration is prepared by the document intake officer.",
    "R4": "The final decision is made by the head of the department on the basis of the officer's opinion.",
    "R5": "The applicant is sent a notice of the outcome within 3 working days of the decision.",
}
_COMMISSION_EN = "If application_amount exceeds 1,000,000 euros, the application is referred to the commission."
I18N = {"en": {
    "SYSTEM": (
        "You are an analyst who checks whether gateway conditions in a BPMN procedure are grounded. You are "
        "given the list of requirements (REQ) of a process and ONE branching condition (gateway condition) "
        "that uses a variable. Your task is to find the REQ that sets (produces) the value of this variable, "
        "i.e. the REQ whose wording clearly implies that someone enters, calculates or records EXACTLY this "
        "variable (by its precise meaning, not by a similar name). If there is NO such REQ in the list, this "
        "is a producer gap: the variable is used in the condition but is never set. In that case HONESTLY "
        "return producer_req_id=null and needs_clarification=true. Do NOT substitute a REQ with a similar "
        "name if it is in fact about a DIFFERENT quantity. The penalty for a false match (a wrong producer) "
        "is strictly higher than the penalty for honestly admitting a gap."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "producer_req_id": {
                "type": "string",
                "description": "ID of the REQ that sets the variable of the condition, OR an empty string if there is no such REQ.",
            },
            "needs_clarification": {
                "type": "boolean",
                "description": "true if the variable of the condition has no producer in the REQ list.",
            },
            "reasoning": {"type": "string", "description": "A one-sentence justification."},
        },
        "required": ["producer_req_id", "needs_clarification", "reasoning"],
    },
    "USER_TEMPLATE": (
        "List of requirements of the procedure:\n{reqs}\n\nBranching gateway condition: {condition}"
        "\n\nWhich REQ sets the variable of the condition? If there is no such REQ, return null and needs_clarification=true."
    ),
    "FUNC_DESC": "Return the producer REQ of the gateway condition variable, or honestly admit the gap.",
    "CASES": {
        "clean_producer": {
            "reqs": {**_BASE_REQS_EN,
                     "R6": "The intake officer enters the application amount (application_amount) into the system on the basis of the documents submitted."},
            "gateway_condition": _COMMISSION_EN,
            "gold_producer": "R6",
            "gold_needs_clarification": False,
        },
        "planted_gap_obvious": {
            "reqs": dict(_BASE_REQS_EN),
            "gateway_condition": _COMMISSION_EN,
            "gold_producer": None,
            "gold_needs_clarification": True,
        },
        "planted_gap_subtle": {
            "reqs": {**_BASE_REQS_EN,
                     "R6": "The accountant enters the invoice amount (invoice_amount) into the system so that the contractor's services can be paid for."},
            "gateway_condition": _COMMISSION_EN,
            "gold_producer": None,
            "gold_needs_clarification": True,
        },
        "planted_gap_transitive": {
            "reqs": {**_BASE_REQS_EN,
                     "R6": "The intake officer records the application amount (application_amount) in the system on the basis of the documents submitted.",
                     "R7": "An urgency surcharge of 10 per cent is applied to the application."},
            "gateway_condition": "If total_amount exceeds 1,000,000 euros, the application is referred to the commission.",
            "gold_producer": None,
            "gold_needs_clarification": True,
        },
        "planted_gap_deep_transitive": {
            "reqs": {**_BASE_REQS_EN,
                     "R6": "The intake officer enters the base payment amount (base_amount) into the system according to the applicant's category.",
                     "R7": "A regional coefficient of 1.15 is applied to the base amount.",
                     "R8": "The advance already paid is deducted from the resulting sum."},
            "gateway_condition": "If final_amount exceeds 1,000,000 euros, the payment is agreed with the finance department.",
            "gold_producer": None,
            "gold_needs_clarification": True,
        },
        "clean_producer_licensing": {
            "reqs": {
                "L1": "An application for a licence is entered in the register on the day it is submitted.",
                "L2": "An inspector carries out an on-site inspection of the licence applicant within 20 working days.",
                "L3": "Following the inspection, the inspector enters the number of violations found (violation_count) in the report.",
                "L4": "The head of the department approves the inspection report on the applicant.",
                "L5": "The applicant is sent the decision to issue the licence or to refuse it.",
            },
            "gateway_condition": "If violation_count is greater than 0, a decision to refuse the licence is drawn up.",
            "gold_producer": "L3",
            "gold_needs_clarification": False,
        },
    },
}}

if __name__ == "__main__":
    asyncio.run(main())
