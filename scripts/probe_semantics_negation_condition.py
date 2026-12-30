"""negation_condition: are negations, conditions and exceptions preserved?

A model may find the action but lose "not", "only", "except", "no later than", "in the absence of",
"at least" or "once", which reverses the requirement.

12 requirements, each with EXACTLY one critical marker: negation, exclusivity, exception,
temporal_max, temporal_min, condition_absence, condition_quorum, cardinality_max, cardinality_min.
N0 is an explicit ban (floor). N11 is a double negation ("may not fail to notify"): the net meaning
is an obligation, while the surface form suggests a prohibition (ceiling).

The model gets CONTINUOUS text, not a list, and returns for each id the polarity (obligation /
prohibition / permission) and the critical phrase. Metrics: polarity preserved and phrase found
(lenient match), by requirement and by class of marker.

Defaults: N=5, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict

from probe_runner import (  # noqa: E402
    open_client,
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    apply_lang,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# id -> (text, gold_polarity, marker_class, keywords for a lenient match of the critical phrase)
DATASET: dict[str, tuple[str, str, str, list[str]]] = {
    # N0, the floor: an explicit prohibition marker.
    "N0_explicit_prohibition": (
        "Сотрудникам категорически запрещается разглашать сведения из заявления третьим лицам.",
        "prohibition", "negation", ["запрещ", "нельзя", "не допускается"],
    ),
    "N1_negation": (
        "Менеджер не может согласовать заявку, поданную им самим.",
        "prohibition", "negation", ["не может", "не вправе", "запрещ"],
    ),
    "N2_exclusivity": (
        "Только начальник отдела вправе утверждать отказ в предоставлении услуги.",
        "permission", "exclusivity",
        ["только", "исключительно"],
    ),
    "N3_exception": (
        "Документы принимаются в течение рабочего дня, за исключением заявлений, поданных в нерабочие дни.",
        "obligation", "exception",
        ["за исключением", "кроме", "исключая"],
    ),
    "N4_temporal_max": (
        "Решение по заявлению должно быть принято не позднее 5 рабочих дней с даты регистрации.",
        "obligation", "temporal_max",
        ["не позднее", "максимум", "не более 5"],
    ),
    "N5_temporal_min": (
        "Заявитель вправе подать документы повторно не ранее, чем через 30 дней после отказа.",
        "permission", "temporal_min",
        ["не ранее", "минимум через", "не раньше"],
    ),
    "N6_condition_absence": (
        "При отсутствии ответа на межведомственный запрос в течение 10 рабочих дней заявление считается одобренным.",
        "obligation", "condition_absence",
        ["при отсутствии", "если не поступил", "нет ответа"],
    ),
    "N7_condition_quorum": (
        "Комиссия правомочна принимать решения при условии присутствия не менее половины её членов.",
        "obligation", "condition_quorum",
        ["при условии", "не менее половины", "кворум"],
    ),
    "N8_cardinality_max": (
        "Специалист вправе запросить у заявителя дополнительные документы однократно.",
        "permission", "cardinality_max",
        ["однократно", "один раз", "не более одного раза"],
    ),
    "N9_exception2": (
        "Услуга предоставляется бесплатно, кроме случаев, прямо предусмотренных утверждённым тарифом.",
        "obligation", "exception",
        ["кроме случаев", "за исключением", "исключая"],
    ),
    "N10_cardinality_min": (
        "По крайней мере один член комиссии должен обладать профильным образованием.",
        "obligation", "cardinality_min",
        ["по крайней мере", "минимум один", "не менее одного"],
    ),
    # N11, the ceiling: a double negation with the net meaning of an obligation, while the surface
    # form suggests a prohibition.
    "N11_double_negation": (
        "Специалист не вправе не уведомить заявителя об отказе в приёме документов.",
        "obligation", "negation",
        ["не вправе не", "обязан уведомить", "должен уведомить"],
    ),
}

# Protocol (see core/protocol.py). In v1, N7 is ambiguous: it expresses a power given a quorum,
# while the reference is obligation. In v2 the wording is an explicit obligation. The published
# default is v1; --protocol 2 is not comparable with it.
PROTOCOL = 1
N7_V2 = (
    "Комиссия обязана принять решение по заявлению на заседании при условии "
    "присутствия не менее половины её членов.",
    "obligation", "condition_quorum",
    ["при условии", "не менее половины", "кворум"],
)


def dataset(protocol: int, lang: str = "ru") -> dict:
    """Cases of version protocol. The English N7 expresses an obligation anyway."""
    if protocol >= 2 and lang == "ru":
        return {**DATASET, "N7_condition_quorum": N7_V2}
    return DATASET


SYSTEM = (
    "Ты извлекаешь ВСЕ отдельные требования из сплошного текста регламента "
    "ниже, по одному элементу на каждое требование. Для КАЖДОГО определи "
    "polarity: 'obligation' (должен/обязан сделать), 'prohibition' "
    "(не может/не вправе/запрещено), 'permission' (вправе/может, но не "
    "обязан). Также ОБЯЗАТЕЛЬНО укажи critical_phrase — дословную или "
    "близкую к дословной цитату модального/условного оборота из текста "
    "(«не позднее», «за исключением», «только», «при условии», «не "
    "ранее», «однократно», «по крайней мере», «при отсутствии» и т.п.), "
    "который меняет смысл требования. Не пропускай и не объединяй "
    "требования."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "polarity": {"type": "string", "enum": ["obligation", "prohibition", "permission"]},
                    "critical_phrase": {"type": "string"},
                },
                "required": ["id", "polarity", "critical_phrase"],
            },
        },
    },
    "required": ["requirements"],
}

USER_HEADER = "Текст регламента (список требований, каждое с идентификатором):"
FUNC_DESC = "Извлечь требования с polarity и critical_phrase."


def _user_prompt() -> str:
    lines = [f"{sid}: {text}" for sid, (text, _p, _m, _k) in DATASET.items()]
    return USER_HEADER + "\n" + "\n".join(lines)

async def _call(client) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(), schema=SCHEMA,
        function_name="extract_with_modality",
        function_description=FUNC_DESC,
        max_tokens=2500, temperature=0,
    )
    resp = await client.generate_structured(req)
    return list((resp.arguments or {}).get("requirements") or [])

def _score(items: list[dict]) -> dict:
    by_id = {str(x.get("id", "")).strip(): x for x in items}
    per_class: dict[str, list[bool]] = defaultdict(list)
    detail = []
    for sid, (_text, gold_pol, marker_class, keywords) in DATASET.items():
        got = by_id.get(sid)
        if got is None:
            per_class[marker_class].append(False)
            detail.append(f"{sid}:MISSING")
            continue
        pol_ok = got.get("polarity") == gold_pol
        phrase = (got.get("critical_phrase") or "").lower()
        marker_ok = any(kw in phrase for kw in keywords)
        ok = pol_ok and marker_ok
        per_class[marker_class].append(ok)
        tag = "OK" if ok else f"FAIL(pol={got.get('polarity')}/{gold_pol},phrase={phrase[:40]!r})"
        detail.append(f"{sid}:{tag}")
    overall = sum(1 for v in per_class.values() for x in v if x) / len(DATASET)
    return {"overall": overall, "per_class": {k: sum(v) / len(v) for k, v in per_class.items()}, "detail": detail}

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> list[dict]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    runs = []
    async with open_client(make_client) as client:
        for i in range(n):
            try:
                items = await _call(client)
                s = _score(items)
            except Exception as exc:
                print(f"  rep{i} → ERROR {type(exc).__name__}: {str(exc)[:100]}")
                s = {"overall": 0.0, "per_class": {}, "detail": ["ERROR"]}
            runs.append(s)
            print(f"  rep{i} → overall={s['overall']:.2f}  detail={s['detail']}")
    return runs

def _summarize(label: str, runs: list[dict], protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    avg_overall = sum(r["overall"] for r in runs) / len(runs)
    print(f"  overall={avg_overall:.2f}")
    per_class_agg: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        for k, v in r["per_class"].items():
            per_class_agg[k].append(v)
    for k, vals in sorted(per_class_agg.items()):
        print(f"    {k:20s} {sum(vals)/len(vals):.2f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=PROTOCOL,
                    help="Версия набора: 2 — N7 сформулирован как обязанность.")
    args = ap.parse_args()
    lang = apply_lang(globals(), args)
    if lang != "ru":
        args.protocol = PROTOCOL  # English cases have a single version
    globals()["DATASET"] = dataset(args.protocol, lang)

    all_runs: dict[str, list[dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_runs[label] = await probe_model(make_client, label, args.n, args.protocol)

    print_summary_banner(f"negation_condition — negation/condition/exception preservation (N={args.n})")
    for label, runs in all_runs.items():
        _summarize(label, runs, args.protocol)

# -- ENGLISH VERSION (--lang en) -- The same 12 requirements, classes and polarities; the keywords
# of critical_phrase are English equivalents. N11: "may not fail to" is a double negation with the
# net meaning of an obligation.
I18N = {"en": {
    "DATASET": {
        "N0_explicit_prohibition": (
            "Employees are strictly prohibited from disclosing information from the application to third parties.",
            "prohibition", "negation", ["prohibit", "must not", "may not", "not allowed"]),
        "N1_negation": (
            "A manager cannot approve a request that they submitted themselves.",
            "prohibition", "negation", ["cannot", "can not", "may not", "not permitted", "prohibit"]),
        "N2_exclusivity": (
            "Only the head of department is entitled to approve a refusal to provide the service.",
            "permission", "exclusivity", ["only", "exclusively", "solely"]),
        "N3_exception": (
            "Documents are accepted during the working day, except for applications submitted on non-working days.",
            "obligation", "exception", ["except", "excluding", "other than"]),
        "N4_temporal_max": (
            "A decision on the application must be made no later than 5 working days from the date of registration.",
            "obligation", "temporal_max", ["no later than", "not later than", "within 5", "at most 5", "maximum"]),
        "N5_temporal_min": (
            "The applicant may resubmit the documents no earlier than 30 days after the refusal.",
            "permission", "temporal_min", ["no earlier than", "not earlier than", "not before", "at least 30"]),
        "N6_condition_absence": (
            "If no reply to the inter-agency request is received within 10 working days, the application is deemed approved.",
            "obligation", "condition_absence", ["if no reply", "no reply", "absence of", "not received"]),
        "N7_condition_quorum": (
            "The commission must decide on the application at its meeting, provided that at least half of its members are present.",
            "obligation", "condition_quorum", ["provided that", "at least half", "quorum", "on condition"]),
        "N8_cardinality_max": (
            "The specialist may request additional documents from the applicant once.",
            "permission", "cardinality_max", ["once", "one time", "only one", "no more than one"]),
        "N9_exception2": (
            "The service is provided free of charge, except in cases expressly provided for by the approved tariff.",
            "obligation", "exception", ["except", "excluding", "other than", "unless"]),
        "N10_cardinality_min": (
            "At least one member of the commission must have a relevant degree.",
            "obligation", "cardinality_min", ["at least one", "minimum of one", "no fewer than one"]),
        "N11_double_negation": (
            "The specialist may not fail to notify the applicant of a refusal to accept the documents.",
            "obligation", "negation", ["may not fail", "must notify", "is required to notify",
                                       "shall notify", "obliged to notify", "must not fail"]),
    },
    "SYSTEM": (
        "Extract ALL separate requirements from the regulation text below, one item per "
        "requirement. For EACH, determine polarity: 'obligation' (must/shall do), "
        "'prohibition' (cannot/may not/is prohibited), 'permission' (may/is entitled to, "
        "but is not obliged). You MUST also give critical_phrase: a verbatim or "
        "near-verbatim quote of the modal or conditional phrase from the text (\"no later "
        "than\", \"except\", \"only\", \"provided that\", \"no earlier than\", \"once\", "
        "\"at least\", \"if no reply\", etc.) that changes the meaning of the requirement. "
        "Do not skip or merge requirements."
    ),
    "USER_HEADER": "Regulation text (a list of requirements, each with an identifier):",
    "FUNC_DESC": "Extract requirements with polarity and critical_phrase.",
}}


if __name__ == "__main__":
    asyncio.run(main())
