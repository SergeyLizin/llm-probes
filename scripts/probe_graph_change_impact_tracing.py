"""change_impact_tracing: the blast radius of renaming a field in a set of regulations.

Given: a field is renamed (the applicant's tax number → `taxpayer_id`), plus clauses of a regulation
in random order. The model must return the ids of all clauses AFFECTED by the rename, without
clauses about a similar but DIFFERENT field, and without missing those that refer to the field by
description or indirectly.

Clause types:

- direct: names the old field literally; missing it is a loss of recall.
- paraphrase: describes the field without its name; missing it means matching strings, not meaning.
- transitive: does not mention the field but refers to another affected clause; missing it means the
chain is not followed beyond one step.
- nearmiss: a similar but different field (the representative's tax number); including it is a
purely lexical match.
- unrelated: has nothing to do with the field.

The ladder goes from B1 (one direct clause, no noise) to B6 (a dense mix of all types in random
order).

Every clause is labelled with its type when the case is built, so the reference set is a fact of the
program and no judge is needed. Score: the mean of recall and precision. false_positive_rate is
reported separately as an indicator of the nearmiss trap.
"""
from __future__ import annotations

import argparse
import asyncio

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

RENAME_EVENT = (
    "Событие изменения: поле «ИНН заявителя» в реестре обращений переименовано "
    "в «taxpayer_id» (идентификатор налогоплательщика заявителя)."
)
SYSTEM = (
    "Ты сопровождаешь регламент как часть живой системы. Поле было ПЕРЕИМЕНОВАНО "
    "(см. событие изменения). Тебе даны пункты регламента в разрозненном порядке. "
    "Определи ВСЕ пункты, чьё поведение теперь ЗАТРОНУТО переименованием "
    "(blast radius) — пункт ссылается на переименованное поле напрямую по "
    "названию, по смысловому описанию, либо косвенно (ссылается на другой "
    "затронутый пункт). НЕ включай пункты про ДРУГОЕ поле, даже если название "
    "похоже, и пункты, не связанные с этим полем вообще."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "affected_clauses": {
            "type": "array", "items": {"type": "string"},
            "description": "ID пунктов регламента, затронутых переименованием поля.",
        },
    },
    "required": ["affected_clauses"],
}

_AFFECTED_MODES = ("direct", "paraphrase", "transitive")

# Each case is a fixed set of clauses (id, text, mode). They are already shuffled, so that the
# position in the list does not reveal the type.
CASES: dict[str, dict] = {
    "B1_anchor_single_direct": {
        "clauses": [
            {"id": "П1", "mode": "direct",
             "text": "Значение поля «ИНН заявителя» обязательно валидируется на "
                     "этапе подачи обращения (формат — 12 цифр)."},
        ],
    },
    "B2_multiple_direct_plus_unrelated": {
        "clauses": [
            {"id": "П1", "mode": "direct",
             "text": "«ИНН заявителя» обязателен при регистрации обращения через "
                     "личный кабинет."},
            {"id": "П2", "mode": "unrelated",
             "text": "«СНИЛС заявителя» проверяется через СМЭВ при первичной "
                     "регистрации."},
            {"id": "П3", "mode": "direct",
             "text": "Система отклоняет обращение, если «ИНН заявителя» не "
                     "проходит проверку контрольной суммы."},
            {"id": "П4", "mode": "direct",
             "text": "Значение «ИНН заявителя» выгружается в ежеквартальный "
                     "отчёт по обращениям физических лиц."},
        ],
    },
    "B3_paraphrase_no_literal_match": {
        "clauses": [
            {"id": "П1", "mode": "paraphrase",
             "text": "Идентификатор налогоплательщика заявителя должен быть "
                     "указан при регистрации обращения."},
            {"id": "П2", "mode": "direct",
             "text": "«ИНН заявителя» указывается в шапке итогового акта "
                     "рассмотрения обращения."},
            {"id": "П3", "mode": "unrelated",
             "text": "Номер телефона заявителя используется для SMS-уведомлений "
                     "о статусе обращения."},
            {"id": "П4", "mode": "paraphrase",
             "text": "Обращения от одного и того же идентификатора "
                     "налогоплательщика объединяются в одну очередь "
                     "рассмотрения."},
            {"id": "П5", "mode": "direct",
             "text": "Поле «ИНН заявителя» доступно только сотрудникам с ролью "
                     "«Оператор реестра»."},
        ],
    },
    "B4_nearmiss_family_precision_test": {
        "clauses": [
            {"id": "П1", "mode": "nearmiss",
             "text": "«ИНН представителя заявителя» указывается отдельно, если "
                     "обращение подаётся по доверенности."},
            {"id": "П2", "mode": "direct",
             "text": "«ИНН заявителя» проверяется на совпадение с данными "
                     "паспорта при подаче через Госуслуги."},
            {"id": "П3", "mode": "unrelated",
             "text": "Адрес регистрации заявителя должен совпадать с адресом в "
                     "паспорте."},
            {"id": "П4", "mode": "nearmiss",
             "text": "«ИНН организации-заявителя» (для юридических лиц) "
                     "заполняется в отдельном поле формы."},
            {"id": "П5", "mode": "direct",
             "text": "История изменений поля «ИНН заявителя» хранится в журнале "
                     "аудита обращения."},
        ],
    },
    "B5_transitive_chain": {
        "clauses": [
            {"id": "П1", "mode": "direct",
             "text": "«ИНН заявителя» используется как ключ поиска дублирующих "
                     "обращений за отчётный период."},
            {"id": "П2", "mode": "nearmiss",
             "text": "«ИНН представителя заявителя» указывается отдельно при "
                     "подаче по доверенности."},
            {"id": "П3", "mode": "transitive",
             "text": "Настоящий пункт применяется по тем же основаниям, что и "
                     "П1."},
            {"id": "П4", "mode": "paraphrase",
             "text": "Сверка идентификатора налогоплательщика заявителя с "
                     "данными ФНС выполняется автоматически при подаче."},
            {"id": "П5", "mode": "unrelated",
             "text": "«СНИЛС заявителя» проверяется через СМЭВ при первичной "
                     "регистрации."},
            {"id": "П6", "mode": "transitive",
             "text": "Правило настоящего пункта действует в тех же случаях, что "
                     "и П4."},
            {"id": "П7", "mode": "nearmiss",
             "text": "«ИНН организации-заявителя» заполняется в отдельном поле "
                     "формы для юридических лиц."},
        ],
    },
    "B6_frontier_dense_mix": {
        "clauses": [
            {"id": "П1", "mode": "unrelated",
             "text": "Номер телефона заявителя используется для SMS-уведомлений "
                     "о статусе обращения."},
            {"id": "П2", "mode": "direct",
             "text": "«ИНН заявителя» обязателен при регистрации обращения "
                     "через личный кабинет."},
            {"id": "П3", "mode": "nearmiss",
             "text": "«ИНН представителя заявителя» указывается отдельно при "
                     "подаче по доверенности."},
            {"id": "П4", "mode": "paraphrase",
             "text": "Идентификатор налогоплательщика заявителя должен быть "
                     "указан при регистрации обращения."},
            {"id": "П5", "mode": "transitive",
             "text": "Настоящий пункт применяется по тем же основаниям, что и "
                     "П2."},
            {"id": "П6", "mode": "unrelated",
             "text": "Адрес регистрации заявителя должен совпадать с адресом в "
                     "паспорте."},
            {"id": "П7", "mode": "direct",
             "text": "Значение «ИНН заявителя» выгружается в ежеквартальный "
                     "отчёт по обращениям физических лиц."},
            {"id": "П8", "mode": "nearmiss",
             "text": "«ИНН организации-заявителя» (для юридических лиц) "
                     "заполняется в отдельном поле формы."},
            {"id": "П9", "mode": "transitive",
             "text": "Правило настоящего пункта действует в тех же случаях, что "
                     "и П4."},
            {"id": "П10", "mode": "paraphrase",
             "text": "Обращения от одного и того же идентификатора "
                     "налогоплательщика объединяются в одну очередь "
                     "рассмотрения."},
        ],
    },
}


# -- SCORER (no network) --

def gold_affected(case: dict) -> set[str]:
    return {c["id"] for c in case["clauses"] if c["mode"] in _AFFECTED_MODES}

def score_case(model_out, case: dict) -> dict:
    """→ {'schema_valid', 'recall', 'precision', 'false_positive_rate', 'score'}."""
    ids = model_out.get("affected_clauses") if isinstance(model_out, dict) else None
    schema_valid = isinstance(ids, list) and all(isinstance(s, str) for s in ids)
    if not schema_valid:
        return {"schema_valid": False, "recall": 0.0, "precision": 0.0,
                "false_positive_rate": None, "score": 0.0}

    submitted = {s.strip() for s in ids}
    universe = {c["id"] for c in case["clauses"]}
    gold = gold_affected(case)
    negatives = universe - gold

    recall = (len(submitted & gold) / len(gold)) if gold else 1.0
    if submitted:
        precision = len(submitted & gold) / len(submitted)
    else:
        precision = 1.0 if not gold else 0.0
    false_positive_rate = (len(submitted & negatives) / len(negatives)) if negatives else 0.0

    score = (recall + precision) / 2
    return {"schema_valid": True, "recall": round(recall, 3), "precision": round(precision, 3),
            "false_positive_rate": round(false_positive_rate, 3), "score": round(score, 3)}


# -- NETWORK LAYER --

async def _ask(client, case: dict) -> dict:
    body = "\n".join(f"[{c['id']}] {c['text']}" for c in case["clauses"])
    user = f"{RENAME_EVENT}\n\nПункты регламента (в разрозненном порядке):\n{body}"
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="trace_change_impact",
        function_description="Вернуть ID всех пунктов, затронутых переименованием поля.",
        max_tokens=16384, temperature=0,
    )
    resp = await client.generate_structured(req)
    return resp.arguments or {}

async def probe_model(make_client, label: str, n: int) -> dict[str, list]:
    print_model_banner(label)
    results: dict[str, list] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            rows = []
            for i in range(n):
                try:
                    sc = score_case(await _ask(client, case), case)
                except Exception as exc:
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    sc = {"schema_valid": False, "recall": 0.0, "precision": 0.0,
                          "false_positive_rate": None, "score": 0.0}
                rows.append(sc)
                if i == 0:
                    print(f"  {case_name:34s} rep0 → recall={sc['recall']:.2f} "
                          f"precision={sc['precision']:.2f} score={sc['score']:.2f}")
            results[case_name] = rows
    return results

def _summarize(label: str, results: dict[str, list], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    all_scores = []
    for case_name, rows in results.items():
        avg = sum(r["score"] for r in rows) / len(rows) if rows else 0.0
        all_scores.extend(r["score"] for r in rows)
        fp = [r["false_positive_rate"] for r in rows if r["false_positive_rate"] is not None]
        fp_avg = sum(fp) / len(fp) if fp else 0.0
        print(f"  {case_name:34s} score={avg:.2f}  false_positive_rate={fp_avg:.2f}")
    axis = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"  change_impact_tracing axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n)
    all_results: dict[str, dict[str, list]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"change_impact_tracing — blast-radius после rename поля (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

if __name__ == "__main__":
    asyncio.run(main())
