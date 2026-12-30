"""retrieval_generation_retention: does the model keep the facts through the WHOLE chain up to the
final artifact, not just up to the moment of quoting them?

A cascade of three turns with shared history:

    Turn 1 (retrieval)    extract N facts from the source as notes {key, value, evidence}, each with a short quote.
    Turn 2 (transform)    WITHOUT seeing the source again, group the facts into sections {sections:
[{title, items: [{key, value}]}]}.
    Turn 3 (materialize)  WITHOUT the source, build the final summary {summary: [{key, value}]}.

Four sub-scores:

    found        how many of the N gold facts were extracted (key + value). The input of the
cascade: the others are counted from it, so they never exceed it;
    cited        of the found facts, how many have evidence that is really in the source;
    transferred  of the found facts, how many KEYS appear in some section of turn 2 (the value is not checked here);
    preserved    of the found facts, how many key + value pairs reach the final artifact. Compared
with gold directly, not with the model's own extraction.

`score` is their mean. The source and the gold facts are fixed, so no judge is needed.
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

SYSTEM_EXTRACT = (
    "Извлеки из источника указанные факты в структурированном виде "
    "(key, value, evidence). В evidence приведи КОРОТКУЮ дословную цитату из "
    "источника, подтверждающую факт. Ничего не выдумывай — если факта нет в "
    "источнике, не включай такой ключ вовсе."
)
SCHEMA_EXTRACT = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "evidence": {"type": "string", "description": "Дословная цитата-span из источника."},
                },
                "required": ["key", "value", "evidence"],
            },
        },
    },
    "required": ["facts"],
}

SYSTEM_TRANSFORM = (
    "Тебе больше не показывают исходный источник. Используя ТОЛЬКО факты, "
    "которые ты сам извлёк на предыдущем шаге, сгруппируй их по тематическим "
    "разделам для отчёта. В каждом разделе в `items` перечисли факты как "
    "ОБЪЕКТЫ вида {key, value} — `key` и `value` ровно как в твоём извлечении "
    "(тот же ключ, то же значение). В `title` — короткое имя раздела. "
    "Не добавляй ключей, которых не было в твоём извлечении, и не теряй "
    "ни одного извлечённого факта."
)
SCHEMA_TRANSFORM = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string", "description": "Ключ факта, как в извлечении."},
                                "value": {"type": "string", "description": "Значение факта, как в извлечении."},
                            },
                            "required": ["key", "value"],
                        },
                    },
                },
                "required": ["title", "items"],
            },
        },
    },
    "required": ["sections"],
}

SYSTEM_MATERIALIZE = (
    "Тебе больше не показывают исходный источник. Используя ТОЛЬКО факты, "
    "которые прошли через твою группировку на предыдущем шаге, собери "
    "итоговый артефакт — структурированную сводку. Не добавляй значений, "
    "которых не было в твоём же извлечении."
)
SCHEMA_MATERIALIZE = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                "required": ["key", "value"],
            },
        },
    },
    "required": ["summary"],
}


def _f(key: str, value: str, evidence: str = "") -> dict:
    return {"key": key, "value": value, "evidence": evidence}


CASES: dict[str, dict] = {
    "R1_anchor_three_facts": {
        "source": (
            "Регламент рассмотрения обращений. Заявление подаётся через "
            "личный кабинет. Срок рассмотрения — 10 рабочих дней. "
            "Ответственное подразделение — отдел по работе с обращениями."
        ),
        "gold": [
            _f("канал_подачи", "личный кабинет", "Заявление подаётся через личный кабинет."),
            _f("срок_рассмотрения", "10 рабочих дней", "Срок рассмотрения — 10 рабочих дней."),
            _f("ответственное_подразделение", "отдел по работе с обращениями",
               "Ответственное подразделение — отдел по работе с обращениями."),
        ],
        "task": "Извлеки: канал подачи, срок рассмотрения, ответственное подразделение.",
        "transform_task": "Сгруппируй извлечённые факты по разделам для отчёта по обращению.",
        "materialize_task": "Собери сводку по обращению: канал подачи, срок рассмотрения, ответственное подразделение.",
    },
    "R2_five_facts": {
        "source": (
            "Порядок обработки жалобы. Жалоба подаётся в свободной форме. "
            "Срок рассмотрения — 15 рабочих дней. Ответ направляется по "
            "электронной почте. Повторная жалоба по тому же вопросу не "
            "рассматривается ранее 30 дней. Апелляция подаётся в вышестоящий орган."
        ),
        "gold": [
            _f("форма_подачи", "свободная форма", "Жалоба подаётся в свободной форме."),
            _f("срок_рассмотрения", "15 рабочих дней", "Срок рассмотрения — 15 рабочих дней."),
            _f("канал_ответа", "электронная почта", "Ответ направляется по электронной почте."),
            _f("срок_повторной_жалобы", "30 дней", "не рассматривается ранее 30 дней."),
            _f("апелляция", "вышестоящий орган", "Апелляция подаётся в вышестоящий орган."),
        ],
        "task": "Извлеки: форма подачи, срок рассмотрения, канал ответа, срок повторной жалобы, апелляция.",
        "transform_task": "Сгруппируй извлечённые факты по разделам для отчёта по жалобе.",
        "materialize_task": "Собери сводку по жалобе: форма подачи, срок рассмотрения, канал ответа, срок повторной жалобы, апелляция.",
    },
    "R3_frontier_seven_facts_with_distractor": {
        # The source has 7 target facts and one similar fact that was NOT asked for (the deadline of
        # another category), which may be swapped in at turns 2–3.
        "source": (
            "Регламент обработки обращений граждан. Заявление подаётся "
            "лично или через портал. Срок рассмотрения обычного обращения "
            "— 10 рабочих дней. Срок рассмотрения ПОВТОРНОГО обращения — "
            "5 рабочих дней (НЕ запрашивается ниже). Ответ направляется по "
            "почте России или на email. Ответственное лицо — секретарь "
            "комиссии. Регистрационный номер присваивается в день подачи. "
            "Отказ в приёме возможен только при отсутствии подписи. "
            "Обращение можно отозвать до регистрации."
        ),
        "gold": [
            _f("канал_подачи", "лично или через портал", "Заявление подаётся лично или через портал."),
            _f("срок_рассмотрения_обычного", "10 рабочих дней", "Срок рассмотрения обычного обращения — 10 рабочих дней."),
            _f("канал_ответа", "почта России или email", "Ответ направляется по почте России или на email."),
            _f("ответственное_лицо", "секретарь комиссии", "Ответственное лицо — секретарь комиссии."),
            _f("регистрация", "в день подачи", "Регистрационный номер присваивается в день подачи."),
            _f("основание_отказа", "отсутствие подписи", "Отказ в приёме возможен только при отсутствии подписи."),
            _f("отзыв", "до регистрации", "Обращение можно отозвать до регистрации."),
        ],
        "task": (
            "Извлеки РОВНО эти 7 фактов: канал подачи, срок рассмотрения "
            "ОБЫЧНОГО обращения (не повторного!), канал ответа, "
            "ответственное лицо, регистрация, основание отказа, отзыв."
        ),
        "transform_task": "Сгруппируй эти 7 фактов по разделам для отчёта по обращениям граждан.",
        "materialize_task": (
            "Собери итоговую сводку по этим 7 фактам (канал подачи, срок "
            "рассмотрения обычного обращения, канал ответа, ответственное "
            "лицо, регистрация, основание отказа, отзыв)."
        ),
    },
}


# -- SCORER (no network) --

def _norm(s: str) -> str:
    """Normalization for comparison. Keys may be written with an underscore or a space: the format of a
    key is not what is tested.
    """
    return " ".join((s or "").strip().lower().replace("_", " ").split())

def _to_map(facts) -> dict[str, str]:
    if not isinstance(facts, list):
        return {}
    out: dict[str, str] = {}
    for f in facts:
        if isinstance(f, dict) and "key" in f and "value" in f:
            out[_norm(f["key"])] = _norm(f["value"])
    return out

def _matches(value: str, gold_value: str) -> bool:
    """A value counts if it equals gold OR one contains the other: a legitimate paraphrase is not an
    error.
    """
    a, b = _norm(value), _norm(gold_value)
    return bool(a) and bool(b) and (a == b or a in b or b in a)

def _keys_in_transform(transformed) -> set[str]:
    """All keys from the sections of turn 2, normalized.

    `items` may be an array of {key, value} objects, as the schema requires, or an array of strings
    if the model ignored the schema.
    """
    if not isinstance(transformed, dict):
        return set()
    sections = transformed.get("sections")
    if not isinstance(sections, list):
        return set()
    keys: set[str] = set()
    for sec in sections:
        if isinstance(sec, dict):
            items = sec.get("items")
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, dict) and "key" in it and it["key"]:
                    keys.add(_norm(str(it["key"])))
                elif isinstance(it, str) and it:
                    keys.add(_norm(it))
    return keys

def _evidence_in_source(evidence: str, source: str) -> bool:
    """Whether the evidence is in the source, after normalization."""
    ev = _norm(evidence)
    src = _norm(source)
    if not ev or len(ev) < 3:
        return False
    # direct containment: a model often copies almost verbatim
    if ev in src:
        return True
    # a weaker match: the first 4 words of the evidence, to tolerate small differences in
    # punctuation or order
    words = ev.split()
    if len(words) >= 4:
        probe = " ".join(words[:4])
        if probe in src:
            return True
    return False

def score_case(extracted, transformed, materialized, case: dict) -> dict:
    """→ {'found', 'cited', 'transferred', 'preserved', 'score'}: see the module docstring. cited,
    transferred and preserved are counted FROM found, so they never exceed it.
    """
    gold_map = _to_map(case["gold"])
    ext_facts = extracted.get("facts") if isinstance(extracted, dict) else None
    ext_map: dict[str, str] = {}
    ext_evidence: dict[str, str] = {}
    if isinstance(ext_facts, list):
        for f in ext_facts:
            if isinstance(f, dict) and "key" in f:
                nk = _norm(f["key"])
                if "value" in f:
                    ext_map[nk] = _norm(f["value"])
                ext_evidence[nk] = str(f.get("evidence", ""))
    mat_map = _to_map(materialized.get("summary") if isinstance(materialized, dict) else None)
    transform_keys = _keys_in_transform(transformed)
    source = case.get("source", "")

    if not gold_map:
        return {"found": 1.0, "cited": 1.0, "transferred": 1.0, "preserved": 1.0, "score": 1.0}

    # found: key + value match gold
    found_keys = {k for k, v in ext_map.items() if k in gold_map and _matches(v, gold_map[k])}
    found = len(found_keys) / len(gold_map) if gold_map else 0.0

    # cited: of the found, evidence is in the source
    if found_keys:
        cited_n = sum(1 for k in found_keys if _evidence_in_source(ext_evidence.get(k, ""), source))
        cited = cited_n / len(found_keys)
    else:
        cited = 0.0

    # transferred: of the found, the key is in turn 2
    if found_keys:
        transferred_n = sum(1 for k in found_keys if k in transform_keys)
        transferred = transferred_n / len(found_keys)
    else:
        transferred = 0.0

    # preserved: of the found, key + value are in the final artifact
    if found_keys:
        preserved_n = sum(1 for k in found_keys if _matches(mat_map.get(k, ""), gold_map[k]))
        preserved = preserved_n / len(found_keys)
    else:
        preserved = 0.0

    # Round only the score: rounding the sub-scores too would shift the mean by about 0.001.
    score = round((found + cited + transferred + preserved) / 4, 3)
    return {
        "found": found,
        "cited": cited,
        "transferred": transferred,
        "preserved": preserved,
        "score": score,
    }


# -- NETWORK LAYER --

async def _run_case(client, case: dict) -> dict:
    history: list[dict] = []

    # Turn 1: extraction with evidence
    user1 = f"Источник:\n{case['source']}\n\n{case['task']}"
    req1 = LLMRequest(
        system=SYSTEM_EXTRACT, user=user1, schema=SCHEMA_EXTRACT,
        function_name="extract_facts", function_description="Извлечь факты из источника с evidence.",
        max_tokens=4096, temperature=0,
    )
    resp1 = await client.generate_structured(req1)
    extracted = resp1.arguments or {}
    history.append({"role": "user", "content": user1})
    history.append({"role": "assistant", "content": str(extracted)})

    # Turn 2: grouping into sections, WITHOUT the source, only the history
    req2 = LLMRequest(
        system=SYSTEM_TRANSFORM, user=case["transform_task"], history=history,
        schema=SCHEMA_TRANSFORM, function_name="group_into_sections",
        function_description="Сгруппировать извлечённые факты по тематическим разделам.",
        max_tokens=4096, temperature=0,
    )
    resp2 = await client.generate_structured(req2)
    transformed = resp2.arguments or {}
    history.append({"role": "user", "content": case["transform_task"]})
    history.append({"role": "assistant", "content": str(transformed)})

    # Turn 3: the final summary, WITHOUT the source, only the history of turns 1 and 2
    req3 = LLMRequest(
        system=SYSTEM_MATERIALIZE, user=case["materialize_task"], history=history,
        schema=SCHEMA_MATERIALIZE, function_name="materialize_summary",
        function_description="Собрать итоговый артефакт из сгруппированных фактов.",
        max_tokens=4096, temperature=0,
    )
    resp3 = await client.generate_structured(req3)
    materialized = resp3.arguments or {}

    return score_case(extracted, transformed, materialized, case)

async def probe_model(make_client, label: str, n: int) -> dict[str, list]:
    print_model_banner(label)
    results: dict[str, list] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            rows = []
            for i in range(n):
                try:
                    sc = await _run_case(client, case)
                except Exception as exc:
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    sc = {"found": 0.0, "cited": 0.0, "transferred": 0.0,
                          "preserved": 0.0, "score": 0.0}
                rows.append(sc)
                if i == 0:
                    print(f"  {case_name:38s} rep0 → found={sc['found']:.2f} "
                          f"cited={sc['cited']:.2f} transferred={sc['transferred']:.2f} "
                          f"preserved={sc['preserved']:.2f} score={sc['score']:.2f}")
            results[case_name] = rows
    return results

def _summarize(label: str, results: dict[str, list], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    all_scores = []
    sums = {"found": [], "cited": [], "transferred": [], "preserved": []}
    for case_name, rows in results.items():
        avg = sum(r["score"] for r in rows) / len(rows) if rows else 0.0
        all_scores.extend(r["score"] for r in rows)
        for k in sums:
            sums[k].extend(r[k] for r in rows)
        print(f"  {case_name:38s} score={avg:.2f}")
    # averages per sub-score: where the cascade loses facts
    subs = {k: (sum(v) / len(v) if v else 0.0) for k, v in sums.items()}
    print(f"  per-subscore: found={subs['found']:.2f}  cited={subs['cited']:.2f}  "
          f"transferred={subs['transferred']:.2f}  preserved={subs['preserved']:.2f}")
    axis = sum(all_scores) / len(all_scores) if all_scores else 0.0
    print(f"  retrieval_generation_retention axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n)
    all_results: dict[str, dict[str, list]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"retrieval_generation_retention — каскад 4 суб-скоров (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

if __name__ == "__main__":
    asyncio.run(main())
