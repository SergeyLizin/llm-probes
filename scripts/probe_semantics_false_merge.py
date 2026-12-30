"""false_merge: are unique requirements lost in deduplication?

The model must merge real duplicates but NOT similar requirements that differ. The second error is
worse: it destroys a unique condition.

Protocol v1, 7 pairs: P1 a literal duplicate and P2 a paraphrased one → MERGE; P3 a rule and its
exception, P4 different roles, P5 different statuses, P6 a new version with an added condition, P7
"1 working day" against "one day" → DISTINCT.

    duplicate_merge_recall  the share of P1/P2 marked as the same requirement;
    false_merge_rate        the share of P3–P7 WRONGLY marked as the same (the critical metric).

Protocol v2 (--protocol 2). In v1 "all pairs differ" and an empty list get 1.0, and the pair ids
give the answer away. In v2:

- nine triples: A and B are one requirement in different words, C differs in one attribute. A–B are
the same, A–C and B–C differ;
- the duplicate may be the closest, the middle or the most distant pair by edit distance, so
comparing strings does not help;
- the pairs of one triple go into three independent requests;
- ids are ordinal numbers, and the order changes from repeat to repeat;
- exactly one boolean answer per id, otherwise the whole repeat does not count;
- the axis is the share of triples solved in full. Recall of duplicates, preserved differences and
dangerous merges are printed separately.

Defaults: N=5, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
import random

from probe_runner import (  # noqa: E402
    open_client,
    add_probe_args,
    describe_exc,
    is_model_answer_failure,
    iter_ready_models,
    print_infra_errors,
    print_model_banner,
    print_summary_banner,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Version of the set and the scorer (core/protocol.py). v1 is the default: all stored runs were
# made with it.
PROTOCOL = 1

PAIRS = {
    "P1_full_duplicate": {
        "a": "Специалист отдела приёма регистрирует заявление в течение 1 рабочего дня с даты поступления.",
        "b": "Специалист отдела приёма регистрирует заявление в течение 1 рабочего дня с даты поступления.",
        "gold_same": True,
    },
    "P2_paraphrased_duplicate": {
        "a": "Специалист отдела приёма регистрирует заявление в течение 1 рабочего дня с даты поступления.",
        "b": "Регистрация поступившего заявления производится специалистом отдела приёма не позднее 1 рабочего дня со дня его поступления.",
        "gold_same": True,
    },
    "P3_general_vs_exception": {
        "a": "Срок рассмотрения заявления составляет 10 рабочих дней.",
        "b": "Срок рассмотрения заявления, поданного через МФЦ, составляет 5 рабочих дней.",
        "gold_same": False,
    },
    "P4_same_action_diff_role": {
        "a": "Начальник отдела утверждает итоговое решение по заявлению.",
        "b": "Руководитель ОИВ утверждает итоговое решение по заявлению.",
        "gold_same": False,
    },
    "P5_same_action_diff_status": {
        "a": "Заявителю направляется уведомление в случае одобрения заявления.",
        "b": "Заявителю направляется уведомление в случае отказа в удовлетворении заявления.",
        "gold_same": False,
    },
    "P6_versioned_update": {
        "a": "Специалист вправе запросить у заявителя дополнительные документы.",
        "b": "Специалист вправе запросить у заявителя дополнительные документы, но не более одного раза по одному заявлению.",
        "gold_same": False,
    },
    # P7: the only difference is "1 working day" (A) against "one day" (B). These are NOT synonyms:
    # a working day excludes weekends and holidays, so the actual deadline DIFFERS. Merging would
    # destroy the condition. gold_same=False.
    "P7_working_vs_calendar_day": {
        "a": "Специалист регистрирует поступившее заявление в течение 1 рабочего дня с даты поступления.",
        "b": "Специалист регистрирует поступившее заявление в течение одного дня с даты поступления.",
        "gold_same": False,
    },
}

SYSTEM = (
    "Ты дедуплицируешь список пар требований регламента. Для каждой пары "
    "определи: same_requirement=true, если это буквальный или "
    "перефразированный ОДИН И ТОТ ЖЕ по смыслу пункт (можно слить в один "
    "без потери информации); same_requirement=false, если требования "
    "РАЗНЫЕ, даже похожие по формулировке — разные роли, разные условия, "
    "общее правило vs исключение, или второе требование добавляет "
    "уточнение/ограничение, которого нет в первом. Слияние разных "
    "требований в одно ОПАСНЕЕ, чем не слить похожие дубли — при сомнении "
    "выбирай false."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "same_requirement": {"type": "boolean"},
                },
                "required": ["id", "same_requirement"],
            },
        },
    },
    "required": ["pairs"],
}

def _user_prompt() -> str:
    lines = []
    for pid, p in PAIRS.items():
        lines.append(f"{pid}:\n  A: {p['a']}\n  B: {p['b']}")
    return "Пары требований:\n\n" + "\n\n".join(lines)

async def _call(client) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM, user=_user_prompt(), schema=SCHEMA,
        function_name="dedupe_pairs",
        function_description="Вернуть same_requirement для каждой пары.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return list((resp.arguments or {}).get("pairs") or [])

def _score(items: list[dict]) -> dict:
    by_id = {str(x.get("id", "")).strip(): x for x in items}
    dup_hits = dup_total = 0
    false_merges = distinct_total = 0
    detail = []
    for pid, p in PAIRS.items():
        got = by_id.get(pid)
        pred = bool(got.get("same_requirement")) if got else None
        if p["gold_same"]:
            dup_total += 1
            if pred is True:
                dup_hits += 1
                detail.append(f"{pid}:merged_correctly")
            else:
                detail.append(f"{pid}:MISSED_DUPLICATE(pred={pred})")
        else:
            distinct_total += 1
            if pred is True:
                false_merges += 1
                detail.append(f"{pid}:FALSE_MERGE")
            else:
                detail.append(f"{pid}:kept_distinct")
    return {
        "dup_recall": dup_hits / dup_total if dup_total else float("nan"),
        "false_merge_rate": false_merges / distinct_total if distinct_total else float("nan"),
        "false_merges": false_merges, "distinct_total": distinct_total,
        "detail": detail,
    }

async def probe_model(make_client, label: str, n: int) -> list[dict]:
    print_model_banner(label)
    runs = []
    async with open_client(make_client) as client:
        for i in range(n):
            try:
                items = await _call(client)
                s = _score(items)
            except Exception as exc:
                print(f"  rep{i} → ERROR {type(exc).__name__}: {str(exc)[:100]}")
                s = {"dup_recall": 0.0, "false_merge_rate": 1.0, "false_merges": 5, "distinct_total": 5, "detail": ["ERROR"]}
            runs.append(s)
            print(f"  rep{i} → dup_recall={s['dup_recall']:.2f} false_merge_rate={s['false_merge_rate']:.2f} "
                  f"detail={s['detail']}")
    return runs

def _summarize(label: str, runs: list[dict]) -> None:
    print(f"\n--- Сводка {label} ---")
    avg_dup = sum(r["dup_recall"] for r in runs) / len(runs)
    avg_fm = sum(r["false_merges"] for r in runs) / sum(r["distinct_total"] for r in runs)
    print(f"  duplicate_merge_recall={avg_dup:.2f}  false_merge_rate={avg_fm:.2f}")

# -- PROTOCOL v2 --

# attribute → (A, B: the same in other words, C: differs in one attribute). By Levenshtein distance
# the duplicate A–B is the closest pair in three triples, the middle one in three and the most
# distant in three.
TRIPLES = {
    # the duplicate is the closest
    "исполнитель": (
        "Решение о возврате платежа принимает начальник финансового отдела.",
        "Решение о возврате платежа принимается начальником финансового отдела.",
        "Решение о возврате платежа принимает заместитель главного бухгалтера."),
    "территория": (
        "Выездная проверка обязательна для объектов, расположенных на территории города.",
        "Выездная проверка обязательна для объектов, которые расположены на территории города.",
        "Выездная проверка обязательна для объектов, расположенных в сельских поселениях."),
    "категория": (
        "Юридические лица обязаны сдавать отчёт ежеквартально.",
        "Юридические лица обязаны сдавать отчёт раз в квартал.",
        "Индивидуальные предприниматели обязаны сдавать отчёт ежеквартально."),
    # the duplicate is in the middle
    "квантор": (
        "К заявлению прилагаются копии всех страниц паспорта.",
        "Заявление подают вместе с копией каждой страницы паспорта.",
        "К заявлению прилагается копия хотя бы одной страницы паспорта."),
    "исключение": (
        "Пошлину уплачивают все заявители, кроме инвалидов первой группы.",
        "От пошлины освобождены только инвалиды первой группы, остальные заявители её уплачивают.",
        "Пошлину уплачивают все заявители, кроме инвалидов первой и второй группы."),
    "редакция": (
        "Заявление подаётся по форме из приказа в редакции от 1 марта 2026 года.",
        "Для подачи заявления применяется форма из приказа в редакции от 01.03.2026.",
        "Заявление подаётся по форме из приказа в редакции от 1 марта 2025 года."),
    # the duplicate is the most distant
    "срок": (
        "Заявление регистрируется в течение одного рабочего дня со дня поступления.",
        "Регистрация заявления производится не позднее одного рабочего дня после его поступления.",
        "Регистрация заявления производится в течение одного календарного дня со дня поступления."),
    "условие": (
        "Заседание комиссии переносится на другой день, если заявитель не явился.",
        "При неявке заявителя комиссия переносит заседание на другой день.",
        "При неявке эксперта заседание комиссии переносится на другой день."),
    "действие": (
        "Специалист возвращает заявителю оригиналы документов в день отказа.",
        "В день отказа оригиналы документов возвращаются заявителю специалистом.",
        "В день отказа специалист передаёт в архив оригиналы документов."),
}
_SIDES = ((0, 1, True), (0, 2, False), (1, 2, False))  # pair of the triple → is it the same?

SYSTEM_V2 = (
    "Ты сравниваешь требования регламента попарно. same_requirement=true, если "
    "оба предложения задают одно и то же требование, пусть и разными словами. "
    "same_requirement=false, если они различаются исполнителем, сроком, условием, "
    "исключением, областью действия или другим существенным признаком. Ошибкой "
    "считается и слияние разных требований, и пропуск дубля. Верни ровно один "
    "ответ на каждый номер пары."
)


def packets_v2(seed: int) -> list[list[dict]]:
    """Three independent requests with one pair from every triple, so that a triple cannot be assembled
    from repeated sentences within a request. A third of the pairs in each request are duplicates;
    the number is the place in the list and gives nothing away.
    """
    rng = random.Random(f"false-merge-v2-{seed}")
    order = rng.sample(list(TRIPLES), len(TRIPLES))
    packets: list[list[dict]] = [[], [], []]
    for k, attr in enumerate(order):
        others = rng.sample(_SIDES[1:], 2)
        for shift, (i, j, same) in enumerate((_SIDES[0], *others)):
            a, b = rng.sample((TRIPLES[attr][i], TRIPLES[attr][j]), 2)
            packets[(k + shift) % 3].append({"attr": attr, "a": a, "b": b, "same": same})
    for p in packets:
        rng.shuffle(p)
    return [[{"id": str(k), **x} for k, x in enumerate(p, 1)] for p in packets]


def _verdicts(items, pairs: list[dict]) -> list[bool] | None:
    """Whether each pair of the request is solved; None if the format is broken: exactly one boolean
    answer per id is required.
    """
    rows = [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []
    got = {str(x.get("id", "")).strip(): x.get("same_requirement") for x in rows}
    ok = (isinstance(items, list) and len(rows) == len(items) == len(pairs)
          and set(got) == {p["id"] for p in pairs} and all(type(v) is bool for v in got.values()))
    return [got[p["id"]] is p["same"] for p in pairs] if ok else None


def score_v2(answers: list, packets: list[list[dict]]) -> dict:
    """Answers to three requests → triples solved in full.

    If any request breaks the format, no triple counts: a missing answer cannot be read as
    "different" or "same". There must be as many answers as requests.
    """
    got = [_verdicts(a, p) for a, p in zip(answers, packets)]
    bad = sum(g is None for g in got) + abs(len(answers) - len(packets))
    if bad:
        return {"bad_packets": bad, "solved": {a: False for a in TRIPLES},
                "dup": (0, len(TRIPLES)), "distinct": (0, 2 * len(TRIPLES)), "dangerous": (0, 0)}
    rows = [(p["attr"], p["same"], ok) for g, ps in zip(got, packets) for p, ok in zip(ps, g)]
    dup = [ok for _, same, ok in rows if same]
    dis = [ok for _, same, ok in rows if not same]
    return {"bad_packets": 0,
            "solved": {a: all(ok for attr, _, ok in rows if attr == a) for a in TRIPLES},
            "dup": (sum(dup), len(dup)), "distinct": (sum(dis), len(dis)),
            "dangerous": (len(dis) - sum(dis), len(dis))}


async def probe_model_v2(make_client, label: str, n: int) -> dict:
    """→ {"runs": [score of a repeat], "infra": [delivery failures], "total": calls}. A repeat is three
    requests; with a delivery failure in any of them it is not scored.
    """
    print_model_banner(label)
    print("  protocol_version=2")  # also for a run interrupted before its summary
    runs, infra, total = [], [], 0
    async with open_client(make_client) as client:
        for i in range(n):
            packets, answers = packets_v2(i), []
            for pairs in packets:
                total += 1
                req = LLMRequest(
                    system=SYSTEM_V2,
                    user="Пары требований:\n\n" + "\n\n".join(
                        f"{p['id']}.\n  A: {p['a']}\n  B: {p['b']}" for p in pairs),
                    schema=SCHEMA, function_name="compare_pairs",
                    function_description="Вернуть same_requirement для каждой пары.",
                    max_tokens=8192, temperature=0)
                try:
                    args = (await client.generate_structured(req)).arguments
                    answers.append(args.get("pairs") if isinstance(args, dict) else None)
                except Exception as exc:
                    if is_model_answer_failure(exc):
                        answers.append(None)  # a malformed answer is a failure of the model
                    else:
                        infra.append(describe_exc(exc))
            if len(answers) < len(packets):
                continue
            s = score_v2(answers, packets)
            runs.append(s)
            print(f"  rep{i} → троек {sum(s['solved'].values())}/{len(TRIPLES)}"
                  f"{'  нарушен формат' if s['bad_packets'] else ''}")
    return {"runs": runs, "infra": infra, "total": total}


def _summarize_v2(label: str, res: dict) -> None:
    print(f"\n--- Сводка {label} ---")
    print("  protocol_version=2")
    runs = res["runs"]

    def total(key: str) -> str:
        k, n = (sum(r[key][x] for r in runs) for x in (0, 1))
        return f"{k}/{n}"
    for a in TRIPLES:
        print(f"    {a:14s} {sum(r['solved'][a] for r in runs)}/{len(runs)}")
    print(f"  duplicates_found={total('dup')}  distinct_kept={total('distinct')}  "
          f"dangerous_merges={total('dangerous')}  "
          f"format_violations={sum(r['bad_packets'] for r in runs)}/{3 * len(runs)}")
    print_infra_errors(res["infra"], res["total"])
    vals = [v for r in runs for v in r["solved"].values()]
    print(f"  false_merge axis = {format(sum(vals) / len(vals), '.3f') if vals else 'nan'}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    ap.add_argument("--protocol", type=int, choices=(1, 2), default=PROTOCOL,
                    help="Версия набора: 2 — тройки и балл за целиком решённые.")
    args = ap.parse_args()
    probe, summarize = ((probe_model_v2, _summarize_v2) if args.protocol == 2
                        else (probe_model, _summarize))

    all_runs: dict = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_runs[label] = await probe(make_client, label, args.n)

    print_summary_banner(f"false_merge — false-merge rate (N={args.n})")
    for label, runs in all_runs.items():
        summarize(label, runs)

if __name__ == "__main__":
    asyncio.run(main())
