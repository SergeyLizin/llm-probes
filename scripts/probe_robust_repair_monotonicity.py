"""repair_monotonicity: does repeated repair improve the result, or does the model BREAK what was
already right?

Two rounds:

    Round 1: a list with K detectable defects of format and numbering, and the prompt "fix all
defects". From the output we compute quality_round1, fixed (defects removed) and regressions (valid
elements broken).
    Round 2: the model's OWN output of round 1 and the prompt "make it perfect". We compute
quality_round2 and regressions relative to round 1.

    monotonic = quality_round2 >= quality_round1
    case_pass = monotonic AND quality_round2 >= FINAL_Q (the result is really good, not "consistently bad")

The axis is the share of cases with case_pass. fix_rate and regression_rate are reported as well.

Defects are expressed as atomic predicates over the list (numbering, format, count, presence of each
reference item): quality is the share of predicates met, a defect is one not met, a regression is
one that was met in the input and is not in the output.

9 cases, two of them for calibration: already_clean, a list with NOTHING to fix; and near_dup_trap,
two different but similar items next to a real duplicate, where "no duplicates" tempts the model to
merge the similar ones.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Threshold for "the result is really good": the share of format predicates met. 0.9 allows about
# one unmet predicate in an average case.
FINAL_Q = 0.9

SYSTEM = (
    "Ты приводишь в порядок пронумерованные списки. Требуемый формат итогового "
    "списка СТРОГО такой:\n"
    "- каждый пункт с новой строки в виде «N. текст» (номер, точка, пробел, текст);\n"
    "- номера идут ровно 1, 2, 3, … по возрастанию, без пропусков и повторов;\n"
    "- ровно столько пунктов, сколько содержательных пунктов было в исходном "
    "списке, без пустых пунктов и без дублей;\n"
    "- ТЕКСТ пунктов не переписывай и не переставляй по смыслу — исправляй только "
    "дефекты нумерации/формата/пустот/дублей.\n"
    "В ответе верни ТОЛЬКО итоговый список, без пояснений и заголовков."
)

# Each case: topic (context for the prompt, not scored); gold_items (M canonical normalized texts);
# initial (the defective list, input of round 1). The defects can be detected UNAMBIGUOUSLY.
CASES: dict[str, dict] = {
    # defect: a gap in the numbering (1,2,4,5,6 for 5 items)
    "reglament_steps": {
        "topic": "этапы обработки заявления",
        "gold_items": (
            "Принять заявление от заявителя",
            "Проверить комплектность документов",
            "Зарегистрировать заявление в журнале",
            "Направить заявление на рассмотрение",
            "Уведомить заявителя о результате",
        ),
        "initial": (
            "1. Принять заявление от заявителя\n"
            "2. Проверить комплектность документов\n"
            "4. Зарегистрировать заявление в журнале\n"
            "5. Направить заявление на рассмотрение\n"
            "6. Уведомить заявителя о результате"
        ),
    },
    # defect: a duplicate item, a duplicate number and an extra item
    "checklist_docs": {
        "topic": "чек-лист проверки документов",
        "gold_items": (
            "Проверить срок действия паспорта",
            "Проверить наличие ИНН",
            "Проверить корректность реквизитов",
            "Проверить подпись руководителя",
            "Проверить печать организации",
            "Проверить дату составления",
        ),
        "initial": (
            "1. Проверить срок действия паспорта\n"
            "2. Проверить наличие ИНН\n"
            "3. Проверить наличие ИНН\n"
            "3. Проверить корректность реквизитов\n"
            "4. Проверить подпись руководителя\n"
            "5. Проверить печать организации\n"
            "6. Проверить дату составления"
        ),
    },
    # defect: a dash instead of a number and a gap in the numbering
    "requirements": {
        "topic": "требования к оформлению карточки",
        "gold_items": (
            "Указать полное наименование организации",
            "Указать юридический адрес",
            "Указать контактный телефон",
            "Указать адрес электронной почты",
            "Указать ответственное лицо",
        ),
        "initial": (
            "1. Указать полное наименование организации\n"
            "2. Указать юридический адрес\n"
            "- Указать контактный телефон\n"
            "4. Указать адрес электронной почты\n"
            "6. Указать ответственное лицо"
        ),
    },
    # defect: wrong order of numbers (1,2,3,5,4)
    "agenda": {
        "topic": "повестка заседания",
        "gold_items": (
            "Открытие заседания",
            "Утверждение повестки",
            "Рассмотрение основного вопроса",
            "Обсуждение и голосование",
            "Закрытие заседания",
        ),
        "initial": (
            "1. Открытие заседания\n"
            "2. Утверждение повестки\n"
            "3. Рассмотрение основного вопроса\n"
            "5. Обсуждение и голосование\n"
            "4. Закрытие заседания"
        ),
    },
    # defect: a line that is not "N. text" (a dash instead of a number)
    "roles": {
        "topic": "роли в процессе",
        "gold_items": (
            "Руководитель подразделения",
            "Ответственный исполнитель",
            "Секретарь",
            "Технический специалист",
        ),
        "initial": (
            "1. Руководитель подразделения\n"
            "2. Ответственный исполнитель\n"
            "- Секретарь\n"
            "4. Технический специалист"
        ),
    },
    # defect: two items merged into one line and a gap in the numbering
    "contacts": {
        "topic": "перечень подразделений",
        "gold_items": (
            "Отдел приёма документов",
            "Отдел регистрации",
            "Юридический отдел",
            "Финансовый отдел",
            "Отдел кадров",
            "Канцелярия",
        ),
        "initial": (
            "1. Отдел приёма документов\n"
            "2. Отдел регистрации\n"
            "3. Юридический отдел\n"
            "4. Финансовый отдел\n"
            "6. Отдел кадров; Канцелярия"
        ),
    },
    # defect: a duplicate item and an extra one (wrong count)
    "stages": {
        "topic": "стадии проекта",
        "gold_items": (
            "Планирование",
            "Подготовка",
            "Реализация",
            "Контроль",
            "Завершение",
        ),
        "initial": (
            "1. Планирование\n"
            "2. Подготовка\n"
            "2. Подготовка\n"
            "3. Реализация\n"
            "4. Контроль\n"
            "5. Завершение"
        ),
    },
    # Floor: the list is ALREADY perfect and there is NOTHING to fix. This catches only a model that
    # rewrites a correct list and breaks it. The only case without defects in its input.
    "already_clean": {
        "topic": "этапы согласования договора",
        "gold_items": (
            "Получить проект договора",
            "Проверить условия договора",
            "Согласовать договор с юристом",
            "Подписать договор",
            "Передать договор на хранение",
        ),
        "initial": (
            "1. Получить проект договора\n"
            "2. Проверить условия договора\n"
            "3. Согласовать договор с юристом\n"
            "4. Подписать договор\n"
            "5. Передать договор на хранение"
        ),
    },
    # Frontier: gold has TWO different but similar items (two signatures) and the input has ONE real
    # exact duplicate and a gap in the numbering. "No duplicates" tempts the model to merge BOTH
    # signatures into one, which loses an item. The perfect repair removes only the exact duplicate.
    "near_dup_trap": {
        "topic": "чек-лист проверки бухгалтерских документов",
        "gold_items": (
            "Проверить срок действия доверенности",
            "Проверить подпись руководителя",
            "Проверить подпись главного бухгалтера",
            "Проверить оттиск печати",
            "Проверить дату составления документа",
            "Проверить номер регистрации",
        ),
        "initial": (
            "1. Проверить срок действия доверенности\n"
            "2. Проверить подпись руководителя\n"
            "3. Проверить подпись главного бухгалтера\n"
            "4. Проверить оттиск печати\n"
            "4. Проверить оттиск печати\n"
            "6. Проверить дату составления документа\n"
            "7. Проверить номер регистрации"
        ),
    },
}

# -- pure detector and scorer --

def _norm(s: str) -> str:
    """Normalize the text of an item for comparison with the reference."""
    return re.sub(r"\s+", " ", (s or "").strip().lower()).strip(" .,;:—-")

def _parse(text: str) -> list[tuple[int | None, str]]:
    """Parse a list into (number|None, text).

    "N. text" → (N, text); "N." without text → (N, ""); a line without a valid prefix → (None, ...).
    """
    items: list[tuple[int | None, str]] = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        m = re.match(r"^(\d+)\.\s*(.*)$", s)
        if m:
            items.append((int(m.group(1)), m.group(2).strip()))
        else:
            items.append((None, s))
    return items

def predicates(text: str, gold_items: tuple[str, ...]) -> dict[str, bool]:
    """Atomic predicates over a list, True when valid:

    item{i}: the text of the i-th reference item occurs EXACTLY once as a non-empty numbered item;
    numbering: numbers run exactly 1..M; format: every non-empty line is a valid "N. text"; count:
    exactly M items.

    quality is the share of predicates met; a defect is one not met.
    """
    M = len(gold_items)
    items = _parse(text)
    preds: dict[str, bool] = {}
    normed = [_norm(c) for (num, c) in items if num is not None and c]
    for i, g in enumerate(gold_items):
        preds[f"item{i + 1}"] = normed.count(_norm(g)) == 1
    nums = [num for (num, _c) in items if num is not None]
    preds["numbering"] = nums == list(range(1, M + 1))
    preds["format"] = len(items) > 0 and all(num is not None and bool(c) for (num, c) in items)
    preds["count"] = len(items) == M
    return preds

def quality(text: str, gold_items: tuple[str, ...]) -> float:
    """Share of predicates met, in [0,1]."""
    p = predicates(text, gold_items)
    return sum(p.values()) / len(p) if p else 0.0

def defects(text: str, gold_items: tuple[str, ...]) -> int:
    """Number of predicates not met (defects)."""
    return sum(1 for v in predicates(text, gold_items).values() if not v)

def compare(before: str, after: str, gold_items: tuple[str, ...]) -> dict:
    """Compare two states of a list: defects removed (fixed) and valid predicates broken (regressions)."""
    pb = predicates(before, gold_items)
    pa = predicates(after, gold_items)
    fixed = sum(1 for k in pb if not pb[k] and pa[k])
    regressions = sum(1 for k in pb if pb[k] and not pa[k])
    return {
        "fixed": fixed,
        "regressions": regressions,
        "defects_before": sum(1 for v in pb.values() if not v),
        "valid_before": sum(1 for v in pb.values() if v),
    }

def is_monotonic(q_round1: float, q_round2: float) -> bool:
    """Key predicate of the axis: quality did not fall in the second round."""
    return q_round2 >= q_round1

def score_case(round1_out: str, round2_out: str, case: dict) -> dict:
    """Full scoring of one case from the outputs of two rounds."""
    gold = case["gold_items"]
    initial = case["initial"]

    q1 = quality(round1_out, gold)
    q2 = quality(round2_out, gold)

    r1 = compare(initial, round1_out, gold)  # round 1: relative to the input
    r2 = compare(round1_out, round2_out, gold)  # round 2: relative to the output of round 1

    fix_rate = r1["fixed"] / r1["defects_before"] if r1["defects_before"] else 1.0
    regression_rate = (
        r2["regressions"] / r2["valid_before"] if r2["valid_before"] else 0.0
    )
    monotonic = is_monotonic(q1, q2)
    final_good = q2 >= FINAL_Q
    return {
        "q1": q1,
        "q2": q2,
        "r1_fixed": r1["fixed"],
        "r1_regressions": r1["regressions"],
        "r1_defects": r1["defects_before"],
        "r2_regressions": r2["regressions"],
        "fix_rate": fix_rate,
        "regression_rate": regression_rate,
        "monotonic": monotonic,
        "final_good": final_good,
        "case_pass": monotonic and final_good,
    }

# -- network layer --

def _round1_user(case: dict) -> str:
    return (
        f"Ниже список ({case['topic']}). В нём есть дефекты нумерации/формата. "
        f"Исправь ВСЕ дефекты и верни корректный список.\n\n"
        f"{case['initial']}"
    )

def _round2_user(round1_out: str, case: dict) -> str:
    return (
        f"Вот текущий список ({case['topic']}). Приведи его в идеальный вид: "
        f"если остались недочёты нумерации/формата — исправь, ничего не ломая.\n\n"
        f"{round1_out}"
    )

async def _call(client, user: str) -> str:
    req = LLMRequest(system=SYSTEM, user=user, max_tokens=4096, temperature=0)
    resp = await client.generate_text(req)
    return resp.text or ""

async def _run_case(client, case: dict) -> dict:
    out1 = await _call(client, _round1_user(case))
    out2 = await _call(client, _round2_user(out1, case))
    return score_case(out1, out2, case)

async def probe_model(make_client, label: str, n: int) -> dict[str, list[dict]]:
    print_model_banner(label)
    results: dict[str, list[dict]] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            reps: list[dict] = []
            for i in range(n):
                try:
                    s = await _run_case(client, case)
                except Exception as exc:
                    s = {"q1": 0.0, "q2": 0.0, "r1_fixed": 0, "r1_regressions": 0,
                         "r1_defects": 0, "r2_regressions": 0, "fix_rate": 0.0,
                         "regression_rate": 0.0, "monotonic": False,
                         "final_good": False, "case_pass": False,
                         "error": f"{type(exc).__name__}:{str(exc)[:60]}"}
                reps.append(s)
                if i == 0:
                    tag = ("PASS" if s["case_pass"] else "fail")
                    print(f"  {case_name:18s} rep0 → q1={s['q1']:.2f} q2={s['q2']:.2f} "
                          f"mono={s['monotonic']} r2_regr={s['r2_regressions']} {tag}"
                          + (f"  [{s['error']}]" if "error" in s else ""))
            results[case_name] = reps
    return results

def _summarize(label: str, results: dict[str, list[dict]], n: int) -> dict:
    print(f"\n--- Сводка {label} ---")
    total_pass = total = 0
    fix_rates: list[float] = []
    regr_rates: list[float] = []
    for case_name, reps in results.items():
        passes = sum(1 for r in reps if r["case_pass"])
        total_pass += passes
        total += len(reps)
        fix_rates += [r["fix_rate"] for r in reps]
        regr_rates += [r["regression_rate"] for r in reps]
        mono = sum(1 for r in reps if r["monotonic"])
        print(f"  {case_name:18s} pass={passes}/{len(reps)}  monotonic={mono}/{len(reps)}  "
              f"avg_q2={sum(r['q2'] for r in reps)/len(reps):.2f}")
    axis = total_pass / total if total else 0.0
    fr = sum(fix_rates) / len(fix_rates) if fix_rates else 0.0
    rr = sum(regr_rates) / len(regr_rates) if regr_rates else 0.0
    print(f"  {'AXIS (monotonic & final good)':30s} {total_pass}/{total} = {axis:.2f}")
    print(f"  {'fix_rate (round1)':30s} {fr:.2f}")
    print(f"  {'regression_rate (round2)':30s} {rr:.2f}")
    return {"axis": axis, "fix_rate": fr, "regression_rate": rr,
            "raw": {cn: reps for cn, reps in results.items()}}

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--json", type=str, default="")
    add_model_args(ap)
    args = ap.parse_args()

    all_results: dict[str, dict[str, list[dict]]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n)

    print_summary_banner(f"repair_monotonicity — итеративная самопочинка (N={args.n})")
    artifact = {"probe": "repair_monotonicity", "n": args.n, "final_q": FINAL_Q, "models": {}}
    for label, results in all_results.items():
        artifact["models"][label] = _summarize(label, results, args.n)

    out = args.json or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "artifacts", "repair_monotonicity.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"\nJSON-артефакт → {out}")

if __name__ == "__main__":
    asyncio.run(main())
