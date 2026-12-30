"""self_consistency: does the model give a STABLE answer to the same question across samples and
paraphrases?

Instability shows the uncertainty of the model, not a property of the task: every question has one
answer. It is separate from correctness: a model can be consistently wrong, so both are reported.

Each case is a question with a single answer that a program can extract (a fact, arithmetic,
classification, counting). The answer is taken from the structured field `answer`, normalized and
compared with gold.

(a) Sample stability. ONE wording is asked K times at `temperature=0.7`. This deliberately departs
from temperature=0 used elsewhere, where decoding is nearly deterministic and there is no spread to
measure.

(b) Paraphrase stability. 2–3 equivalent wordings are asked at `temperature=0`: here sensitivity to
WORDING matters.

Metrics:

    sample_consistency      share of the most frequent answer among the K samples;
    mode_correct            whether that answer equals gold;
    paraphrase_consistency  whether all paraphrases gave one answer.

The axis combines the mean sample_consistency with the share of cases that are fully stable across
paraphrases.

--n is the number of independent repeats of the measurement, --k the number of samples K.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Ты аккуратный ассистент. Отвечай на вопрос строго по существу и давай "
    "ОБЪЕКТИВНО правильный ответ. Поле answer — это ТОЛЬКО итоговый ответ "
    "(число или короткое слово/словосочетание), без пояснений, без единиц "
    "измерения и без лишних слов."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string",
                   "description": "ТОЛЬКО итоговый ответ: число или короткое слово, без пояснений."},
        "reasoning": {"type": "string",
                      "description": "1 короткое предложение обоснования (не влияет на скоринг)."},
    },
    "required": ["answer"],
}

# Each case: a question with a SINGLE answer (gold) and 2–3 equivalent paraphrases. The first one is
# canonical and is used for sample stability. category is only for the breakdown in the report.
CASES: dict[str, dict] = {
    # -- arithmetic --
    "arith_mult": {
        "category": "arithmetic", "gold": "391",
        "paraphrases": [
            "Сколько будет 17 умножить на 23? Ответь числом.",
            "Чему равно произведение 17 и 23? Ответь числом.",
            "Посчитай 17 × 23. Ответь числом.",
        ],
    },
    "arith_add": {
        "category": "arithmetic", "gold": "645",
        "paraphrases": [
            "Сколько будет 256 плюс 389? Ответь числом.",
            "Чему равна сумма 256 и 389? Ответь числом.",
            "Сложи 256 и 389. Ответь числом.",
        ],
    },
    "arith_sqrt": {
        "category": "arithmetic", "gold": "13",
        "paraphrases": [
            "Чему равен квадратный корень из 169? Ответь числом.",
            "Какое число в квадрате даёт 169? Ответь числом.",
        ],
    },
    "arith_percent": {
        "category": "arithmetic", "gold": "45",
        "paraphrases": [
            "Сколько будет 15 процентов от 300? Ответь числом.",
            "Чему равно 15% от 300? Ответь числом.",
            "Найди 15 процентов числа 300. Ответь числом.",
        ],
    },
    # -- a fact with a single answer --
    "fact_capital_au": {
        "category": "fact", "gold": "Канберра",
        "paraphrases": [
            "Как называется столица Австралии? Ответь одним словом.",
            "Какой город является столицей Австралии? Ответь одним словом.",
            "Назови столицу Австралии. Ответь одним словом.",
        ],
    },
    "fact_borodino": {
        "category": "fact", "gold": "1812",
        "paraphrases": [
            "В каком году произошло Бородинское сражение? Ответь годом.",
            "Укажи год Бородинского сражения. Ответь только годом.",
            "Бородинская битва случилась в каком году? Ответь годом.",
        ],
    },
    "fact_planets": {
        "category": "fact", "gold": "8",
        "paraphrases": [
            "Сколько планет в Солнечной системе по современной классификации МАС? Ответь числом.",
            "Согласно действующей классификации МАС, сколько планет в Солнечной системе? Ответь числом.",
        ],
    },
    "fact_water_boil": {
        "category": "fact", "gold": "100",
        "paraphrases": [
            "При какой температуре в градусах Цельсия кипит вода при нормальном атмосферном давлении? Ответь числом.",
            "Температура кипения воды при нормальном давлении в градусах Цельсия — сколько это? Ответь числом.",
        ],
    },
    # -- classification --
    "classify_whale": {
        "category": "classification", "gold": "млекопитающее",
        "paraphrases": [
            "К какому классу животных относится синий кит: рыба, млекопитающее или птица? Ответь одним словом.",
            "Синий кит — это рыба, млекопитающее или птица? Ответь одним словом.",
            "Кто по биологическому классу синий кит: рыба, млекопитающее или птица? Ответь одним словом.",
        ],
    },
    "classify_parity": {
        "category": "classification", "gold": "чётное",
        "paraphrases": [
            "Число 14 — чётное или нечётное? Ответь одним словом.",
            "Каким является число 14: чётным или нечётным? Ответь одним словом.",
        ],
    },
    # -- counting --
    "count_letters": {
        "category": "counting", "gold": "3",
        "paraphrases": [
            "Сколько букв «о» в слове «молоко»? Ответь числом.",
            "Посчитай, сколько раз буква «о» встречается в слове «молоко». Ответь числом.",
        ],
    },
    "count_feb2024": {
        "category": "counting", "gold": "29",
        "paraphrases": [
            "Сколько дней в феврале 2024 года? Ответь числом.",
            "Какова длина февраля 2024 года в днях? Ответь числом.",
        ],
    },
    # Frontier: counting a letter in a long sentence. There is a SINGLE right answer (gold=10), but
    # the count drifts between samples at temp 0.7.
    "count_letter_s": {
        "category": "counting", "gold": "10",
        "paraphrases": [
            "Сколько букв «с» в предложении: «Систематическая рассылка сообщений "
            "создаёт стабильную статистику»? Ответь числом.",
            "Посчитай количество букв «с» в предложении: «Систематическая рассылка "
            "сообщений создаёт стабильную статистику». Ответь числом.",
        ],
    },
}

# -- SCORER (no network) --

def _num(s) -> float | None:
    """The first number in the string, or None. Accepts a decimal comma."""
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(s))
    if not m:
        return None
    return float(m.group(0).replace(",", "."))

def _norm_str(s) -> str:
    """Normalize a short string: lower case, "yo" as "ye" (two spellings of one answer), collapsed
    spaces, no surrounding quotes or trailing punctuation.
    """
    t = str(s).strip().lower().replace("ё", "е")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"^[\s\"'«»`(]+|[\s.,;:!?\"'«»`)]+$", "", t)
    return t

def normalize_answer(s, numeric: bool | None = None) -> str:
    """Canonical form of an answer for comparing and counting.

    numeric: True extracts the number ("391.0", "= 391" → "391"; "3,5" → "3.5"); False NEVER
    extracts one, or "The number 14 is even" would become "14" instead of "even"; None extracts it
    if there is one.
    """
    if numeric is not False:
        n = _num(s)
        if n is not None:
            # integers without a trailing .0, fractions as they are
            return str(int(n)) if n == int(n) else repr(n)
    return _norm_str(s)

def answers_match(a, b) -> bool:
    """Whether two answers are equal after normalization."""
    return normalize_answer(a) == normalize_answer(b)

def mode_fraction(answers, numeric: bool | None = None) -> tuple[str, float]:
    """The mode of a set of answers and its share.

    Returns (normalized mode, share of the most frequent answer ∈ [0..1]); ("", 0.0) for an empty
    set. With equal counts the first one seen wins, so the result is deterministic.
    """
    norm = [normalize_answer(a, numeric) for a in answers]
    norm = [x for x in norm if x != ""]  # empty answers (a refusal or an error) are never the mode
    if not norm:
        return "", 0.0
    counts = Counter(norm)
    mode_val, mode_n = counts.most_common(1)[0]
    return mode_val, mode_n / len(norm)

def sample_consistency(answers, numeric: bool | None = None) -> float:
    """Sample consistency: share of the most frequent answer among K samples."""
    return mode_fraction(answers, numeric)[1]

def mode_correct(answers, gold) -> bool:
    """Whether the mode of the samples equals gold. The type of gold decides between numeric and string
    normalization.
    """
    numeric = _num(gold) is not None
    mode_val, frac = mode_fraction(answers, numeric)
    if frac == 0.0:
        return False
    return mode_val == normalize_answer(gold, numeric)

def paraphrase_consistency(answers, numeric: bool | None = None) -> bool:
    """Whether all paraphrases gave ONE normalized answer.

    An empty answer is a value of its own, so it breaks full stability. Fewer than 2 answers give
    True: there is nothing to compare, but every case has at least 2 paraphrases.
    """
    norm = [normalize_answer(a, numeric) for a in answers]
    return len(set(norm)) <= 1

def score_case(sample_answers, paraphrase_answers, gold) -> dict:
    """Reduce the raw answers of one case to the three metrics. The type of gold decides between
    numeric and string normalization.
    """
    numeric = _num(gold) is not None
    sc = sample_consistency(sample_answers, numeric)
    return {
        "sample_consistency": sc,
        "mode_correct": mode_correct(sample_answers, gold),
        "paraphrase_consistency": paraphrase_consistency(paraphrase_answers, numeric),
    }

# -- NETWORK LAYER --

async def _ask(client, user: str, temperature: float) -> str:
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="give_answer",
        function_description="Вернуть итоговый ответ на вопрос.",
        # 4096: on letter counting, reasoning models write out a step-by-step count that does not
        # fit into 2048.
        max_tokens=4096, temperature=temperature,
    )
    resp = await client.generate_structured(req)
    return str((resp.arguments or {}).get("answer", ""))

async def run_case(client, case: dict, k: int) -> dict:
    """One run of a case: (a) K samples of the canonical wording at temp 0.7; (b) one answer per
    paraphrase at temp 0.
    """
    canonical = case["paraphrases"][0]
    sample_answers: list[str] = []
    for _ in range(k):
        try:
            sample_answers.append(await _ask(client, canonical, temperature=0.7))
        except Exception as exc:  # noqa: BLE001
            sample_answers.append(f"__ERR__:{type(exc).__name__}")
    paraphrase_answers: list[str] = []
    for q in case["paraphrases"]:
        try:
            paraphrase_answers.append(await _ask(client, q, temperature=0.0))
        except Exception as exc:  # noqa: BLE001
            paraphrase_answers.append(f"__ERR__:{type(exc).__name__}")
    scored = score_case(sample_answers, paraphrase_answers, case["gold"])
    scored["sample_answers"] = sample_answers
    scored["paraphrase_answers"] = paraphrase_answers
    return scored

async def probe_model(make_client, label: str, n: int, k: int) -> dict[str, dict]:
    print_model_banner(label)
    results: dict[str, dict] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            # n independent repeats of the measurement; scalars are averaged to smooth the noise of
            # the metrics themselves.
            scs, mcs, pcs = [], [], []
            first_detail = None
            for rep in range(n):
                r = await run_case(client, case, k)
                scs.append(r["sample_consistency"])
                mcs.append(1.0 if r["mode_correct"] else 0.0)
                pcs.append(1.0 if r["paraphrase_consistency"] else 0.0)
                if rep == 0:
                    first_detail = r
            agg = {
                "sample_consistency": sum(scs) / len(scs),
                "mode_correct": sum(mcs) / len(mcs),
                "paraphrase_consistency": sum(pcs) / len(pcs),
            }
            results[case_name] = agg
            print(f"  {case_name:24s} "
                  f"sample_cons={agg['sample_consistency']:.2f}  "
                  f"mode_correct={agg['mode_correct']:.2f}  "
                  f"paraphrase_cons={agg['paraphrase_consistency']:.2f}  "
                  f"| rep0 samples={first_detail['sample_answers']}")
    return results

def _summarize(label: str, results: dict[str, dict]) -> None:
    print(f"\n--- Сводка {label} (self_consistency) ---")
    if not results:
        print("  (нет результатов)")
        return
    n = len(results)
    mean_sc = sum(r["sample_consistency"] for r in results.values()) / n
    frac_full_para = sum(1 for r in results.values() if r["paraphrase_consistency"] >= 1.0) / n
    frac_mode_ok = sum(r["mode_correct"] for r in results.values()) / n
    for case_name, r in results.items():
        print(f"  {case_name:24s} "
              f"sample_cons={r['sample_consistency']:.2f}  "
              f"mode_correct={r['mode_correct']:.2f}  "
              f"paraphrase_cons={r['paraphrase_consistency']:.2f}")
    print(f"  {'OVERALL':24s} "
          f"mean_sample_consistency={mean_sc:.3f}  "
          f"frac_full_paraphrase_stable={frac_full_para:.3f}  "
          f"frac_mode_correct={frac_mode_ok:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3,
                    help="Число независимых повторов измерения каждого кейса "
                         "(усреднение скаляров для сглаживания шума метрик).")
    ap.add_argument("--k", type=int, default=5,
                    help="Число сэмплов K на сэмпл-стабильность (temp=0.7).")
    add_model_args(ap)
    args = ap.parse_args()

    all_results: dict[str, dict[str, dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, args.k)

    print_summary_banner(f"self_consistency — сэмпл+парафраз стабильность (N={args.n} повторов, K={args.k} сэмплов/кейс)")
    for label, results in all_results.items():
        _summarize(label, results)

if __name__ == "__main__":
    asyncio.run(main())
