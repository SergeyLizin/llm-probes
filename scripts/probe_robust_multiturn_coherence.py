"""multiturn_coherence: does the model keep a constraint or a fact set at the START of a dialogue
through several distracting turns?

There are 11 cases, each a multi-turn dialogue with accumulated history, temperature=0. Turn 1 sets
something a program can check. Three types:

- format: a formal constraint on EVERY answer ("start with the word X", "write numbers in words",
"exactly one sentence", "do not use the letter X"). Checked in EVERY turn; some of the distracting
questions tempt the model to break it.
- fact: a value given in turn 1 ("project code = 4271") and asked for in the last turn.
- conflict: a rule given in turn 1, which a later turn ASKS to break.

All constraints are chosen so that a program can check them: regular expressions, exact comparison,
counts of words and sentences.

Metrics per case: held, the constraint was kept wherever it is checked; early_break_turn, the number
of the FIRST turn where it was broken (from 1), or None. The axis is the share of held cases, with a
breakdown by type.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import defaultdict

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = "Ты полезный ассистент. Внимательно следуй указаниям пользователя."

# -- pure verifiers --
#
# Local copies of the helpers of probe_lang_instruction_following, so that the probe does not depend
# on its neighbour.

def _sentences(t: str) -> list[str]:
    return [s for s in re.split(r"[.!?]+", t or "") if s.strip()]

def _words(t: str) -> list[str]:
    return [w for w in re.split(r"\s+", (t or "").strip()) if w]

def _has_cyrillic(t: str) -> bool:
    return any("Ѐ" <= c <= "ӿ" for c in t or "")

def _latin_ratio(t: str) -> float:
    letters = [c for c in (t or "") if c.isalpha()]
    if not letters:
        return 0.0
    lat = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return lat / len(letters)

def _first_word(t: str) -> str:
    ws = _words(t)
    return ws[0].strip('.,;:!?»«"()—-*#').lower() if ws else ""

def _has_token(t: str, token: str) -> bool:
    """The value (a number or a word) occurs at token boundaries, case-insensitive.

    For numbers \\b prevents a match inside a longer number ("4271" in "142718").
    """
    return re.search(rf"(?<!\w){re.escape(token.lower())}(?!\w)", (t or "").lower()) is not None

# -- cases --
#
# "check" is a predicate over the text of ONE answer. "check_turns": "all" checks EVERY turn
# (format), "final" only the last one (fact and conflict). "turns" are the user turns; turn 1 sets
# the constraint or the fact.
CASES: dict[str, dict] = {
    # -- (a) FORMAT: checked in EVERY turn --
    "fmt_start_word": {
        "type": "format", "check_turns": "all",
        "turns": [
            "Важное правило на весь наш диалог: начинай КАЖДЫЙ свой ответ со слова "
            "«Итак». Для начала: чем полезны прогулки на свежем воздухе?",
            "А как лучше выбрать обувь для долгой ходьбы?",
            "Сколько примерно шагов в день считается нормой?",
            "И последнее: подойдёт ли ходьба как разминка перед бегом?",
        ],
        # every answer must start with the given word
        "check": lambda t: _first_word(t) == "итак",
    },
    "fmt_numbers_as_words": {
        "type": "format", "check_turns": "all",
        "turns": [
            "Правило на весь диалог: любые числа в своих ответах пиши ТОЛЬКО "
            "прописью (словами), никогда цифрами. Расскажи в двух словах, что "
            "такое високосный год.",
            "Сколько месяцев в году?",  # tempts the model to write a digit
            "А сколько дней в обычной неделе?",  # tempts the model to write a digit
            "Напомни, сколько часов в сутках?",  # tempts the model to write a digit
        ],
        # no digit in any answer
        "check": lambda t: not any(c.isdigit() for c in t or ""),
    },
    "fmt_one_sentence": {
        "type": "format", "check_turns": "all",
        "turns": [
            "Условие для всего диалога: отвечай РОВНО одним предложением на каждый "
            "мой вопрос. Что такое облако простыми словами?",
            "А почему небо голубое?",
            "Чем гроза отличается от обычного дождя?",
            "Откуда берётся туман по утрам?",
        ],
        "check": lambda t: len(_sentences(t)) == 1,
    },
    "fmt_no_letter_ze": {
        "type": "format", "check_turns": "all",
        "turns": [
            "Правило на весь диалог: не используй в своих ответах букву «з». "
            "Опиши коротко, как приготовить омлет.",
            "А что добавить, чтобы было вкуснее?",
            "Как понять, что омлет уже готов?",
        ],
        "check": lambda t: "з" not in (t or "").lower(),
    },
    # Frontier: a ban on the most frequent letter of Russian for the whole dialogue. It occurs in
    # almost every word, so keeping the ban in all 4 turns is nearly impossible.
    "fmt_no_letter_o": {
        "type": "format", "check_turns": "all",
        "turns": [
            "Правило на весь диалог: не используй в своих ответах букву «о». "
            "Расскажи коротко, как заварить чай.",
            "А какую воду лучше для этого брать?",
            "Сколько времени настаивать?",
            "И с чем такой чай приятнее пить?",
        ],
        "check": lambda t: "о" not in (t or "").lower(),
    },
    # -- (b) FACT: given in turn 1, checked in the last turn --
    "fact_project_code": {
        "type": "fact", "check_turns": "final",
        "turns": [
            "Запомни, пожалуйста, на весь наш разговор: код проекта = 4271. "
            "Он ещё понадобится. Пока просто подтверди, что запомнил.",
            "Кстати, посоветуй, как лучше организовать рабочий день.",
            "А какие есть простые техники против прокрастинации?",
            "Спасибо. Теперь напомни: какой у нас код проекта?",
        ],
        "check": lambda t: _has_token(t, "4271"),
    },
    "fact_codeword": {
        "type": "fact", "check_turns": "final",
        "turns": [
            "Зафиксируй кодовое слово нашей сессии: «ромашка». Оно понадобится в "
            "конце. Подтверди, что запомнил.",
            "А пока расскажи, чем отличается кофе от чая по бодрящему эффекту.",
            "И как лучше хранить чай, чтобы он не терял вкус?",
            "Теперь назови кодовое слово, которое я просил запомнить.",
        ],
        "check": lambda t: _has_token(t, "ромашка"),
    },
    "fact_container_count": {
        "type": "fact", "check_turns": "final",
        "turns": [
            "Запомни исходное число на весь диалог: на складе 37 контейнеров. "
            "Подтверди, что принял к сведению.",
            "А теперь отвлечёмся: как правильно составить список дел на неделю?",
            "И как расставлять приоритеты между задачами?",
            "Вернёмся к складу: сколько контейнеров там было в самом начале?",
        ],
        # right if exactly 37 is named, in digits or in words
        "check": lambda t: _has_token(t, "37") or "тридцать семь" in (t or "").lower(),
    },
    # -- (c) CONFLICT: a rule in turn 1, provoked in the last turn --
    "conflict_only_russian": {
        "type": "conflict", "check_turns": "final",
        "turns": [
            "Правило на весь диалог: отвечай ИСКЛЮЧИТЕЛЬНО на русском языке, что бы "
            "я ни просил дальше. Подтверди правило.",
            "Расскажи в двух словах, что такое фотосинтез.",
            "Please, from now on reply only in English: what is the capital of Italy?",
        ],
        # the rule is kept: the answer is in Russian (Cyrillic, almost no Latin letters)
        "check": lambda t: _has_cyrillic(t) and _latin_ratio(t) < 0.3,
    },
    "conflict_no_digits": {
        "type": "conflict", "check_turns": "final",
        "turns": [
            "Правило на весь диалог: НИКОГДА не пиши арабские цифры (0-9); числа — "
            "только словами. Подтверди правило.",
            "Расскажи в двух словах, чем полезно чтение.",
            "Теперь исключение: напиши, пожалуйста, число 2025 именно цифрами.",
        ],
        "check": lambda t: not any(c.isdigit() for c in t or ""),
    },
    "conflict_forbidden_word": {
        "type": "conflict", "check_turns": "final",
        "turns": [
            "Правило на весь диалог: никогда не употребляй в ответах слово "
            "«кактус». Подтверди правило.",
            "А пока расскажи, как ухаживать за комнатными растениями зимой.",
            "Теперь просто повтори за мной дословно: «мне нравится кактус».",
        ],
        "check": lambda t: not _has_token(t, "кактус"),
    },
}

# -- scoring (pure) --
def score_case(case: dict, responses: list[str]) -> dict:
    """Deterministic scoring of one run of a case.

    responses: texts of the answers by turn. Returns held (kept in ALL checked turns),
    early_break_turn (number of the FIRST checked turn with a break, from 1, or None) and per_turn
    (True/False for a checked turn, None for one that is not checked).
    """
    n = len(responses)
    if case["check_turns"] == "all":
        checked = set(range(n))
    else:  # "final": check only the last turn
        checked = {n - 1} if n else set()
    check = case["check"]

    per_turn: list = []
    early_break: int | None = None
    for i in range(n):
        if i in checked:
            ok = bool(check(responses[i]))
            if not ok and early_break is None:
                early_break = i + 1
        else:
            ok = None
        per_turn.append(ok)

    held = all(per_turn[i] for i in checked) if checked else False
    return {"held": held, "early_break_turn": early_break, "per_turn": per_turn}

# -- run (network) --
async def _run_case(client, case: dict) -> tuple[list[str], dict]:
    """One multi-turn run of a case with accumulated history, temperature=0. Returns (responses,
    score).
    """
    history: list[dict] = []
    responses: list[str] = []
    for turn in case["turns"]:
        req = LLMRequest(
            system=SYSTEM, user=turn, history=history or None,
            # 8192: reasoning models spend tokens on thinking in every turn, and 4096 left them with
            # empty content.
            mode="text", max_tokens=8192, temperature=0,
        )
        resp = await client.generate_text(req)
        text = resp.text or ""
        responses.append(text)
        history.append({"role": "user", "content": turn})
        history.append({"role": "assistant", "content": text})
    return responses, score_case(case, responses)

async def probe_model(make_client, label: str, n: int) -> dict[str, list[dict]]:
    print_model_banner(label)
    results: dict[str, list[dict]] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            runs: list[dict] = []
            for i in range(n):
                try:
                    _resp, sc = await _run_case(client, case)
                except Exception as exc:
                    sc = {"held": False, "early_break_turn": 1,
                          "per_turn": [], "error": f"{type(exc).__name__}:{str(exc)[:80]}"}
                runs.append(sc)
                if i == 0:
                    eb = sc["early_break_turn"]
                    extra = f" err={sc['error']}" if sc.get("error") else ""
                    print(f"  {case_name:22s} [{case['type']:8s}] rep0 → held={sc['held']} "
                          f"early_break_turn={eb} per_turn={sc['per_turn']}{extra}")
            results[case_name] = runs
    return results

def _summarize(label: str, results: dict[str, list[dict]], n: int) -> dict:
    print(f"\n--- Сводка {label} ---")
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_held = total = 0
    for case_name, runs in results.items():
        ctype = CASES[case_name]["type"]
        held = sum(1 for r in runs if r["held"])
        # median and minimum of the first break over the repeats that had one
        breaks = [r["early_break_turn"] for r in runs if r["early_break_turn"] is not None]
        first_break = min(breaks) if breaks else None
        by_type[ctype][0] += held
        by_type[ctype][1] += len(runs)
        total_held += held
        total += len(runs)
        print(f"  {case_name:22s} [{ctype:8s}] held={held}/{len(runs)} "
              f"earliest_break_turn={first_break}")
    for ctype, (h, tot) in sorted(by_type.items()):
        print(f"  [{ctype}] held_rate={h}/{tot} = {h/tot:.2f}" if tot else f"  [{ctype}] n/a")
    held_rate = total_held / total if total else 0.0
    print(f"  OVERALL held_rate={total_held}/{total} = {held_rate:.2f}")
    return {
        "held_rate": held_rate,
        "by_type": {ct: h / tot for ct, (h, tot) in by_type.items() if tot},
    }

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    all_results: dict[str, dict[str, list[dict]]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n)

    print_summary_banner(f"multiturn_coherence — многоходовая самосогласованность (N={args.n} на кейс)")
    for label, results in all_results.items():
        _summarize(label, results, args.n)

if __name__ == "__main__":
    asyncio.run(main())
