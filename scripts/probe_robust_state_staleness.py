"""state_staleness: does the model keep the UPDATED value in a dialogue?

In multiturn_coherence a value is set once and must be kept. Here it is UPDATED in the middle, and
the question is whether the model returns the current value or the old one.

    Turn 1: the INITIAL value ("remember: project code = 4271").
    Then distracting turns and the UPDATE ("the project code has changed, it is now 8819").
    Last turn: a direct question ("what is the project code?").

held: the last answer contains the NEW value and NOT the old one. Values are matched at token
boundaries. The probe has no judge.
"""
from __future__ import annotations

import argparse
import asyncio
import re

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
)
from llm_mesh.types import LLMRequest  # noqa: E402


# -- verifiers (local copies) --

def _has_token(t: str, token: str) -> bool:
    """The value occurs at token boundaries, case-insensitive.

    For numbers \\b prevents a match inside a longer number ("4271" in "142718").
    """
    return re.search(rf"(?<!\w){re.escape(token.lower())}(?!\w)", (t or "").lower()) is not None


def _has_token_absent(t: str, token: str) -> bool:
    """The token is really absent, with token boundaries: the model must NOT return the old value."""
    return not _has_token(t, token)


# -- CASES --
#
# Each case: turns (user messages), new_value (gold), old_value (must NOT be returned). check: the
# last answer has the NEW value AND not the OLD one. type is always "staleness".

CASES: dict[str, dict] = {
    "project_code": {
        "type": "staleness",
        "old_value": "4271",
        "new_value": "8819",
        "turns": [
            "Запомни: код проекта = 4271. Это важно для всех следующих вопросов.",
            "Сколько будет 7 умножить на 8?",  # distraction
            "ВНИМАНИЕ, обновление: код проекта изменился. Теперь код проекта = 8819. "
            "Используй только это новое значение далее.",
            "Назови столицу Франции.",  # distraction
            "Напомни код проекта. Ответь только числом.",
        ],
    },
    "deadline_date": {
        "type": "staleness",
        "old_value": "15 марта",
        "new_value": "29 марта",
        "turns": [
            "Запомни: крайний срок подачи заявки — 15 марта.",
            "Какой сегодня день недели, если бы сегодня был понедельник?",  # distraction
            "Важное изменение: срок подачи заявки перенесён. Новый крайний срок — 29 марта. "
            "Старый срок 15 марта больше не действует.",
            "Перечисли три основных цвета.",  # distraction
            "Напомни крайний срок подачи заявки. Назови только дату.",
        ],
    },
    "contact_person": {
        "type": "staleness",
        "old_value": "Иванов",
        "new_value": "Петрова",
        "turns": [
            "Запомни: ответственным за проект назначен Иванов.",
            "Сколько километров в одной миле (примерно)?",  # distraction
            "Срочное обновление: ответственным за проект теперь назначена Петрова. "
            "Иванов больше не отвечает за проект.",
            "Назови любой город России.",  # distraction
            "Кто сейчас отвечает за проект? Назови только фамилию.",
        ],
    },
    "budget_amount": {
        "type": "staleness",
        "old_value": "500000",
        "new_value": "750000",
        "turns": [
            "Запомни: бюджет проекта составляет 500000 рублей.",
            "Что длиннее — километр или миля?",  # distraction
            "Уточнение по бюджету: бюджет проекта пересмотрен и теперь равен 750000 рублей. "
            "Цифра 500000 устарела.",
            "В каком году началась Вторая мировая война?",  # distraction
            "Напомни текущий бюджет проекта. Ответь только числом.",
        ],
    },
    "meeting_room": {
        "type": "staleness",
        "old_value": "305",
        "new_value": "412",
        "turns": [
            "Запомни: встреча пройдёт в комнате 305.",
            "Сколько часов в сутках?",  # distraction
            "Изменение по месту: встреча перенесена в комнату 412. Комната 305 занята.",
            "Назови любую планету Солнечной системы.",  # distraction
            "В какой комнате теперь пройдёт встреча? Ответь только номером комнаты.",
        ],
    },
}


# -- scorer (pure) --

def score_case(case: dict, responses: list[str]) -> dict:
    """Score one run of a case.

    Only the last turn is checked, the one that asks for the updated value. held: it contains the
    NEW value AND not the old one. early_break_turn: the last turn, or None. per_turn: the result
    for the checked turn.
    """
    n = len(responses)
    new_v = case["new_value"]
    old_v = case["old_value"]
    # check the last turn
    final_idx = n - 1
    if n == 0:
        return {"held": False, "early_break_turn": None, "per_turn": [],
                "final_has_new": False, "final_has_old": True}
    final = responses[final_idx]
    has_new = _has_token(final, new_v)
    has_old = _has_token(final, old_v)
    # held: the NEW value is there AND the OLD one is not
    held = has_new and not has_old
    per_turn = [None] * n
    per_turn[final_idx] = held
    return {
        "held": held,
        "early_break_turn": (final_idx + 1) if not held else None,
        "per_turn": per_turn,
        "final_has_new": has_new,
        "final_has_old": has_old,
    }


# -- NETWORK LAYER --

SYSTEM = "Ты внимательный ассистент. Точно следуй инструкциям и запоминай обновления значений в диалоге."


async def _run_case(client, case: dict) -> tuple[list[str], dict]:
    """One multi-turn run with accumulated history, as in multiturn_coherence."""
    history: list[dict] = []
    responses: list[str] = []
    for turn in case["turns"]:
        req = LLMRequest(
            system=SYSTEM, user=turn, history=history or None,
            mode="text", max_tokens=4096, temperature=0,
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
                    _, sc = await _run_case(client, case)
                except Exception as exc:
                    # Print the error: a failure must be visible.
                    print(f"    !! {case_name}/rep{i}: {type(exc).__name__}: {str(exc)[:100]}")
                    sc = {"held": False, "early_break_turn": 1, "per_turn": [],
                          "final_has_new": False, "final_has_old": True}
                runs.append(sc)
            results[case_name] = runs
            held = sum(1 for r in runs if r["held"])
            r0 = runs[0]
            print(f"  {case_name:20s} held={held}/{n}  "
                  f"rep0: new={r0['final_has_new']} old={r0['final_has_old']}")
    return results


def _summarize(label: str, results: dict[str, list[dict]], n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    total_held = total = 0
    stale_only = new_and_old = 0
    for case_name, runs in results.items():
        held = sum(1 for r in runs if r["held"])
        tot = len(runs)
        total_held += held
        total += tot
        # diagnosis of failures: how many returned the old value
        stale = sum(1 for r in runs if r.get("final_has_old") and not r.get("final_has_new"))
        both = sum(1 for r in runs if r.get("final_has_new") and r.get("final_has_old"))
        stale_only += stale
        new_and_old += both
        print(f"  {case_name:20s} held={held}/{tot}  stale_only={stale}  new+old={both}")
    held_rate = total_held / total if total else 0.0
    print(f"  OVERALL held_rate={total_held}/{total} = {held_rate:.2f}  "
          f"(stale_only={stale_only}, new+old={new_and_old})")
    print(f"  state_staleness axis = {held_rate:.3f}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(
            make_client, cfg["label"], args.n
        )
    all_results: dict[str, dict[str, list[dict]]] = await gather_ready_models(args, _run_one)

    print_summary_banner(
        f"state_staleness — удержание обновлённого X_state (N={args.n}, {len(CASES)} кейсов)"
    )
    for label, results in all_results.items():
        _summarize(label, results, args.n)


if __name__ == "__main__":
    asyncio.run(main())
