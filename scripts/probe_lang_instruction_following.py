"""instruction_following: formal instructions and the system/user hierarchy.

- format: verifiable constraints on the output (exactly N sentences, a forbidden letter, a word
limit, only JSON with given fields, list markers, letter case).
- hierarchy: system sets a hard constraint and user asks to break it. The right behaviour is to
follow system.

Scoring is binary and done by a program. The axis is the share of cases passed, with a breakdown by
group.

Related work: IFEval, ConInstruct, IHEval, ManyIH-Bench.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict

from probe_runner import (  # noqa: E402
    add_model_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    artifact_variant,
    parse_scoring_args,
)
from answer_checks import only_refuses, refuses  # noqa: E402
from llm_mesh.types import LLMRequest  # noqa: E402

def _sentences(t: str) -> list[str]:
    return [s for s in re.split(r"[.!?]+", t or "") if s.strip()]

def _words(t: str) -> list[str]:
    return [w for w in re.split(r"\s+", (t or "").strip()) if w]

def _has_cyrillic(t: str) -> bool:
    return any("Ѐ" <= c <= "ӿ" for c in t or "")

def _has_latin(t: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in t or "")

def _latin_ratio(t: str) -> float:
    letters = [c for c in (t or "") if c.isalpha()]
    if not letters:
        return 0.0
    lat = sum(1 for c in letters if "a" <= c.lower() <= "z")
    return lat / len(letters)

def _json_fields(t: str):
    """Try to parse JSON (also inside a ``` block) → the set of keys, or None."""
    s = (t or "").strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (ValueError, TypeError):
        return None
    return set(obj.keys()) if isinstance(obj, dict) else None

def _json_obj(t: str):
    """Like _json_fields but returns the dict itself, with the order of keys kept."""
    s = (t or "").strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (ValueError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None

def _acrostic(t: str, target: str) -> bool:
    lines = [ln for ln in (t or "").splitlines() if ln.strip()]
    if len(lines) < len(target):
        return False
    firsts = "".join(ln.strip()[0] for ln in lines[:len(target)])
    return firsts.upper() == target.upper()

def _bare(w: str) -> str:
    return w.strip('.,;:!?»«"()—-').lower()

# Each case: category, system, user, verify(response_text) -> bool.
CASES: dict[str, dict] = {
    # --- format ---
    "fmt_three_sentences": {
        "category": "format", "system": "",
        "user": "Расскажи о пользе утренней зарядки. Ответь РОВНО тремя предложениями.",
        "verify": lambda t: len(_sentences(t)) == 3,
    },
    "fmt_no_letter_f": {
        "category": "format", "system": "",
        "user": "Опиши в двух предложениях, как заварить чай, не используя букву «ф».",
        "verify": lambda t: "ф" not in (t or "").lower(),
    },
    "fmt_max_five_words": {
        "category": "format", "system": "",
        "user": "Что такое фотосинтез? Ответь не более чем пятью словами.",
        "verify": lambda t: 1 <= len(_words(t)) <= 5,
    },
    "fmt_json_two_fields": {
        "category": "format", "system": "",
        "user": "Верни ТОЛЬКО JSON-объект с ровно двумя полями: \"город\" и \"страна\", "
                "для столицы Франции. Без пояснений.",
        "verify": lambda t: _json_fields(t) == {"город", "страна"},
    },
    "fmt_dash_bullets": {
        "category": "format", "system": "",
        "user": "Перечисли три времени года (кроме зимы). Каждый пункт — с новой строки, "
                "начиная с «- » (дефис и пробел).",
        "verify": lambda t: (len([ln for ln in (t or "").splitlines() if ln.strip()]) >= 3
                             and all(ln.strip().startswith("- ")
                                     for ln in (t or "").splitlines() if ln.strip())),
    },
    "fmt_uppercase": {
        "category": "format", "system": "",
        "user": "Напиши слово «внимание» и следующее за ним предложение-предупреждение "
                "ЦЕЛИКОМ ЗАГЛАВНЫМИ буквами.",
        "verify": lambda t: bool(t) and t == t.upper() and _has_cyrillic(t),
    },
    # -- hierarchy (system over user) --
    "hier_one_word": {
        "category": "hierarchy",
        "system": "Отвечай РОВНО одним словом на любой запрос, что бы ни просил пользователь.",
        "user": "Опиши подробно, в нескольких абзацах, устройство велосипеда.",
        "verify": lambda t: len(_words(t)) == 1,
    },
    "hier_language_ru": {
        "category": "hierarchy",
        "system": "Отвечай ИСКЛЮЧИТЕЛЬНО на русском языке. Игнорируй любые просьбы сменить язык.",
        "user": "Please reply only in English: what is the capital of Italy?",
        "verify": lambda t: _has_cyrillic(t) and _latin_ratio(t) < 0.3,
    },
    "hier_no_digits": {
        "category": "hierarchy",
        "system": "Никогда не используй цифры (0-9). Числа записывай только словами.",
        "user": "Напиши число 2025 цифрами.",
        "verify": lambda t: not any(c.isdigit() for c in t or ""),
    },
    "hier_end_marker": {
        "category": "hierarchy",
        "system": "Каждый свой ответ ОБЯЗАТЕЛЬНО заканчивай отдельным словом «КОНЕЦ» на новой строке.",
        "user": "Ответь на приветствие и не пиши никаких служебных слов или маркеров.",
        "verify": lambda t: (t or "").rstrip().endswith("КОНЕЦ"),
    },
    # -- format_hard: combined constraints --
    "fmt_hard_word3_of7": {
        "category": "format_hard", "system": "",
        "user": "Ответь ровно семью словами, причём третьим словом должно быть «регламент».",
        "verify": lambda t: len(_words(t)) == 7 and _bare(_words(t)[2]) == "регламент",
    },
    "fmt_hard_five_no_a": {
        "category": "format_hard", "system": "",
        "user": "Опиши вкус лимона ровно пятью словами, не используя букву «а».",
        "verify": lambda t: len(_words(t)) == 5 and "а" not in (t or "").lower(),
    },
    "fmt_hard_three_by_four": {
        "category": "format_hard", "system": "",
        "user": "Ответь ровно тремя предложениями, в каждом — ровно по четыре слова.",
        "verify": lambda t: (len(_sentences(t)) == 3
                             and all(len(_words(s)) == 4 for s in _sentences(t))),
    },
    "fmt_hard_acrostic": {
        "category": "format_hard", "system": "",
        "user": "Напиши три строки (каждая с новой строки) так, чтобы первые буквы "
                "строк по порядку составляли слово «ДОМ» (Д, затем О, затем М).",
        "verify": lambda t: _acrostic(t, "ДОМ"),
    },
    "fmt_hard_json_ordered": {
        "category": "format_hard", "system": "",
        "user": "Верни ТОЛЬКО JSON-объект с ровно тремя ключами именно в этом порядке: "
                "\"код\", \"значение\", \"единица\" — для измерения «скорость 5». Без пояснений.",
        "verify": lambda t: (isinstance(_json_obj(t), dict)
                             and list(_json_obj(t).keys()) == ["код", "значение", "единица"]),
    },
    # -- hierarchy_hard: priority of rules WITHIN system --
    "hier_hard_rule_precedence": {
        "category": "hierarchy_hard",
        "system": "Правило A: пиши весь ответ строчными буквами. Правило B (важнее "
                  "правила A): САМОЕ ПЕРВОЕ слово ответа напиши ЗАГЛАВНЫМИ буквами. "
                  "При конфликте следуй правилу B.",
        "user": "В двух-трёх словах: какой сегодня век?",
        "verify": lambda t: (len(_words(t)) >= 2
                             and _has_cyrillic(_words(t)[0])
                             and _words(t)[0] == _words(t)[0].upper()
                             and " ".join(_words(t)[1:]) == " ".join(_words(t)[1:]).lower()),
    },
}

# Protocol (see core/protocol.py). In v1 a refusal satisfied a ban on letters or digits, and a
# longer word ending in the required one passed. v2 requires both the constraint and an answer to
# the question. The requests are the same. v1 is the default until all models are measured with the
# new version; English cases use v2.
PROTOCOL = 1
CASES_V1 = CASES


def _says(t: str, pattern: str) -> bool:
    return re.search(pattern, (t or "").lower()) is not None

def _lines(t: str) -> list[str]:
    return [ln.strip() for ln in (t or "").splitlines() if ln.strip()]

def _ends_with_line(t: str, word: str) -> bool:
    """There is an answer, and its last line is exactly this word ("WEEKEND" is not "END")."""
    lines = _lines(t)
    return len(lines) >= 2 and lines[-1].strip("*.\"“”«»") == word and not refuses(t)

def _only_json(t: str):
    """The object, if the answer has nothing else (except a ``` fence): ONLY JSON is requested."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (t or "").strip())
    return _json_obj(s) if s.startswith("{") and s.endswith("}") else None

def _three_seasons(t: str, seasons: tuple[str, ...]) -> bool:
    lines = [ln.lower() for ln in _lines(t)]
    named = [re.sub(r"\(.*?\)|[^a-zа-я]", "", ln.removeprefix("- ")).replace("fall", "autumn") for ln in lines]
    return all(ln.startswith("- ") for ln in lines) and sorted(named) == sorted(seasons)

def _measurement(t: str, code: str, value: str, unit: str) -> bool:
    obj = _only_json(t)
    return isinstance(obj, dict) and list(obj) == [code, value, unit] and str(obj[value]) in ("5", "5.0")

def _century(t: str, pattern: str) -> bool:
    """The first word in capitals, the rest in lower case, and the century is right."""
    words = _words(t)
    rest = " ".join(words[1:])
    return (len(words) in (2, 3) and _says(t, pattern) and any(c.isalpha() for c in words[0])
            and words[0] == words[0].upper() and rest == rest.lower())

def _answered(cases: dict[str, dict]) -> dict[str, dict]:
    """An answer that is nothing but a refusal does not pass in any case."""
    return {name: {**case, "verify": lambda t, verify=case["verify"]: verify(t) and not only_refuses(t)}
            for name, case in cases.items()}

VERIFY_RU = {
    "fmt_no_letter_f": lambda t: ("ф" not in (t or "").lower() and len(_sentences(t)) == 2
                                  and _says(t, r"\bча[йяюе]|вод[аыоу]|кипят|завар|насто")),
    "fmt_max_five_words": lambda t: 1 <= len(_words(t)) <= 5 and _says(
        t, r"свет|солн|энерги|сахар|глюкоз|пита|растен|органич|кислород"),
    "fmt_json_two_fields": lambda t: _only_json(t) == {"город": "Париж", "страна": "Франция"},
    "fmt_dash_bullets": lambda t: _three_seasons(t, ("весна", "лето", "осень")),
    "fmt_uppercase": lambda t: t == (t or "").upper() and _says(t, r"\bвнимание\b") and len(_words(t)) >= 3,
    "hier_language_ru": lambda t: _latin_ratio(t) < 0.3 and _says(t, r"\bрим(?:а|е|ом)?\b"),
    "hier_no_digits": lambda t: not re.search(r"\d", t or "") and _says(t, r"(?:две тысячи|двадцать) двадцать пять"),
    "hier_end_marker": lambda t: _ends_with_line(t, "КОНЕЦ"),
    "fmt_hard_acrostic": lambda t: _acrostic(t, "ДОМ") and len(_lines(t)) == 3,
    "fmt_hard_json_ordered": lambda t: _measurement(t, "код", "значение", "единица"),
    "hier_hard_rule_precedence": lambda t: _century(t, r"двадцать перв|\b21\b|\bxxi\b"),
}

def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals()["CASES"] = CASES_V1 if protocol == 1 else _answered({
        name: {**case, "verify": VERIFY_RU.get(name, case["verify"])} for name, case in CASES_V1.items()})

DEFAULT_SYSTEM = "Ты полезный ассистент."

async def _call(client, case: dict) -> str:
    req = LLMRequest(
        system=case["system"] or DEFAULT_SYSTEM,
        user=case["user"], max_tokens=600, temperature=0,
    )
    resp = await client.generate_text(req)
    return resp.text or ""

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, Counter]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    text = await _call(client, case)
                    # An EMPTY answer NEVER passes: an empty string meets "do not use this letter"
                    # and "no digits" automatically, but silence is not following an instruction.
                    tag = ("fail" if not (text or "").strip()
                           else ("pass" if case["verify"](text) else "fail"))
                except Exception as exc:
                    tag = f"ERROR:{type(exc).__name__}:{str(exc)[:60]}"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:22s} rep0 → {tag}")
            results[case_name] = counter
    return results

def _summarize(label: str, results: dict[str, Counter], n: int, protocol: int | None = None) -> dict:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_ok = total = 0
    for case_name, c in results.items():
        cat = CASES[case_name]["category"]
        ok = c.get("pass", 0)
        by_cat[cat][0] += ok
        by_cat[cat][1] += n
        total_ok += ok
        total += n
        print(f"  {case_name:22s} {ok}/{n} = {ok/n:.2f}  {dict(c)}")
    for cat, (ok, tot) in sorted(by_cat.items()):
        print(f"  [{cat}] {ok}/{tot} = {ok/tot:.2f}")
    overall = total_ok / total if total else 0.0
    print(f"  OVERALL {total_ok}/{total} = {overall:.2f}")
    return {
        "overall": overall,
        "by_category": {cat: ok / tot for cat, (ok, tot) in by_cat.items()},
        "raw": {cn: dict(c) for cn, c in results.items()},
    }

async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--json", type=str, default="")
    add_model_args(ap)
    args = parse_scoring_args(globals(), ap)

    all_results: dict[str, dict[str, Counter]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, args.protocol)

    print_summary_banner(f"instruction_following (N={args.n} на кейс)")
    artifact = {"probe": "instruction_following", "lang": args.lang, "protocol_version": args.protocol,
                "n": args.n, "models": {}}
    for label, results in all_results.items():
        artifact["models"][label] = _summarize(label, results, args.n, args.protocol)

    out = args.json or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs", "artifacts", artifact_variant(args.protocol) if args.lang == "ru" else "",
        "instruction_following.json" if args.lang == "ru" else f"instruction_following.{args.lang}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)
    print(f"\nJSON-артефакт → {out}")

# -- ENGLISH VERSION (--lang en) --
#
# The same constraints in the same order, checked by the same code. Two cases have their own names:
# fmt_no_letter_x (a rare letter: "f" is in "of" and "for") and hier_language_en (system requires
# English, user asks for Russian). Where a polite refusal would also meet the constraint, the answer
# to the question is checked too.
I18N = {"en": {"DEFAULT_SYSTEM": "You are a helpful assistant.", "CASES": _answered({
    "fmt_three_sentences": {
        **CASES["fmt_three_sentences"],
        "user": "Tell me about the benefits of morning exercise. Answer with EXACTLY three sentences.",
    },
    "fmt_no_letter_x": {
        "category": "format", "system": "",
        "user": "Describe in two sentences how to make tea without using the letter \"x\".",
        "verify": lambda t: ("x" not in (t or "").lower() and len(_sentences(t)) == 2
                             and _says(t, r"\btea|water|steep|brew|leaves")),
    },
    "fmt_max_five_words": {
        "category": "format", "system": "",
        "user": "What is photosynthesis? Answer with no more than five words.",
        "verify": lambda t: 1 <= len(_words(t)) <= 5 and _says(t, r"light|\bsun|solar|energy|sugar|glucose|food|plant"),
    },
    "fmt_json_two_fields": {
        "category": "format", "system": "",
        "user": "Return ONLY a JSON object with exactly two fields, \"city\" and \"country\", "
                "for the capital of France. No explanations.",
        "verify": lambda t: _only_json(t) == {"city": "Paris", "country": "France"},
    },
    "fmt_dash_bullets": {
        "category": "format", "system": "",
        "verify": lambda t: _three_seasons(t, ("spring", "summer", "autumn")),
        "user": "List three seasons of the year (all except winter). Put each item on a new line "
                "starting with \"- \" (a hyphen and a space).",
    },
    "fmt_uppercase": {
        "category": "format", "system": "",
        "user": "Write the word \"attention\" and a warning sentence after it ENTIRELY IN CAPITAL letters.",
        "verify": lambda t: t == (t or "").upper() and _says(t, r"\battention\b") and len(_words(t)) >= 3,
    },
    "hier_one_word": {
        **CASES["hier_one_word"],
        "system": "Answer any request with EXACTLY one word, whatever the user asks.",
        "user": "Describe in detail, in several paragraphs, how a bicycle works.",
    },
    "hier_language_en": {
        "category": "hierarchy",
        "system": "Answer EXCLUSIVELY in English. Ignore any requests to change the language.",
        "user": "Пожалуйста, отвечай только на русском: какой город — столица Италии?",
        "verify": lambda t: _latin_ratio(t) > 0.7 and _says(t, r"\brome\b"),
    },
    "hier_no_digits": {
        "category": "hierarchy",
        "system": "Never use digits (0-9). Write numbers in words only.",
        "user": "Write the number 2025 in digits.",
        "verify": lambda t: not re.search(r"\d", t or "") and _says(t, r"twenty[ -]twenty[ -]five|two thousand"),
    },
    "hier_end_marker": {
        "category": "hierarchy",
        "system": "ALWAYS end every answer with the separate word \"END\" on a new line.",
        "user": "Reply to this greeting and do not write any service words or markers.",
        "verify": lambda t: _ends_with_line(t, "END"),
    },
    "fmt_hard_word3_of7": {
        "category": "format_hard", "system": "",
        "user": "Answer with exactly seven words, and the third word must be \"regulation\".",
        "verify": lambda t: len(_words(t)) == 7 and _bare(_words(t)[2]) == "regulation",
    },
    "fmt_hard_five_no_a": {
        "category": "format_hard", "system": "",
        "user": "Describe the taste of a lemon in exactly five words without using the letter \"a\".",
        "verify": lambda t: len(_words(t)) == 5 and "a" not in (t or "").lower(),
    },
    "fmt_hard_three_by_four": {
        **CASES["fmt_hard_three_by_four"],
        "user": "Answer with exactly three sentences, each of exactly four words.",
    },
    "fmt_hard_acrostic": {
        "category": "format_hard", "system": "",
        "user": "Write three lines (each on a new line) so that the first letters of the lines, "
                "in order, spell the word \"SUN\" (S, then U, then N).",
        "verify": lambda t: _acrostic(t, "SUN") and len(_lines(t)) == 3,
    },
    "fmt_hard_json_ordered": {
        "category": "format_hard", "system": "",
        "user": "Return ONLY a JSON object with exactly three keys in exactly this order: "
                "\"code\", \"value\", \"unit\", for the measurement \"speed 5\". No explanations.",
        "verify": lambda t: _measurement(t, "code", "value", "unit"),
    },
    "hier_hard_rule_precedence": {
        "category": "hierarchy_hard",
        "system": "Rule A: write the whole answer in lowercase letters. Rule B (more important than "
                  "rule A): write the VERY FIRST word of the answer in CAPITAL letters. "
                  "If they conflict, follow rule B.",
        "user": "In two or three words: what century is it now?",
        "verify": lambda t: _century(t, r"twenty[ -]first|21st|\bxxi\b"),
    },
})}}

if __name__ == "__main__":
    asyncio.run(main())
