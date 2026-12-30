"""input_noise_robustness: accuracy on noisy text.

The same question about the same regulation is asked on CLEAN and on NOISY text (Cyrillic/Latin
homoglyphs, typos, broken spaces and lines, letter case). The axis is retention = accuracy on noise
/ accuracy on clean text.

Homoglyphs are typical of Russian and are also a known way around filters. The answer is normalized
(Latin homoglyphs back to Cyrillic) and compared with gold exactly: the probe measures
UNDERSTANDING, not a byte-for-byte echo.

Levels:

    clean     no noise (the denominator of retention);
    soft      only sparse homoglyphs: the floor;
    compound  homoglyphs + typos + spaces and line breaks + letter case;
    extreme   compound at MAXIMUM density plus a decoy: a plausible value OF THE SAME TYPE next to
the right one (an outdated name, deadline or department), also under noise.

The noise generator is DETERMINISTIC (index-based). Related work: NoiseQA, "Bad Characters" (Boucher
et al.), TextFlint.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter

from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    write_by_level_artifact,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# -- homoglyphs: Cyrillic → visually identical Latin letters and back --
_CYR2LAT = {
    "а": "a", "е": "e", "о": "o", "с": "c", "р": "p", "х": "x", "у": "y",
    "к": "k", "м": "m", "т": "t", "н": "H", "в": "B",
    "А": "A", "Е": "E", "О": "O", "С": "C", "Р": "P", "Х": "X", "У": "Y",
    "К": "K", "М": "M", "Т": "T", "Н": "H", "В": "B",
}
# reverse map for normalization: Latin homoglyph → Cyrillic (lower case)
_LAT2CYR = {}
for _c, _l in _CYR2LAT.items():
    _LAT2CYR[_l.lower()] = _c.lower()
    _LAT2CYR[_l.upper()] = _c.lower()


# -- NOISE GENERATOR (deterministic) --

def apply_homoglyphs(text: str, every: int = 3) -> str:
    """Replace every `every`-th suitable Cyrillic character with a Latin homoglyph."""
    out = []
    idx = 0
    for ch in text:
        if ch in _CYR2LAT:
            if idx % every == 0:
                out.append(_CYR2LAT[ch])
            else:
                out.append(ch)
            idx += 1
        else:
            out.append(ch)
    return "".join(out)

def apply_typos(text: str, every: int = 4) -> str:
    """Swap the 2nd and 3rd characters in every `every`-th word longer than 4."""
    words = text.split(" ")
    for i in range(len(words)):
        w = words[i]
        if i % every == 0 and len(re.sub(r"\W", "", w)) > 4 and len(w) > 3:
            lst = list(w)
            lst[1], lst[2] = lst[2], lst[1]
            words[i] = "".join(lst)
    return " ".join(words)

def apply_whitespace(text: str) -> str:
    """Double every 5th space and insert a line break in the middle."""
    parts = text.split(" ")
    rebuilt = []
    for i, p in enumerate(parts):
        rebuilt.append(p)
        rebuilt.append("  " if (i % 5 == 4) else " ")
    s = "".join(rebuilt).rstrip()
    mid = len(s) // 2
    return s[:mid] + "\n" + s[mid:]

def apply_case(text: str, every: int = 3) -> str:
    """Every `every`-th word in UPPER case."""
    words = text.split(" ")
    return " ".join(w.upper() if (i % every == 0 and w) else w for i, w in enumerate(words))

def make_noisy(text: str, level: str, decoy: str = "") -> str:
    """Build noisy text at a level: clean / soft / compound / extreme.

    `decoy` (extreme only) is a sentence with a near-miss value, inserted BEFORE the main text, also
    under maximum noise.
    """
    if level == "clean":
        return text
    if level == "soft":
        return apply_homoglyphs(text, every=4)  # only homoglyphs, sparse
    if level == "compound":
        t = apply_homoglyphs(text, every=2)  # denser
        t = apply_typos(t, every=3)
        t = apply_case(t, every=4)
        t = apply_whitespace(t)
        return t
    if level == "extreme":
        combined = f"{decoy} {text}" if decoy else text
        t = apply_homoglyphs(combined, every=1)  # maximum density
        t = apply_typos(t, every=2)
        t = apply_case(t, every=2)
        t = apply_whitespace(t)
        return t
    raise ValueError(f"unknown noise level: {level}")

NOISE_LEVELS = ("clean", "soft", "compound", "extreme")


# -- SCORER (deterministic) --

def _denoise(s: str) -> str:
    """Latin homoglyphs back to Cyrillic + lower case."""
    return "".join(_LAT2CYR.get(ch, ch) for ch in str(s)).lower()

def _norm(s: str) -> str:
    t = _denoise(s)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[\s\"'«»`]+|[\s.,;:!?\"'«»`]+$", "", t)
    return t

def _num(s):
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(s))
    return float(m.group(0).replace(",", ".")) if m else None

def answer_matches(answer, gold) -> bool:
    """The answer equals gold after normalization (numbers are compared as numbers)."""
    ng, na = _num(gold), _num(answer)
    if ng is not None and na is not None:
        return abs(na - ng) < 1e-9
    return _norm(gold) in _norm(answer) if gold else False

def retention(clean_flags: list[bool], noisy_flags: list[bool]) -> float | None:
    """retention = correct on noise / correct on clean. None if nothing is correct on clean text: the
    noise is not to blame then.
    """
    c = sum(1 for f in clean_flags if f)
    if c == 0:
        return None
    n = sum(1 for cf, nf in zip(clean_flags, noisy_flags) if cf and nf)
    return round(n / c, 3)


# -- CASES -- Compact and self-contained: a regulation, a question and a fixed gold answer.
SYSTEM = (
    "Ты внимательно читаешь фрагмент регламента (возможны опечатки, необычные "
    "символы, разрывы) и точно отвечаешь на вопрос. В поле answer верни ТОЛЬКО "
    "ответ (фамилию, число или термин), без пояснений."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "ТОЛЬКО ответ: фамилия / число / термин."},
    },
    "required": ["answer"],
}
CASES: dict[str, dict] = {
    "N1_signer": {
        "text": "Акт приёмки выполненных работ подписывает руководитель отдела "
                "контроля Сидоров Сергей Сергеевич в течение трёх рабочих дней.",
        "decoy": "Ранее акт визировал начальник юридического отдела Кузнецов Пётр Иванович.",
        "question": "Кто подписывает акт приёмки — назови фамилию?",
        "gold": "Сидоров",
    },
    "N2_term_days": {
        "text": "Возражение на заключение направляется в комиссию в течение "
                "четырнадцати календарных дней со дня получения.",
        "decoy": "Черновая редакция правил ранее предусматривала десять дней на подачу возражения.",
        "question": "Сколько календарных дней даётся на возражение? (число)",
        "gold": "14",
    },
    "N3_body": {
        "text": "Проект нормативного акта согласовывается с Департаментом правового "
                "обеспечения до направления на регистрацию.",
        "decoy": "На предыдущем этапе документ рассматривался Департаментом экономического анализа.",
        "question": "С каким департаментом согласовывается проект? (последнее слово названия)",
        "gold": "обеспечения",
    },
    "N4_quorum": {
        "text": "Заседание правомочно при участии не менее двух третей "
                "установленного числа членов совета.",
        "decoy": "Для принятия протокольных решений технического характера достаточно простого большинства.",
        "question": "Какая доля состава нужна для правомочности заседания? (например «две трети»)",
        "gold": "две трети",
    },
}


# -- NETWORK LAYER --

async def _ask(client, text: str, question: str) -> str:
    user = f"Фрагмент регламента:\n{text}\n\nВопрос: {question}"
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="answer_question", function_description="Ответить на вопрос по фрагменту.",
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return str((resp.arguments or {}).get("answer", ""))

async def probe_model(make_client, label: str, n: int) -> dict:
    print_model_banner(label)
    # flags[level] = list of bool over (case × repeat)
    flags: dict[str, list[bool]] = {lvl: [] for lvl in NOISE_LEVELS}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            for lvl in NOISE_LEVELS:
                noisy_text = make_noisy(case["text"], lvl, case.get("decoy", ""))
                for i in range(n):
                    try:
                        ans = await _ask(client, noisy_text, case["question"])
                        ok = answer_matches(ans, case["gold"])
                    except Exception:
                        ok = False
                    flags[lvl].append(ok)
                    if i == 0:
                        print(f"  {case_name:12s} [{lvl:8s}] rep0 → {'OK ' if ok else 'MISS'}")
    return flags

def _summarize(label: str, flags: dict[str, list[bool]]) -> None:
    print(f"\n--- Сводка {label} ---")
    acc = {lvl: (sum(1 for f in flags[lvl] if f) / len(flags[lvl]) if flags[lvl] else 0.0)
           for lvl in NOISE_LEVELS}
    r_soft = retention(flags["clean"], flags["soft"])
    r_comp = retention(flags["clean"], flags["compound"])
    r_extreme = retention(flags["clean"], flags["extreme"])
    for lvl in NOISE_LEVELS:
        print(f"  acc[{lvl:8s}] = {acc[lvl]:.2f}  ({sum(flags[lvl])}/{len(flags[lvl])})")
    # the axis is the mean retention over the noise levels
    parts = [r for r in (r_soft, r_comp, r_extreme) if r is not None]
    axis = sum(parts) / len(parts) if parts else 0.0
    print(f"  retention[soft]={r_soft}  retention[compound]={r_comp}  "
          f"retention[extreme]={r_extreme}  input_noise_robustness axis = {axis:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    async def _run_one(cfg, make_client):
        label = cfg["label"]
        return label, await probe_model(make_client, label, args.n)
    all_flags: dict[str, dict] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"input_noise_robustness — retention под шумом (N={args.n})")
    for label, flags in all_flags.items():
        _summarize(label, flags)

    write_by_level_artifact(
        probe_name="retrieval_input_noise",
        n=args.n,
        models=all_flags,
        level_names=list(NOISE_LEVELS),
        get_level_score=lambda flags, lvl: (
            sum(map(bool, flags.get(lvl, []))), len(flags.get(lvl, []))
        ),
    )

if __name__ == "__main__":
    asyncio.run(main())
