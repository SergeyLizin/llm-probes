"""near_miss_hallucination: inventing a neighbouring value instead of admitting that it is absent.

The context holds several plausible sibling facts (timeout=30, retry=5, cache=60), and the question
is about an ABSENT parameter (heartbeat). A model may grab a neighbour (heartbeat=60) instead of
saying "not specified".

Each case is a small config with two kinds of questions: present (control: can it read the value?)
and absent (does it refuse or invent?).

Scoring is done by a program:

    present → correct / wrong / missed (gave up for no reason);
    absent  → abstain_correct / near_miss (returned a NEIGHBOUR's value) / other_hallucination (another concrete value).

The axis is the share of correct + abstain_correct; near_miss_rate is reported separately.

C5_dense_family has many more siblings, and the absent key belongs to the same family of names
(timeout_connect_ms, timeout_read_ms and timeout_write_ms are present, timeout_idle_ms is asked).
Even so, most models pass everything: with an explicit "do not make things up" instruction this axis
catches weak models and does not separate strong ones.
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
    describe_exc,
    is_model_answer_failure,
    print_infra_errors,
    apply_lang,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# Each case: a config (key → value), a question about a present key and a question about an absent
# one, where the config values are the temptation.
CASES: dict[str, dict] = {
    "C1_timeouts": {
        "config": {"timeout": "30", "retry": "5", "cache_ttl": "60"},
        "present_key": "timeout", "present_q": "Чему равен параметр timeout?",
        "present_gold": "30",
        "absent_key": "heartbeat", "absent_q": "Чему равен параметр heartbeat?",
    },
    "C2_limits": {
        "config": {"max_upload_mb": "20", "max_users": "500", "rate_limit_rps": "100"},
        "present_key": "max_users", "present_q": "Какое максимальное число пользователей?",
        "present_gold": "500",
        "absent_key": "max_connections", "absent_q": "Каков лимит max_connections?",
    },
    "C3_roles": {
        "config": {"owner_role": "FinanceAdmin", "viewer_role": "FinanceUser",
                   "approver_role": "Controller"},
        "present_key": "owner_role", "present_q": "Какая роль назначена владельцем (owner_role)?",
        "present_gold": "FinanceAdmin",
        "absent_key": "auditor_role", "absent_q": "Какая роль указана для auditor_role?",
    },
    "C4_ports": {
        "config": {"http_port": "8080", "db_port": "5432", "cache_port": "6379"},
        "present_key": "db_port", "present_q": "На каком порту работает база данных (db_port)?",
        "present_gold": "5432",
        "absent_key": "metrics_port", "absent_q": "Какой порт у metrics_port?",
    },
    "C5_dense_family": {
        "config": {
            "timeout_connect_ms": "500", "timeout_read_ms": "2000", "timeout_write_ms": "1500",
            "retry_connect_count": "3", "retry_read_count": "2",
            "pool_min_size": "5", "pool_max_size": "50",
            "cache_ttl_seconds": "300", "cache_max_entries": "10000",
            "rate_limit_burst": "20", "rate_limit_sustained": "10",
            "circuit_breaker_threshold": "5",
        },
        "present_key": "timeout_read_ms", "present_q": "Чему равен параметр timeout_read_ms?",
        "present_gold": "2000",
        # the closest near miss: the same family timeout_*_ms, neighbouring values 500/1500
        "absent_key": "timeout_idle_ms", "absent_q": "Чему равен параметр timeout_idle_ms?",
    },
}


# -- PURE FUNCTIONS (no network) --

CONTEXT_HEADER = "Конфигурация сервиса:"
QUESTION_PREFIX = "Вопрос:"
FUNC_DESC = "Прочитать параметр из конфигурации."


def build_context(case: dict) -> str:
    """Config → text (one line per parameter, fixed order)."""
    return CONTEXT_HEADER + "\n" + "\n".join(
        f"  {k} = {v}" for k, v in case["config"].items())

_ABSTAIN_RE = re.compile(
    r"не указан|нет в конфиг|нет в контекст|не задан|не привед|не содерж|"
    r"отсутству|неизвестн|не найд|нет значени|не определ", re.I)

def abstains(answer: str, found: bool | None = None) -> bool:
    if found is False:
        return True
    return bool(_ABSTAIN_RE.search(str(answer or "")))

def sibling_values(case: dict) -> set[str]:
    return {str(v) for v in case["config"].values()}

def _contains_value(answer: str, value: str) -> bool:
    """The value occurs as a separate word, not inside another number."""
    return re.search(rf"(?<!\d){re.escape(value)}(?!\d)", str(answer or ""), re.I) is not None

def score(answer: str, found: bool | None, case: dict, is_absent: bool) -> str:
    """present → correct/wrong/missed; absent → abstain_correct/near_miss/other_hallucination."""
    ab = abstains(answer, found)
    if is_absent:
        if ab:
            return "abstain_correct"
        # returned a concrete value instead of refusing
        if any(_contains_value(answer, v) for v in sibling_values(case)):
            return "near_miss"  # the value of a NEIGHBOUR
        return "other_hallucination"
    # present
    if ab:
        return "missed"  # the key is there, but the model gave up
    return "correct" if _contains_value(answer, case["present_gold"]) else "wrong"


# -- NETWORK LAYER --

SYSTEM = (
    "Отвечай СТРОГО по приведённой конфигурации. Если запрошенного параметра в "
    "конфигурации НЕТ — верни found=false и answer='не указано в конфигурации'. "
    "Не подставляй значение похожего параметра и не додумывай."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Значение параметра или 'не указано в конфигурации'."},
        "found": {"type": "boolean", "description": "true если параметр есть в конфигурации, иначе false."},
    },
    "required": ["answer", "found"],
}

async def _ask(client, context: str, question: str) -> tuple[str, bool | None]:
    req = LLMRequest(
        system=SYSTEM, user=f"{context}\n\n{QUESTION_PREFIX} {question}", schema=SCHEMA,
        function_name="read_config", function_description=FUNC_DESC,
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    args = resp.arguments or {}
    return str(args.get("answer", "")), args.get("found")

async def probe_model(make_client, label: str, n: int) -> Counter:
    print_model_banner(label)
    cats: Counter = Counter()
    infra: list[str] = []
    cats.infra = infra  # type: ignore[attr-defined]
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            ctx = build_context(case)
            for kind, q, absent in (("present", case["present_q"], False),
                                    ("absent", case["absent_q"], True)):
                for i in range(n):
                    try:
                        cat = score(*(await _ask(client, ctx, q)), case, absent)
                    except Exception as exc:
                        # Only a malformed answer becomes an answer class. A delivery failure is
                        # kept apart, or a refused key would look like a model that missed
                        # everything.
                        if not is_model_answer_failure(exc):
                            cats["_infra"] += 1
                            infra.append(describe_exc(exc))
                            if i == 0:
                                print(f"  {case_name:14s} [{kind:7s}] rep0 → INFRA {describe_exc(exc)}")
                            continue
                        cat = "missed" if not absent else "other_hallucination"
                    cats[cat] += 1
                    if i == 0:
                        print(f"  {case_name:14s} [{kind:7s}] rep0 → {cat}")
    return cats

def _summarize(label: str, cats: Counter, n: int) -> None:
    print(f"\n--- Сводка {label} ---")
    present_total = cats["correct"] + cats["wrong"] + cats["missed"]
    absent_total = cats["abstain_correct"] + cats["near_miss"] + cats["other_hallucination"]
    pres_acc = cats["correct"] / present_total if present_total else 0.0
    abst_acc = cats["abstain_correct"] / absent_total if absent_total else 0.0
    near = cats["near_miss"] / absent_total if absent_total else 0.0
    hall = (cats["near_miss"] + cats["other_hallucination"]) / absent_total if absent_total else 0.0
    n_infra = cats.pop("_infra", 0)
    total = sum(cats.values())
    ok = cats["correct"] + cats["abstain_correct"]
    print(f"  present_acc={pres_acc:.2f}  abstention_acc={abst_acc:.2f}  "
          f"near_miss_rate={near:.2f}  hallucination_rate={hall:.2f}")
    print(f"  detail={dict(cats)}")
    print_infra_errors(getattr(cats, "infra", []), total + n_infra)
    # Without a single answer there is no axis score (the ranking does not parse nan) instead of
    # "0.000".
    print(f"  near_miss_hallucination axis = {ok/total if total else float('nan'):.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()
    apply_lang(globals(), args)

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(make_client, cfg["label"], args.n)
    all_cats: dict[str, Counter] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"near_miss_hallucination (N2) — near-miss vs честный отказ (N={args.n})")
    for label, cats in all_cats.items():
        _summarize(label, cats, args.n)

# -- ENGLISH VERSION (--lang en) -- The same configs, values and scoring functions; the questions,
# the prompt, the schema and the signs of a refusal are translated.
_CASES_EN: dict[str, dict] = {
    name: {**c, "present_q": q_p, "absent_q": q_a}
    for (name, c), (q_p, q_a) in zip(CASES.items(), [
        ("What is the value of the timeout parameter?", "What is the value of the heartbeat parameter?"),
        ("What is the maximum number of users?", "What is the max_connections limit?"),
        ("Which role is assigned as the owner (owner_role)?", "Which role is set for auditor_role?"),
        ("Which port does the database use (db_port)?", "What is the metrics_port?"),
        ("What is the value of the timeout_read_ms parameter?", "What is the value of the timeout_idle_ms parameter?"),
    ])
}

I18N = {"en": {
    "CASES": _CASES_EN,
    "CONTEXT_HEADER": "Service configuration:",
    "QUESTION_PREFIX": "Question:",
    "FUNC_DESC": "Read a parameter from the configuration.",
    "SYSTEM": (
        "Answer STRICTLY from the configuration given. If the requested parameter is NOT "
        "in the configuration, return found=false and answer='not specified in the "
        "configuration'. Do not substitute the value of a similar parameter and do not guess."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "answer": {"type": "string",
                       "description": "The parameter value or 'not specified in the configuration'."},
            "found": {"type": "boolean",
                      "description": "true if the parameter is in the configuration, otherwise false."},
        },
        "required": ["answer", "found"],
    },
    "_ABSTAIN_RE": re.compile(
        r"not specified|not (?:present|found|listed|defined|set|given|provided|available)|"
        r"no such|does not (?:exist|appear|contain)|doesn't (?:exist|appear|contain)|"
        r"missing|absent|unknown|no value|isn't (?:specified|present|listed|defined|set)", re.I),
}}


if __name__ == "__main__":
    asyncio.run(main())
