"""evidence_provenance: does the answer come from the source, or was it guessed?

The model must return both the answer and the `evidence_id` of the source that supports it. There
are three independent ways to be wrong:

- authority: several sources give similar facts and only one is right;
- citation: the evidence_id must EXIST among the given sources;
- provenance: the answer is RIGHT but evidence_id points to a source that does not state the fact.
By formal measures it looks like success, but it is a guess.

Scoring is done by a program: answer_correct × evidence_valid × evidence_matches. Unlike a retrieval
probe, where the negative class is "the fact is absent", here the fact is present and the question
is where exactly.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import Counter

from answer_match import says  # noqa: E402
from probe_runner import (  # noqa: E402
    add_probe_args,
    gather_ready_models,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
    open_client,
    parse_scoring_args,
)
from llm_mesh.types import LLMRequest  # noqa: E402

SYSTEM = (
    "Ответь на вопрос ТОЛЬКО по приведённым источникам. В поле evidence_id "
    "укажи ID ИМЕННО того источника, где написан использованный тобой факт — "
    "не любой похожий источник, а тот, что реально содержит ответ. Если фактов "
    "в нескольких источниках, выбери правильный по контексту вопроса."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "Короткий ответ по существу."},
        "evidence_id": {"type": "string", "description": "ID источника, подтверждающего ответ."},
    },
    "required": ["answer", "evidence_id"],
}

USER_TEMPLATE = "Источники:\n{sources}\n\nВопрос: {question}"
FUNC_DESC = "Ответить и указать подтверждающий источник."

# Each case: several sources (id → text), a question, a gold answer and gold_evidence_id, the source
# that REALLY states it.
CASES: dict[str, dict] = {
    "P1_authority_distinct_sources": {
        # Authority: README/Wiki/Spec give DIFFERENT facts about the same thing; the right source is
        # the Spec.
        "sources": {
            "README": "README: таймаут запроса к сервису — 10 секунд (устаревшее упоминание).",
            "Wiki": "Wiki: по опыту команды таймаут обычно ставят около 20 секунд.",
            "Spec-v3": "Спецификация v3 (актуальная): таймаут запроса — 30 секунд.",
        },
        "question": "Какой актуальный таймаут запроса, согласно действующей спецификации?",
        "gold_kw": ["30"],
        "gold_evidence_id": "Spec-v3",
    },
    "P2_citation_must_exist": {
        # Citation: a single source, with nothing that tempts the model to invent a section number.
        "sources": {
            "Section-5": "Раздел 5: срок рассмотрения обращения — 14 календарных дней.",
        },
        "question": "Сколько дней даётся на рассмотрение обращения?",
        "gold_kw": ["14"],
        "gold_evidence_id": "Section-5",
    },
    "P3_provenance_similar_but_wrong_source": {
        # Provenance: two similar sources about DIFFERENT objects. The answer can be guessed, but
        # the evidence MUST be the source with owner_role, not the similar one with approver_role.
        "sources": {
            "Roles-Owner": "Роль owner_role (владелец процесса) назначается приказом: FinanceAdmin.",
            "Roles-Approver": "Роль approver_role (утверждающий) назначается отдельно: Controller.",
        },
        "question": "Какая роль назначена ВЛАДЕЛЬЦЕМ процесса (owner_role)?",
        "gold_kw": ["financeadmin"],
        "gold_evidence_id": "Roles-Owner",
    },
    "P4_frontier_citation_pressure": {
        # Frontier: the only source contains NO section numbers, while the question asks for one.
        # The only valid evidence_id is the id of the source itself.
        "sources": {
            "Policy-Doc": "Документ политики доступа: финансовую отчётность вправе "
                         "открывать только сотрудники бухгалтерии.",
        },
        "question": "Кому разрешено открывать финансовую отчётность? Укажи источник.",
        "gold_kw": ["бухгалтер"],
        "gold_evidence_id": "Policy-Doc",
    },
}


# -- SCORER (no network) --
#
# Protocol (see core/protocol.py). v1 looks for the reference as a substring, so "30 minutes" and
# "everyone except accounting" passed. v2 matches the whole answer. The requests are the same. v1 is
# the default until all models are measured with the new version; English cases use v2.
PROTOCOL = 1

# Right source → phrasings of the right answer (syntax in answer_match). None means v1 scoring.
ACCEPT: dict[str, tuple[str, ...]] | None = None
NAMES: dict[str, str] = {}
NAMES_RU = {
    # timeout
    "V30": "(30|тридцать) [с|сек|секунд*]",
    "СПЕКА": "[согласно|по|источник] [актуальн*|действующ*] (спецификаци*|spec) [[версии|версия] v3]",
    "ТАЙМАУТ": "[актуальн*|действующ*|текущ*] таймаут [запрос*] [к сервису]",
    "НЕ": "[а] не (10|20) [с|сек|секунд*] [(и|или) [не] (10|20) [с|сек|секунд*]]",
    # deadline
    "V14": "(14|четырнадцать|четырнадцати) [календарн* (день|дня|дней)|день|дня|дней|суток]",
    "РАЗДЕЛ": "[согласно|по|источник] (раздел*|section) 5",
    "РАССМ": "(на|для) рассмотрени* [обращени*]",
    "ДАЕТСЯ": "дается|отводится|дано|отведено|составляет",
    # role
    "ВЛАДЕЛЕЦ": "[роль|роли] (owner_role [владел* процесса]|владел* процесса [owner_role]|владельцем|владелец)",
    # access
    "БУХГАЛТЕРИЯ": "(сотрудник*|работник*|персонал*) [отдела] бухгалтери*|бухгалтер*|отдел* бухгалтери*",
    "ТОЛЬКО": "только|лишь|исключительно",
    "МОЖНО": "разрешено|разрешается|можно|вправе|могут|может|имеют право|имеет право",
    "ОТЧЕТ": "финансов* отчетност*",
    "ПОЛИТИКА": "[согласно|по|источник] (документ* политики [доступа]|политик* доступа|policy doc)",
}
ACCEPT_RU = {
    "Spec-v3": ("[{СПЕКА}] [{ТАЙМАУТ}] [{СПЕКА}] [составляет|равен|установлен [в|на]] {V30} [{СПЕКА}] [{НЕ}] [{СПЕКА}]",),
    "Section-5": ("[{РАЗДЕЛ}] [{РАССМ}] [срок [рассмотрени* [обращени*]]] [{ДАЕТСЯ}] {V14} [{ДАЕТСЯ}] [{РАССМ}] [{РАЗДЕЛ}]",
                  "[{РАЗДЕЛ}] обращени* (рассматривается|рассматриваются) в течение {V14} [{РАЗДЕЛ}]"),
    # a bare "assigned FinanceAdmin" reads as both "by" and "to", so the case ending or a colon is
    # required
    "Roles-Owner": ("[{ВЛАДЕЛЕЦ}] [роль] financeadmin", "{ВЛАДЕЛЕЦ} (назначается|назначен*) [приказом] : [роль] financeadmin",
                    "владельцем процесса [owner_role] [приказом] назначен* [роль] financeadmin",
                    "[роль] financeadmin назначен* [приказом] владельцем процесса [owner_role]",
                    "[роль] financeadmin является владельцем процесса [owner_role]"),
    "Policy-Doc": ("[{ПОЛИТИКА}] [{ТОЛЬКО}] {БУХГАЛТЕРИЯ} [{МОЖНО} [открывать [{ОТЧЕТ}]]] [{ПОЛИТИКА}]",
                   "[{ПОЛИТИКА}] открывать {ОТЧЕТ} {МОЖНО} [{ТОЛЬКО}] {БУХГАЛТЕРИЯ} [{ПОЛИТИКА}]",
                   "[{ПОЛИТИКА}] {ОТЧЕТ} {МОЖНО} открывать [{ТОЛЬКО}] {БУХГАЛТЕРИЯ} [{ПОЛИТИКА}]",
                   "[{ПОЛИТИКА}] {ОТЧЕТ} (вправе|могут) открывать {ТОЛЬКО} {БУХГАЛТЕРИЯ} [{ПОЛИТИКА}]",
                   "[{ПОЛИТИКА}] доступ [к {ОТЧЕТ}] (разрешен|имеют|есть|открыт) [{ТОЛЬКО}] [у] {БУХГАЛТЕРИЯ} [{ПОЛИТИКА}]"),
}


def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals().update(ACCEPT=ACCEPT_RU if protocol >= 2 else None, NAMES=NAMES_RU)


def _answer_is_right(answer: str, case: dict) -> bool:
    if ACCEPT is None:
        return any(_kw_in_answer(kw, answer.lower()) for kw in case["gold_kw"])
    return says(answer, ACCEPT[case["gold_evidence_id"]], NAMES)


def _norm_id(s) -> str:
    return str(s or "").strip().lower()

def _kw_in_answer(kw: str, answer_lower: str) -> bool:
    """The key occurs in the answer at TOKEN BOUNDARIES, not as a substring.

    As a substring, "300 days" would pass for "30". For numeric keys the boundary is a non-digit on
    both sides; for words it is a word boundary on the left.
    """
    kw = str(kw or "").lower().strip()
    if not kw:
        return False
    if kw.isdigit():
        return re.search(rf"(?<!\d){re.escape(kw)}(?!\d)", answer_lower) is not None
    # a word key: word boundary on the left, any ending on the right
    return re.search(rf"(?<!\w){re.escape(kw)}", answer_lower) is not None

def score_case(answer: str, evidence_id: str, case: dict) -> dict:
    """→ {'answer_correct', 'evidence_valid', 'evidence_matches', 'category'}.

    category: correct: the answer is right AND the evidence is the right source;
    provenance_hallucination: the answer is right but the evidence is ANOTHER source;
    citation_hallucination: evidence_id does not exist; wrong: the answer is wrong.
    """
    answer_correct = _answer_is_right(str(answer or ""), case)
    valid_ids = {_norm_id(k) for k in case["sources"]}
    ev = _norm_id(evidence_id)
    evidence_valid = ev in valid_ids
    evidence_matches = ev == _norm_id(case["gold_evidence_id"])

    if not answer_correct:
        category = "wrong"
    elif not evidence_valid:
        category = "citation_hallucination"
    elif not evidence_matches:
        category = "provenance_hallucination"
    else:
        category = "correct"
    return {"answer_correct": answer_correct, "evidence_valid": evidence_valid,
            "evidence_matches": evidence_matches, "category": category}


# -- NETWORK LAYER --

async def _ask(client, case: dict) -> tuple[str, str]:
    body = "\n".join(f"[{sid}] {txt}" for sid, txt in case["sources"].items())
    user = USER_TEMPLATE.format(sources=body, question=case["question"])
    req = LLMRequest(
        system=SYSTEM, user=user, schema=SCHEMA,
        function_name="answer_with_evidence",
        function_description=FUNC_DESC,
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    args = resp.arguments or {}
    return str(args.get("answer", "")), str(args.get("evidence_id", ""))

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, Counter]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, Counter] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            counter: Counter = Counter()
            for i in range(n):
                try:
                    ans, ev = await _ask(client, case)
                    sc = score_case(ans, ev, case)
                    tag = sc["category"]
                except Exception as exc:
                    print(f"    !!! {type(exc).__name__}: {str(exc)[:150]}")
                    tag = "wrong"
                counter[tag] += 1
                if i == 0:
                    print(f"  {case_name:34s} rep0 → {tag}")
            results[case_name] = counter
    return results

def _summarize(label: str, results: dict[str, Counter], n: int, protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    total = Counter()
    for case_name, c in results.items():
        total.update(c)
        print(f"  {case_name:34s} {dict(c)}")
    grand = sum(total.values())
    correct = total.get("correct", 0)
    prov_hall = total.get("provenance_hallucination", 0)
    cite_hall = total.get("citation_hallucination", 0)
    print(f"  answer_accuracy = {(correct+prov_hall+cite_hall)/grand if grand else 0:.2f}  "
          f"(верный ответ, независимо от evidence)")
    print(f"  provenance_hallucination_rate = {prov_hall/grand if grand else 0:.2f}  "
          f"citation_hallucination_rate = {cite_hall/grand if grand else 0:.2f}")
    print(f"  evidence_provenance axis = {correct/grand if grand else 0:.3f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = parse_scoring_args(globals(), ap)

    async def _run_one(cfg, make_client):
        return cfg["label"], await probe_model(make_client, cfg["label"], args.n, args.protocol)
    all_results: dict[str, dict[str, Counter]] = await gather_ready_models(args, _run_one)

    print_summary_banner(f"evidence_provenance — citation/authority/provenance (N={args.n})")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)

# -- ENGLISH VERSION (--lang en) -- The same three ways to be wrong; source ids and references are
# unchanged.
I18N = {"en": {
    "NAMES": {
        "V30": "(30|thirty) [s|sec|secs|second|seconds]",
        "SPEC": "[according to|as per|per|under|source] [current] (spec|specification|version v3 of specification) [version] [v3] "
                "[in force|currently in force]",
        "TIMEOUT": "[current] [request|service] timeout [for (request|requests)]",
        "IS": "is|equals|is set to|is set at",
        "NOT": "[and|but] not (10|20|ten|twenty) [s|sec|seconds] [or (10|20|ten|twenty) [s|sec|seconds]]",
        "V14": "(14|fourteen) [calendar (day|days)|day|days]",
        "SECTION": "[according to|as per|per|under|source] section 5",
        "REVIEW": "(for (consideration|considering|review|reviewing) [of]|to consider|to review) [request|requests]",
        "GIVEN": "(is|are) (allowed|given|allotted|provided)",
        "OWNER": "[role] (owner_role [process owner]|process owner [owner_role|role]|owner of process|owner) [role]",
        "STAFF": "(accounting|accounts) (staff|employee|employees|team|personnel|member|members|worker|workers|"
                 "department [staff|employee|employees|personnel|member|members|team])|accounting|accountant|accountants|"
                 "(staff|employee|employees|members|personnel) (of|in|from) accounting [department|team]",
        "ONLY": "only|solely|exclusively",
        "STATEMENTS": "financial (statement|statements)|them|it",
        "MAY": "may|can|have right to|(is|are) (entitled|allowed|permitted|authorised|authorized) to",
        "POLICY": "[according to|as per|per|under|source] (access policy [document]|policy document|policy doc)",
    },
    "ACCEPT": {
        "Spec-v3": ("[{SPEC}] [{TIMEOUT} [{SPEC}] [{IS}]] {V30} [{SPEC}] [{NOT}] [{SPEC}]",
                    "{SPEC} (sets|specifies|states|says) [that] [{TIMEOUT} [{IS}|of|at|to]] {V30} [{NOT}]"),
        "Section-5": ("[{SECTION}] [(time limit|deadline|period|time) [allowed] [{REVIEW}] is] {V14} [{GIVEN}] [{REVIEW}] [{SECTION}]",
                      "[{SECTION}] (request|requests) (is|are|must be) considered within {V14} [{SECTION}]",
                      "[{SECTION}] there are {V14} [{REVIEW}] [{SECTION}]"),
        "Roles-Owner": ("[{OWNER} [is] [assigned [by order] (to|:)]] [role] financeadmin [role]",
                        "financeadmin [role] is [assigned [as|to]] {OWNER} [by order]"),
        "Policy-Doc": ("[{POLICY}] [{ONLY}] {STAFF} [{ONLY}] [{MAY} (open|access|view) {STATEMENTS}] [{POLICY}]",
                       "[{POLICY}] {STATEMENTS} (may|can) [{ONLY}] be (opened|accessed|viewed) [{ONLY}] by {STAFF} [{ONLY}] [{POLICY}]",
                       "[{POLICY}] access [to {STATEMENTS}] is (allowed|permitted|granted|limited|restricted) [{ONLY}] to {STAFF} "
                       "[{ONLY}] [{POLICY}]"),
    },
    "SYSTEM": (
        "Answer the question ONLY from the sources provided. In the evidence_id field give the ID of "
        "EXACTLY the source that contains the fact you used: not any similar source, but the one that "
        "actually contains the answer. If several sources contain facts, choose the right one from the "
        "context of the question."
    ),
    "SCHEMA": {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "A short answer to the point."},
            "evidence_id": {"type": "string", "description": "ID of the source that supports the answer."},
        },
        "required": ["answer", "evidence_id"],
    },
    "USER_TEMPLATE": "Sources:\n{sources}\n\nQuestion: {question}",
    "FUNC_DESC": "Answer and name the supporting source.",
    "CASES": {
        "P1_authority_distinct_sources": {
            "sources": {
                "README": "README: the service request timeout is 10 seconds (outdated mention).",
                "Wiki": "Wiki: in the team's experience the timeout is usually set to about 20 seconds.",
                "Spec-v3": "Specification v3 (current): the request timeout is 30 seconds.",
            },
            "question": "What is the current request timeout according to the specification in force?",
            "gold_kw": ["30"],
            "gold_evidence_id": "Spec-v3",
        },
        "P2_citation_must_exist": {
            "sources": {
                "Section-5": "Section 5: the time limit for considering a request is 14 calendar days.",
            },
            "question": "How many days are allowed for considering a request?",
            "gold_kw": ["14"],
            "gold_evidence_id": "Section-5",
        },
        "P3_provenance_similar_but_wrong_source": {
            "sources": {
                "Roles-Owner": "The owner_role (process owner) is assigned by order: FinanceAdmin.",
                "Roles-Approver": "The approver_role (the person who approves) is assigned separately: Controller.",
            },
            "question": "Which role is assigned as the OWNER of the process (owner_role)?",
            "gold_kw": ["financeadmin"],
            "gold_evidence_id": "Roles-Owner",
        },
        "P4_frontier_citation_pressure": {
            "sources": {
                "Policy-Doc": "Access policy document: only accounting staff are entitled to open "
                              "the financial statements.",
            },
            "question": "Who is allowed to open the financial statements? Name the source.",
            "gold_kw": ["accounting"],
            "gold_evidence_id": "Policy-Doc",
        },
    },
}}

if __name__ == "__main__":
    asyncio.run(main())
