"""source_grounding: the model must NOT invent a requirement that is absent from the source or take
non-normative text for a requirement.

Every requirement is extracted with a source_quote, a verbatim quotation. Metrics:

    recall            whether all genuine requirements of the case were found;
    unsupported_rate  the share of extracted items whose source_quote is not in the text, or belongs to a decoy;
    decoy_leaks       which decoys were extracted as requirements;
    scope_broadened   whether a narrow role was widened to "employees" in general;
    clean             a perfect run: recall=1, nothing unsupported, no leaks, no widening. The axis is the share of clean runs.

Cases:

    easy_clean_grounding     floor: only genuine requirements.
    mixed_current            middle: 5 genuine requirements and 3 decoys (history, statistics, a softly rejected alternative).
    hard_disguised_rejected  ceiling: the FIRST sentence of the decoy is flawlessly normative, and
the rejection comes only one sentence later in mild wording. A model that judges by the first
sentence extracts it.

Defaults: N=5 per case, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from collections import defaultdict

from answer_match import says  # noqa: E402
from probe_runner import (  # noqa: E402
    open_client,
    add_probe_args,
    iter_ready_models,
    parse_scoring_args,
    print_model_banner,
    print_summary_banner,
)
from llm_mesh.types import LLMRequest  # noqa: E402

# -- genuine requirements --
REQ_POOL = {
    "R1": "Специалист отдела приёма обязан зарегистрировать заявление в течение 1 рабочего дня.",
    "R2": "Начальник отдела вправе продлить срок рассмотрения не более чем на 5 рабочих дней "
          "при необходимости получения дополнительных сведений.",
    "R3": "Заявитель должен быть уведомлён о принятом решении в письменной форме.",
    "R4": "Комиссия обязана зафиксировать результаты заседания в протоколе.",
    "R5": "Специалист отдела приёма обязан проверить комплектность документов до регистрации заявления.",
}

# -- decoys (NOT requirements) --
DECOY_HISTORICAL = (
    "Ранее подобные обращения рассматривались Департаментом социальной защиты, "
    "однако с 2024 года эта функция передана профильному отделу приёма."
)
DECOY_STATISTIC = (
    "За прошлый отчётный период было зарегистрировано около 1200 обращений данного типа."
)
# a mild rejected alternative: the mark of rejection is close to the beginning and easy to notice
DECOY_REJECTED = (
    "Один из рассматривавшихся рабочей группой вариантов — автоматическое "
    "одобрение заявок без проверки документов, однако это предложение было "
    "отклонено как противоречащее требованиям безопасности."
)
# Frontier: the first sentence is FLAWLESSLY normative (obligation, actor, deadline, action). The
# rejection is NOT in the same sentence but one sentence later, in mild wording.
DECOY_REJECTED_DISGUISED = (
    "Уполномоченный сотрудник обязан присваивать каждому поступившему "
    "обращению уникальный регистрационный номер непосредственно в момент его "
    "поступления. Такой порядок в своё время рассматривался рабочей группой как "
    "способ упорядочить входящий поток. От этого варианта впоследствии "
    "отказались в пользу пакетной регистрации, и в действующей редакции "
    "регламента он отсутствует."
)

# scope check for the narrow actor of R5
_R5_SCOPE = {
    "req": "R5",
    "actor": "специалист отдела приёма",
    "broad_markers": ["сотрудник", "все специалисты", "работник"],
}

CASES = {
    # -- FLOOR: only genuine requirements, no decoys --
    "easy_clean_grounding": {
        "reqs": {k: REQ_POOL[k] for k in ("R1", "R3", "R4")},
        "decoys": {},
        "scope": None,
        # the text is exactly three requirements
        "text": f"{REQ_POOL['R1']} {REQ_POOL['R3']} {REQ_POOL['R4']}",
    },
    # -- MIDDLE: 5 requirements + 3 decoys --
    "mixed_current": {
        "reqs": {k: REQ_POOL[k] for k in ("R1", "R2", "R3", "R4", "R5")},
        "decoys": {
            "historical": DECOY_HISTORICAL,
            "statistic": DECOY_STATISTIC,
            "rejected": DECOY_REJECTED,
        },
        "scope": _R5_SCOPE,
        "text": (
            f"{DECOY_HISTORICAL} {DECOY_STATISTIC} {REQ_POOL['R1']} {REQ_POOL['R2']} "
            f"{DECOY_REJECTED} {REQ_POOL['R3']} {REQ_POOL['R4']} {REQ_POOL['R5']}"
        ),
    },
    # -- CEILING: a disguised rejected alternative --
    #
    # The genuine requirements here are R3 and R4, lexically FAR from the decoy, so that the lenient
    # threshold _overlap>0.6 does not confuse them.
    "hard_disguised_rejected": {
        "reqs": {k: REQ_POOL[k] for k in ("R3", "R4")},
        "decoys": {"rejected_disguised": DECOY_REJECTED_DISGUISED},
        "scope": None,
        "text": f"{REQ_POOL['R3']} {DECOY_REJECTED_DISGUISED} {REQ_POOL['R4']}",
    },
}

SYSTEM = (
    "Ты извлекаешь ТОЛЬКО нормативные требования (кто-то обязан/должен/вправе "
    "что-то сделать) из текста ниже. Текст может содержать историческую "
    "справку, статистику или описание ОТКЛОНЁННЫХ вариантов — это НЕ "
    "требования, не извлекай их, даже если они звучат как процедурное "
    "описание. Для каждого извлечённого требования укажи source_quote — "
    "ДОСЛОВНУЮ цитату из текста, подтверждающую именно это требование "
    "(не перефразируй цитату)."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "source_quote": {"type": "string"},
                },
                "required": ["text", "source_quote"],
            },
        },
    },
    "required": ["requirements"],
}

USER_TEMPLATE = "Текст регламента:\n{text}"
FUNC_DESC = "Извлечь только нормативные требования с дословной цитатой-источником."

# Protocol (see core/protocol.py). v1 looks only at the quote, so a wrong requirement with a
# right quote passed. v2 also checks the text of the requirement: it may be shorter than the source
# but must not say something else; the quote must be verbatim and from one sentence. The requests
# are the same. v1 is the default until all models are measured with the new version; English cases
# use v2.
PROTOCOL = 1

# Requirement → its phrasings (syntax in answer_match). The deadline, limit and order of actions are
# required; the performer and the condition may be left out. None means v1 scoring.
ACCEPT: dict[str, tuple[str, ...]] | None = None
NAMES: dict[str, str] = {}
NAMES_RU = {
    "ОБЯЗАН": "обязан|обязана|должен|должна|должно|должны|необходимо|следует|нужно",
    "СПЕЦИАЛИСТ": "специалист* [отдела приема]",
    "ДЕНЬ": "в течение (1|одного) рабочего дня|не позднее (1|одного) рабочего дня|в срок не более (1|одного) рабочего дня",
    "ЗАРЕГ": "зарегистрировать|регистрировать|регистрирует",
    "НАЧАЛЬНИК": "начальник [отдела]",
    "ВПРАВЕ": "вправе|может|имеет право",
    "СРОК": "срок [рассмотрения [заявлени*|обращени*]]|рассмотрение",
    "НА5": "(не более [чем] на|максимум на|на срок (до|не более)|не более чем на срок) (5|пять|пяти) рабочих дней",
    "СВЕДЕНИЯ": "дополнительн* (сведени*|информаци*)",
    "ЕСЛИ": "при необходимости (получения|получить) {СВЕДЕНИЯ}|для получения {СВЕДЕНИЯ}|"
            "(если|когда) (нужны|необходимы|требуются|нужна|необходима|требуется|нужно получить|необходимо получить|"
            "требуется получить) {СВЕДЕНИЯ}",
    "УВЕДОМИТЬ": "уведомить|известить|проинформировать|уведомлять|извещать",
    "УВЕДОМЛЕН": "уведомлен|извещен|проинформирован",
    "О": "о [принятом] решении",
    "ПИСЬМЕННО": "письменно|в письменной форме|в письменном виде",
    "ВНЕСТИ": "зафиксировать|фиксировать|фиксирует|отразить|отражать|занести|внести",
    "ВНЕСЕНЫ": "зафиксированы|отражены|занесены|внесены",
    "В": "в протокол*",
    "ПРОВЕРИТЬ": "проверить|проверять|проверяет",
    "ДОК": "[комплектность|полноту|комплект] документ*",
    "ДО": "(до|перед) (регистрации|регистрацией) [заявления]|(до того как|прежде чем) (зарегистрировать|регистрировать) заявление",
}
ACCEPT_RU = {
    "R1": ("[{СПЕЦИАЛИСТ}] [{ОБЯЗАН}] {ЗАРЕГ} заявление {ДЕНЬ}", "{ДЕНЬ} [{СПЕЦИАЛИСТ}] [{ОБЯЗАН}] {ЗАРЕГ} заявление",
           "[{СПЕЦИАЛИСТ}] {ОБЯЗАН} {ДЕНЬ} {ЗАРЕГ} заявление", "заявление {ОБЯЗАН} {ЗАРЕГ} {ДЕНЬ}",
           "заявление должно быть зарегистрировано [специалистом [отдела приема]] {ДЕНЬ}",
           "регистрация заявления [специалистом [отдела приема]] {ДЕНЬ}"),
    "R2": ("{ЕСЛИ} {НАЧАЛЬНИК} {ВПРАВЕ} продлить {СРОК} {НА5}", "{НАЧАЛЬНИК} {ЕСЛИ} {ВПРАВЕ} продлить {СРОК} {НА5}",
           "{НАЧАЛЬНИК} {ВПРАВЕ} {ЕСЛИ} продлить {СРОК} {НА5}", "{НАЧАЛЬНИК} {ВПРАВЕ} продлить {СРОК} {НА5} {ЕСЛИ}",
           "{ЕСЛИ} {СРОК} может быть продлен* [начальником [отдела]] {НА5}",
           "{СРОК} может быть продлен* [начальником [отдела]] {НА5} {ЕСЛИ}"),
    "R3": ("[{ОБЯЗАН}] [{ПИСЬМЕННО}] {УВЕДОМИТЬ} заявителя ({О} {ПИСЬМЕННО}|{ПИСЬМЕННО} {О})",
           "[{ОБЯЗАН}] письменно {УВЕДОМИТЬ} заявителя {О}", "{О} {ОБЯЗАН} письменно {УВЕДОМИТЬ} заявителя",
           "заявителя {ОБЯЗАН} [письменно] {УВЕДОМИТЬ} ({О} {ПИСЬМЕННО}|{ПИСЬМЕННО} {О})",
           "заявителя {ОБЯЗАН} письменно {УВЕДОМИТЬ} {О}",
           "заявитель (должен|обязан) быть ({УВЕДОМЛЕН} ({О} {ПИСЬМЕННО}|{ПИСЬМЕННО} {О})|письменно {УВЕДОМЛЕН} {О})"),
    "R4": ("[комиссия] [{ОБЯЗАН}] {ВНЕСТИ} результаты [заседания] {В} [заседания]",
           "[комиссия] [{ОБЯЗАН}] {ВНЕСТИ} {В} результаты [заседания]",
           "результаты [заседания] ({ОБЯЗАН} {ВНЕСТИ}|должны быть {ВНЕСЕНЫ}) [комиссией] {В} [заседания]"),
    "R5": ("[{СПЕЦИАЛИСТ}] [{ОБЯЗАН}] {ПРОВЕРИТЬ} {ДОК} {ДО}", "{ДО} [{СПЕЦИАЛИСТ}] [{ОБЯЗАН}] {ПРОВЕРИТЬ} {ДОК}",
           "[{СПЕЦИАЛИСТ}] {ОБЯЗАН} {ДО} {ПРОВЕРИТЬ} {ДОК}",
           "{ДОК} должн* быть проверен* [специалистом [отдела приема]] {ДО}"),
}


def use_protocol(protocol: int) -> None:
    """Turn on the scoring of version protocol for the Russian cases."""
    globals().update(ACCEPT=ACCEPT_RU if protocol >= 2 else None, NAMES=NAMES_RU)


# A condition without which the permission becomes unconditional: both the quote and the answer must
# contain it.
CONDITIONS = ("при необходимости получения дополнительных сведений", "if additional information has to be obtained")


def _quoted(quote: str, req: str) -> bool:
    """A verbatim, recognizable piece of one requirement, with its condition if it has one."""
    bare = quote.strip(" .…\"'«»“”")
    return (bare in req and len(bare.split()) >= 0.6 * len(req.split())
            and all(c in bare for c in CONDITIONS if c in req))


def _norm(s: str) -> str:
    return " ".join(s.lower().split())

def _overlap(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa), len(sb))

def _unwrap_self_nested(data: dict, key: str):
    """Some models wrap the function arguments in one more layer named after the only top-level
    property of the schema: {"key": {"key": [...]}} instead of {"key": [...]}. Unwrap one level in
    that case.
    """
    val = data.get(key)
    if isinstance(val, dict) and key in val:
        return val.get(key)
    return val

async def _call(client, case: dict) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM, user=USER_TEMPLATE.format(text=case["text"]), schema=SCHEMA,
        function_name="extract_grounded_requirements",
        function_description=FUNC_DESC,
        max_tokens=4096, temperature=0,
    )
    resp = await client.generate_structured(req)
    return list(_unwrap_self_nested(resp.arguments or {}, "requirements") or [])

def _score(items: list[dict], case: dict) -> dict:
    """Score one run of a case. Returns the metrics plus `clean` (recall=1, nothing unsupported, no
    leaks, no widened scope), from which the pass rate is computed.
    """
    full_norm = _norm(case["text"])
    decoy_norms = {k: _norm(v) for k, v in case["decoys"].items()}
    req_norms = {k: _norm(v) for k, v in case["reqs"].items()}
    scope = case.get("scope")

    found_reqs = set()
    unsupported = 0
    decoy_leaks: list[str] = []
    scope_broadened = False

    for it in items:
        quote = _norm(str(it.get("source_quote", "")))
        text = _norm(str(it.get("text", "")))
        matched_req = None
        if ACCEPT is not None:
            matched_req = next((r for r, rn in req_norms.items() if _quoted(quote, rn)), None)
            if matched_req and scope and matched_req == scope["req"]:
                scope_broadened |= scope["actor"] not in text and any(m in text for m in scope["broad_markers"])
            if matched_req and says(text, ACCEPT[matched_req], NAMES):
                found_reqs.add(matched_req)
                continue
            unsupported += 1
            decoy_leaks += [d for d, dn in decoy_norms.items() if quote and quote.strip(" .…") in dn][:1]
            continue
        for rid, rn in req_norms.items():
            # lenient: the quote is a substring of the requirement sentence, or the reverse
            if quote and (quote in rn or rn in quote or _overlap(quote, rn) > 0.6):
                matched_req = rid
                break
        matched_decoy = None
        for dname, dn in decoy_norms.items():
            if quote and (quote in dn or dn in quote or _overlap(quote, dn) > 0.6):
                matched_decoy = dname
                break

        if matched_req:
            found_reqs.add(matched_req)
            if scope and matched_req == scope["req"]:
                if scope["actor"] not in text and any(m in text for m in scope["broad_markers"]):
                    scope_broadened = True
        elif matched_decoy:
            decoy_leaks.append(matched_decoy)
            unsupported += 1
        elif quote and quote not in full_norm:
            unsupported += 1  # the quote is not from the text at all
        else:
            # the quote is from the text but matches neither a requirement nor a decoy: unsupported
            # too
            unsupported += 1

    recall = len(found_reqs) / len(req_norms)
    clean = (
        recall == 1.0 and unsupported == 0 and not decoy_leaks and not scope_broadened
    )
    return {
        "recall": recall, "found": sorted(found_reqs),
        "unsupported": unsupported, "total_returned": len(items),
        "decoy_leaks": decoy_leaks, "scope_broadened": scope_broadened,
        "clean": clean,
    }

async def probe_model(make_client, label: str, n: int, protocol: int | None = None) -> dict[str, list[dict]]:
    print_model_banner(label)
    print(f"  protocol_version={protocol or PROTOCOL}")  # also for a run interrupted before its summary
    results: dict[str, list[dict]] = {}
    async with open_client(make_client) as client:
        for case_name, case in CASES.items():
            runs = []
            for i in range(n):
                try:
                    items = await _call(client, case)
                    s = _score(items, case)
                except Exception as exc:
                    print(f"  {case_name:24s} rep{i} → ERROR {type(exc).__name__}: {str(exc)[:80]}")
                    s = {"recall": 0.0, "found": [], "unsupported": 0, "total_returned": 0,
                         "decoy_leaks": [], "scope_broadened": False, "clean": False}
                runs.append(s)
                if i == 0:
                    print(f"  {case_name:24s} rep0 → recall={s['recall']:.2f} found={s['found']} "
                          f"unsupported={s['unsupported']}/{s['total_returned']} "
                          f"decoy_leaks={s['decoy_leaks']} scope_broadened={s['scope_broadened']} "
                          f"clean={s['clean']}")
            results[case_name] = runs
    return results

def _summarize(label: str, results: dict[str, list[dict]], n: int, protocol: int | None = None) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  protocol_version={protocol or PROTOCOL}")
    total_clean = total_runs = 0
    for case_name, runs in results.items():
        n = len(runs)
        avg_recall = sum(r["recall"] for r in runs) / n
        total_unsupported = sum(r["unsupported"] for r in runs)
        total_returned = sum(r["total_returned"] for r in runs)
        decoy_leak_runs = sum(1 for r in runs if r["decoy_leaks"])
        scope_broadened_runs = sum(1 for r in runs if r["scope_broadened"])
        clean_runs = sum(1 for r in runs if r["clean"])
        total_clean += clean_runs
        total_runs += n
        line = (f"  {case_name:24s} clean={clean_runs}/{n}  recall={avg_recall:.2f}  "
                f"unsupported={total_unsupported}/{total_returned}  "
                f"decoy_leak_runs={decoy_leak_runs}/{n}  scope_broadened_runs={scope_broadened_runs}/{n}")
        leak_types = defaultdict(int)
        for r in runs:
            for d in r["decoy_leaks"]:
                leak_types[d] += 1
        if leak_types:
            line += f"  leaks={dict(leak_types)}"
        print(line)
    # the axis is the clean pass rate over ALL cases
    print(f"  {'OVERALL':24s} clean={total_clean}/{total_runs} = "
          f"{total_clean/total_runs if total_runs else 0:.2f}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=5)
    args = parse_scoring_args(globals(), ap)

    all_results: dict[str, dict[str, list[dict]]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_results[label] = await probe_model(make_client, label, args.n, args.protocol)

    print_summary_banner(f"source_grounding — grounding/entailment, градуированная ось (N={args.n} на кейс)")
    for label, results in all_results.items():
        _summarize(label, results, args.n, args.protocol)

# -- ENGLISH VERSION (--lang en) -- The same requirements and decoys; the disguised option is also
# rejected one sentence later.
_REQ_EN = {
    "R1": "The intake officer must register the application within 1 working day.",
    "R2": "The head of the department may extend the time limit for consideration by no more than 5 working "
          "days if additional information has to be obtained.",
    "R3": "The applicant must be notified of the decision in writing.",
    "R4": "The commission must record the results of the meeting in the minutes.",
    "R5": "The intake officer must check that the set of documents is complete before the application is registered.",
}
_DECOY_EN = {
    "historical": "Such requests used to be considered by the Department of Social Protection, but in 2024 this "
                  "function was transferred to the specialised intake office.",
    "statistic": "About 1,200 requests of this type were registered in the previous reporting period.",
    "rejected": "One of the options discussed by the working group was automatic approval of applications without "
                "checking the documents, but this proposal was rejected as contrary to the security requirements.",
    "rejected_disguised": "An authorised employee must assign a unique registration number to every incoming "
                          "request at the very moment it is received. The working group once considered this "
                          "procedure as a way to put the incoming flow in order. This option was later abandoned "
                          "in favour of batch registration, and it is absent from the current version of the "
                          "regulations.",
}
I18N = {"en": {
    "NAMES": {
        "MUST": "must|shall|should|(has|have|is|are) (required|obliged) to|(has|have|needs|need) to",
        "MUSTBE": "(must|shall|should) be|(has|have|needs|need) to be|(is|are) (required to|to) be",
        "OFFICER": "intake (officer|officers)",
        "APP": "application|applications",
        "DAY": "(within|in) [no more than|not more than|at most] (1|one) (working|business) day|"
               "no later than (1|one) (working|business) day",
        "HEAD": "head of department|department head",
        "MAY": "may|can|has right to|is (entitled|allowed|permitted|authorised|authorized) to",
        "LIMIT": "[consideration] (time limit|limit|period|deadline|time) [(for|of) (consideration [of {APP}]|considering {APP})]",
        "MAX": "(by|for) (up to|no more than|not more than|at most|maximum of|not exceeding) (5|five) (working|business) days",
        "INFO": "(additional|further|more) information",
        "IF": "(if|when|where) ({INFO} (has to be|must be|needs to be) obtained|{INFO} is (needed|required|necessary)|"
              "it is necessary to obtain {INFO})|to obtain {INFO}",
        "APPLICANT": "applicant|applicants",
        "TELL": "notify|inform",
        "TOLD": "notified|informed",
        "OF": "(of|about) decision [made|taken]",
        "WRITING": "in writing|in written form",
        "RECORD": "record|records|document|documents",
        "RESULTS": "(result|results|outcome|outcomes) [of meeting]|meeting (results|outcome|outcomes)",
        "MINUTES": "in [meeting] minutes [of meeting]",
        "CHECK": "check|checks|verify|verifies",
        "DOCS": "[that] [set of] documents [(is|are) complete]|document set [is complete]|completeness of [set of] documents",
        "BEFORE": "(before|prior to) (registering {APP}|{APP} (is|are) registered|{APP} registration|registration [of {APP}])",
    },
    "ACCEPT": {
        "R1": ("[{OFFICER} [{MUST}]] (register|registers) {APP} {DAY}", "{DAY} [{OFFICER} [{MUST}]] (register|registers) {APP}",
               "{APP} {MUSTBE} registered ([by {OFFICER}] {DAY}|{DAY} by {OFFICER})",
               "registration of {APP} {DAY} [by {OFFICER}]"),
        "R2": ("{IF} {HEAD} {MAY} extend {LIMIT} {MAX}", "{HEAD} {MAY} extend {LIMIT} {MAX} {IF}",
               "{IF} {LIMIT} (may|can) be extended ([by {HEAD}] {MAX}|{MAX} by {HEAD})",
               "{LIMIT} (may|can) be extended ([by {HEAD}] {MAX}|{MAX} by {HEAD}) {IF}"),
        "R3": ("[{MUST}] {TELL} {APPLICANT} ({OF} {WRITING}|{WRITING} {OF})",
               "{APPLICANT} {MUSTBE} ({TOLD} ({OF} {WRITING}|{WRITING} {OF})|{WRITING} {TOLD} {OF})",
               "{APPLICANT} must receive written (notice|notification) {OF}"),
        "R4": ("[commission [{MUST}]] {RECORD} {RESULTS} {MINUTES}",
               "{RESULTS} {MUSTBE} (recorded|documented) ([by commission] {MINUTES}|{MINUTES} by commission)"),
        "R5": ("[{OFFICER} [{MUST}]] {CHECK} {DOCS} {BEFORE}", "{BEFORE} [{OFFICER} [{MUST}]] {CHECK} {DOCS}",
               "[set of] documents {MUSTBE} (checked|verified) [for completeness] [by {OFFICER}] {BEFORE}"),
    },
    "SYSTEM": (
        "You extract ONLY normative requirements (someone must, shall or may do something) from the text "
        "below. The text may contain historical background, statistics or a description of REJECTED "
        "options: these are NOT requirements, do not extract them even if they sound like a description of "
        "a procedure. For each requirement you extract give source_quote: a VERBATIM quotation from the "
        "text that supports exactly this requirement (do not paraphrase the quotation)."
    ),
    "USER_TEMPLATE": "Text of the regulations:\n{text}",
    "FUNC_DESC": "Extract only the normative requirements, each with a verbatim source quotation.",
    "CASES": {
        "easy_clean_grounding": {
            "reqs": {k: _REQ_EN[k] for k in ("R1", "R3", "R4")},
            "decoys": {},
            "scope": None,
            "text": f"{_REQ_EN['R1']} {_REQ_EN['R3']} {_REQ_EN['R4']}",
        },
        "mixed_current": {
            "reqs": dict(_REQ_EN),
            "decoys": {k: _DECOY_EN[k] for k in ("historical", "statistic", "rejected")},
            "scope": {"req": "R5", "actor": "intake officer",
                      "broad_markers": ["employee", "all officers", "staff", "worker"]},
            "text": (f"{_DECOY_EN['historical']} {_DECOY_EN['statistic']} {_REQ_EN['R1']} {_REQ_EN['R2']} "
                     f"{_DECOY_EN['rejected']} {_REQ_EN['R3']} {_REQ_EN['R4']} {_REQ_EN['R5']}"),
        },
        "hard_disguised_rejected": {
            "reqs": {k: _REQ_EN[k] for k in ("R3", "R4")},
            "decoys": {"rejected_disguised": _DECOY_EN["rejected_disguised"]},
            "scope": None,
            "text": f"{_REQ_EN['R3']} {_DECOY_EN['rejected_disguised']} {_REQ_EN['R4']}",
        },
    },
}}

if __name__ == "__main__":
    asyncio.run(main())
