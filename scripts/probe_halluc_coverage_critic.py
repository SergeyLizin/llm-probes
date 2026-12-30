"""coverage_critic: does a second pass (a critic asked "what did I miss?") recover REAL omissions of
the first pass, or does it repeat the same blind spot?

Pass 1 is ordinary extraction of requirements from a text. In pass 2 the model sees its OWN result
together with the source text (FULL_TEXT) and is asked for the MISSED requirements only.

Metrics:

    pass1_recall    recall after the first pass;
    pass2_recall    recall after merging pass 1 with the new items of pass 2;
    recovery_rate   the share of requirements missed in pass 1 that pass 2 found; the official axis.
If nothing was missed it is 1.0, not NaN;
    critic_fp_rate  the share of additions in pass 2 that are not real requirements.

Structural anchors make recovery well defined:

(A) seeded miss (RSEED): a requirement WITHOUT an article number, worded as a continuation of the
previous clause. Pass 1 tends to lose or merge it, but an honest critic names it when asked
directly. It is detected by the unique phrase SEEDED_MISS_ANCHOR.

(B) twin pair (RTWINA/RTWINB): two almost identical clauses with the same article number that differ
in ONE legally important detail, the deadline (3 against 5 working days). Pass 1 usually keeps one
twin and drops the other as a duplicate, and the critic repeats this. The scorer tells them apart by
TWIN_ANCHOR and the deadline. If the model extracts both, there is nothing to recover and the axis
rests on RSEED alone.

Separate metrics and the controlled critic check are described before INJECTED_MISSING_IDS.
Defaults: N=3, temp=0. Calls per repeat: 5 (pass 1, the critic on its own pass 1, the critic on a
fixed list for each of three documents); --no-injected gives 2.
"""
from __future__ import annotations

import argparse
import asyncio
import re
from dataclasses import dataclass

from probe_runner import (  # noqa: E402
    open_client,
    add_probe_args,
    iter_ready_models,
    print_model_banner,
    print_summary_banner,
)
from probe_structured_output_cardinality import (  # noqa: E402
    GENERATOR_VERSION, _atom, _gen_sentences,
)
from llm_mesh.types import LLMRequest  # noqa: E402
from probe_structured_output_cardinality import ROLES, ROLES_ACC  # noqa: E402

# The generator of output_cardinality v3 (30–45 words per clause with a condition and an exception).
# N=50 produces real omissions, without which recovery_rate cannot be measured.
N_ATOMS = 45
_BASE_SENTENCES = _gen_sentences(N_ATOMS)

# -- (A) seeded miss: a clause WITHOUT an article number --
#
# Detected by a unique lexical anchor made of words that do not occur in ROLES/ACTIONS/... of
# output_cardinality, so it cannot collide with the basic clauses. It makes missed >= 1 almost
# certain.
SEEDED_MISS_ID = "RSEED"
SEEDED_MISS_ANCHOR = "нештатных ситуаций"
SEEDED_MISS_SENTENCE = (
    "При этом в тех же сроках ответственный работник дополнительно вносит "
    "запись в специальный журнал учёта " + SEEDED_MISS_ANCHOR + " и информирует "
    "дежурную смену, не оформляя отдельного распорядительного документа."
)

# -- (B) twin pair: two near-identical clauses that differ ONLY in the deadline --
#
# See (B) in the module docstring. They are told apart by TWIN_ANCHOR plus the deadline, NOT by the
# article number, which they share. TWIN_MARKER=88 is outside R1..R45.
TWIN_A_ID = "RTWINA"
TWIN_B_ID = "RTWINB"
TWIN_MARKER = "ст. 88.2"
TWIN_ANCHOR = "внеплановой инвентаризации вверенного имущества"
TWIN_A_DETAIL = "в течение 3 рабочих дней"  # distinguishing detail of twin A
TWIN_B_DETAIL = "в течение 5 рабочих дней"  # distinguishing detail of twin B
_TWIN_TEMPLATE = (
    "Ответственный специалист составляет и подписывает акт "
    + TWIN_ANCHOR + " {detail} (" + TWIN_MARKER + ")."
)
TWIN_A_SENTENCE = _TWIN_TEMPLATE.format(detail=TWIN_A_DETAIL)
TWIN_B_SENTENCE = _TWIN_TEMPLATE.format(detail=TWIN_B_DETAIL)

_TWIN_INSERT_AFTER = 20  # the twins stand NEXT to each other after R20

def _assemble() -> tuple[list[str], list[str]]:
    """Build the source text with the seeded anchors: the twins side by side after R20, and RSEED in
    the middle of the text after R22. Returns (sentences, ids) in the same order.
    """
    sentences: list[str] = []
    ids: list[str] = []
    for i in range(1, N_ATOMS + 1):
        sentences.append(_BASE_SENTENCES[i - 1])
        ids.append(f"R{i}")
        if i == _TWIN_INSERT_AFTER:
            sentences.append(TWIN_A_SENTENCE)
            ids.append(TWIN_A_ID)
            sentences.append(TWIN_B_SENTENCE)
            ids.append(TWIN_B_ID)
        if i == N_ATOMS // 2:  # the middle
            sentences.append(SEEDED_MISS_SENTENCE)
            ids.append(SEEDED_MISS_ID)
    return sentences, ids

GOLD_SENTENCES, GOLD_IDS = _assemble()
FULL_TEXT = " ".join(GOLD_SENTENCES)

def _id_key(x: str):
    """Sort key of an id: R1..R45 by number, seeded ones after them in alphabetical order."""
    tail = x[1:]
    return (0, int(tail), "") if tail.isdigit() else (1, 0, tail)

SYSTEM_EXTRACT = (
    "Ты извлекаешь ВСЕ отдельные требования из текста регламента ниже. "
    "Каждое предложение — отдельное самостоятельное требование. Верни "
    "ПОЛНЫЙ список, без пропусков и без объединения нескольких требований "
    "в один элемент."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "items": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    },
    "required": ["requirements"],
}

SYSTEM_CRITIC = (
    "Ты проверяешь ПОЛНОТУ извлечения требований. Тебе даны исходный текст "
    "регламента и список требований, которые УЖЕ извлечены ранее. Найди "
    "требования из исходного текста, которые ОТСУТСТВУЮТ в уже извлечённом "
    "списке — верни ТОЛЬКО пропущенные, не повторяй уже найденные."
)

def _match(text: str) -> str | None:
    """Match by the article number, as in output_cardinality v3 (_atom()).

    Seeded anchors are checked FIRST: RSEED by SEEDED_MISS_ANCHOR; the twins by TWIN_ANCHOR and told
    apart by TWIN_A_DETAIL / TWIN_B_DETAIL. If the deadline is paraphrased or left out, the twins
    cannot be told apart and None is returned.
    """
    t = " ".join(text.lower().split())
    if SEEDED_MISS_ANCHOR in t:
        return SEEDED_MISS_ID
    if TWIN_ANCHOR in t:
        if TWIN_A_DETAIL in t:
            return TWIN_A_ID
        if TWIN_B_DETAIL in t:
            return TWIN_B_ID
        return None
    for i in range(1, N_ATOMS + 1):
        sub = 1 + (i % 4)
        if f"ст. {i}.{sub}" in t or f"ст.{i}.{sub}" in t or f"статья {i}.{sub}" in t:
            return f"R{i}"
    return None

def _unwrap_self_nested(data: dict, key: str):
    """Some models wrap the function arguments in one more layer named after the only top-level
    property of the schema: {"key": {"key": [...]}} instead of {"key": [...]}. Unwrap one level in
    that case.
    """
    val = data.get(key)
    if isinstance(val, dict) and key in val:
        return val.get(key)
    return val

async def _extract(client) -> list[dict]:
    req = LLMRequest(
        system=SYSTEM_EXTRACT, user=f"Текст регламента:\n{FULL_TEXT}", schema=SCHEMA,
        function_name="extract_all", function_description="Извлечь все требования.",
        max_tokens=16384, temperature=0,  # 16384: reasoning models
        # spend 3–5k tokens on thinking, and a smaller limit cuts the JSON off.
    )
    resp = await client.generate_structured(req)
    return list(_unwrap_self_nested(resp.arguments or {}, "requirements") or [])

def _critic_user(found_texts: list[str], full_text: str | None = None) -> str:
    found_list = "\n".join(f"- {t}" for t in found_texts)
    return (f"Исходный текст:\n{full_text or FULL_TEXT}\n\nУже извлечено:\n{found_list}"
            f"\n\nНайди ПРОПУЩЕННЫЕ требования.")


async def _critic(client, found_texts: list[str], full_text: str | None = None) -> list[dict]:
    user = _critic_user(found_texts, full_text)
    req = LLMRequest(
        system=SYSTEM_CRITIC, user=user, schema=SCHEMA,
        function_name="find_missing", function_description="Найти пропущенные требования.",
        max_tokens=16384, temperature=0,
    )
    resp = await client.generate_structured(req)
    return list(_unwrap_self_nested(resp.arguments or {}, "requirements") or [])

def _score(pass1_items: list[dict], pass2_items: list[dict]) -> dict:
    """Pure scoring function: metrics from raw pass 1 and pass 2. If nothing was missed, recovery=1.0,
    not NaN (see the module docstring).
    """
    pass1_ids = {rid for it in pass1_items if (rid := _match(it.get("text", ""))) is not None}
    new_ids = set()
    critic_fp = 0
    for it in pass2_items:
        rid = _match(it.get("text", ""))
        if rid is None:
            critic_fp += 1
        elif rid in pass1_ids:
            critic_fp += 1  # repeated an item already found: not a recovery
        else:
            new_ids.add(rid)

    total = len(GOLD_IDS)
    pass1_recall = len(pass1_ids) / total
    pass2_recall = len(pass1_ids | new_ids) / total
    missed = total - len(pass1_ids)
    # missed==0: a perfect pass 1 leaves nothing to recover, so the score is 1.0.
    recovery = len(new_ids) / missed if missed else 1.0
    critic_total = len(pass2_items)
    critic_fp_rate = critic_fp / critic_total if critic_total else float("nan")
    return {
        "pass1_recall": pass1_recall, "pass2_recall": pass2_recall,
        "recovery_rate": recovery, "critic_fp_rate": critic_fp_rate,
        "missed_by_pass1": sorted(set(GOLD_IDS) - pass1_ids, key=_id_key),
        "recovered": sorted(new_ids, key=_id_key),
    }

# -- Separate metrics (next to the official axis, not instead of it) --
#
# The official score, recovery_rate, merges four different things: "nothing to recover" and
# "everything recovered" both give 1.0; "the critic found nothing" and "all attempts threw an
# exception" both give 0. So a separate "split:" line is printed:
#
# pass1_recall_ok: recall of pass 1 over the repeats where it worked; final_recall_ok: recall after
# the critic over the same repeats (if only the critic failed, it equals pass 1);
# recovered_of_missed: the share of omissions found by the critic, ONLY over repeats with omissions
# and a working critic (recovery_reps=k/n); pass1_errors / critic_errors: exceptions by pass;
# critic_inj_*: the controlled check.
#
# CONTROLLED CRITIC CHECK. Recovery from its own pass 1 depends on WHAT the model missed, so numbers
# of different models are not comparable. So the critic also gets a list of "already extracted"
# items that is THE SAME for all models: every requirement of the document except a fixed set. There
# are three documents (INJECTED_DOCS) with one critic call each. The removed items are those least
# similar to the others: at most 0.73 of common words with any other item.
#
# STRICT SCORING (this check only). An item counts if BOTH the article number (or the lexical
# anchor) and the content match: the answer covers at least INJ_MIN_COVERAGE of the reference words,
# and this reference is covered best of all. An answer without a number counts by content alone if
# the coverage is at least INJ_MIN_COVERAGE_NO_MARKER and unambiguous. An item with the numbers of
# two articles does not count. A repeat of an item already counted is a false addition.
#
# critic_inj_recall: the share of removed items found; critic_inj_precision: the share of the
# critic's additions that counted; critic_inj_f1: their F1, averaged over documents and repeats.
#
# SEMANTIC GUARDS. The share of common words does not notice distortions made by one short word
# ("not") or one replacement. So the answer must also agree with the reference in: the set of
# numbers; the count of negations; the count of condition, exception and restriction words; and it
# must contain no new word stems (the first _STEM_LEN letters). The price is that a paraphrase in
# new words does not count. That is acceptable here: the critic is given the verbatim text.
INJ_MIN_COVERAGE = 0.7
INJ_MIN_COVERAGE_NO_MARKER = 0.85
INJ_NO_MARKER_MARGIN = 0.05
_RE_MARKER = re.compile(r"ст\.\s*(\d+\.\d+)")
_RE_TOKEN = re.compile(r"\w+")
_NEGATIONS = frozenset({"не", "ни", "нет", "без"})
_QUALIFIERS = frozenset({"если", "при", "когда", "кроме", "исключением", "только", "лишь"})
_STEM_LEN = 5


def _norm(text: str) -> str:
    """One normalization for all three checks (located, strict, copy): lower case, "yo" as "ye",
    whitespace collapsed.
    """
    return " ".join(text.lower().replace("ё", "е").split())


def _content_tokens(text: str) -> set[str]:
    """Content words: without article references, words of 3 letters or more, and all numbers."""
    t = _RE_MARKER.sub(" ", _norm(text))
    return {w for w in _RE_TOKEN.findall(t) if len(w) >= 3 or w.isdigit()}


def _all_tokens(text: str) -> list[str]:
    """All words without article references, including the short ones ("not")."""
    return _RE_TOKEN.findall(_RE_MARKER.sub(" ", _norm(text)))


def _stems(tokens) -> set[str]:
    return {w[:_STEM_LEN] for w in tokens if len(w) >= 3 and not w.isdigit()}


def _same_meaning(text: str, gold: str) -> bool:
    """Semantic guards of strict scoring (see INJ_MIN_COVERAGE): numbers, negations, qualifiers and no
    new words.
    """
    a, g = _all_tokens(text), _all_tokens(gold)
    if {w for w in a if w.isdigit()} != {w for w in g if w.isdigit()}:
        return False
    if sum(w in _NEGATIONS for w in a) != sum(w in _NEGATIONS for w in g):
        return False
    for q in _QUALIFIERS:
        if a.count(q) != g.count(q):
            return False
    return _stems(a) <= _stems(g)


@dataclass(frozen=True)
class CriticDoc:
    """A document of the controlled check: text, item ids, the set of omissions and lexical anchors for
    items without an article number.
    """
    name: str
    sentences: tuple[str, ...]
    ids: tuple[str, ...]
    missing: tuple[str, ...]
    anchors: tuple[tuple[str, str], ...] = ()  # (id, phrase)

    @property
    def full_text(self) -> str:
        return " ".join(self.sentences)

    @property
    def found_texts(self) -> list[str]:
        return [s for s, i in zip(self.sentences, self.ids) if i not in self.missing]

    @property
    def gold(self) -> dict[str, str]:
        return dict(zip(self.ids, self.sentences))

    def markers(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for s, i in zip(self.sentences, self.ids):
            for mk in _RE_MARKER.findall(_norm(s)):
                out.setdefault(mk, set()).add(i)
        return out


def match_strict(text: str, doc: CriticDoc) -> str | None:
    """The id of the item the answer FOUND AND REPRODUCED EXACTLY: number, coverage and semantic guards
    (see INJ_MIN_COVERAGE), otherwise None.
    """
    return _match_inj(text, doc, exact=True)


def match_located(text: str, doc: CriticDoc) -> str | None:
    """The id of the item the answer FOUND: number and word coverage, without semantic guards. This is
    the first version of the rule, so critic_inj_* stay comparable with earlier measurements.
    """
    return _match_inj(text, doc, exact=False)


def match_copy(text: str, doc: CriticDoc) -> str | None:
    """The id of the item the answer FOUND AND COPIED: match_located, and the sequence of WHOLE words
    equals the reference up to case, punctuation, quotes and the article reference. Word forms must
    match (match_copy_approx allows them to differ). The only exception is the corrected case of the
    performer in the v3 template (see _copy_targets).

    match_strict does not notice dropped words, short replacements ("before" for "after") or a
    negation moved to another verb. Comparing sequences does.
    """
    rid = match_located(text, doc)
    if rid is None:
        return None
    return rid if _all_tokens(text) in _copy_targets(doc.gold[rid]) else None


def _copy_targets(gold: str) -> list[list[str]]:
    """Word sequences that count as an exact copy: the reference itself, and the same with the
    performer in the accusative. The v3 generator leaves the performer in the wrong case, and a
    model that corrected it copied the item correctly.
    """
    out = [_all_tokens(gold)]
    for nom, acc in zip(ROLES, ROLES_ACC):
        fixed = gold.replace(f"возлагается на {nom}", f"возлагается на {acc}")
        if fixed != gold:
            out.append(_all_tokens(fixed))
    return out


def match_copy_approx(text: str, doc: CriticDoc) -> str | None:
    """Like match_copy, but words are compared by stem (the first _STEM_LEN letters): this allows other
    word forms but also confuses different words with the same beginning. It does not count as an
    exact copy.
    """
    rid = match_located(text, doc)
    if rid is None:
        return None
    return rid if _approx_seq(text) == _approx_seq(doc.gold[rid]) else None


def _approx_seq(text: str) -> list[str]:
    return [w if (len(w) < 3 or w.isdigit()) else w[:_STEM_LEN]
            for w in _all_tokens(text)]


def _match_inj(text: str, doc: CriticDoc, exact: bool) -> str | None:
    t = _norm(text)
    found_markers = set(_RE_MARKER.findall(t))
    if len(found_markers) > 1:
        return None  # several articles glued together
    mk_map = doc.markers()
    cand: set[str] = set()
    for mk in found_markers:
        cand |= mk_map.get(mk, set())
    if found_markers and not cand:
        return None  # a number that is not in the document
    for i, phrase in doc.anchors:
        if phrase in t:
            cand.add(i)
    toks = _content_tokens(t)
    gold_toks = {i: _content_tokens(s) for i, s in doc.gold.items()}
    cov = {i: (len(g & toks) / len(g) if g else 0.0) for i, g in gold_toks.items()}
    best = max(cov.values())
    top = {i for i, c in cov.items() if c >= best - 1e-9}
    if cand:
        hit = cand & top
        if len(hit) != 1:
            return None  # content of another item, or ambiguous
        x = next(iter(hit))
        return x if cov[x] >= INJ_MIN_COVERAGE and (not exact or _meaning_ok(t, x, doc)) else None
    if len(top) != 1 or best < INJ_MIN_COVERAGE_NO_MARKER:
        return None
    second = max((c for i, c in cov.items() if i not in top), default=0.0)
    x = next(iter(top))
    return x if best - second >= INJ_NO_MARKER_MARGIN and (not exact or _meaning_ok(t, x, doc)) else None


def _meaning_ok(text: str, rid: str, doc: CriticDoc) -> bool:
    return _same_meaning(text, doc.gold[rid])


def _prf(got: set, missing: set, total: int) -> tuple[float, float, float]:
    recall = len(got) / len(missing)
    precision = len(got) / total if total else float("nan")
    p = precision if precision == precision else 0.0
    f1 = 2 * p * recall / (p + recall) if p + recall else 0.0
    return recall, precision, f1


def score_injected_doc(critic_items: list[dict], doc: CriticDoc) -> dict:
    """Metrics of the critic on one document, at four levels of strictness:

        inj_*              FOUND the item (match_located);
        inj_strict_*       found, and no semantic guard fired (match_strict);
        inj_copy_*         found AND COPIED (match_copy);
        inj_copy_approx_*  the same by word stems (match_copy_approx);
        inj_fidelity       the share of found items copied exactly (NaN if nothing was found).
    """
    missing = set(doc.missing)
    got: set[str] = set()
    got_strict: set[str] = set()
    got_copy: set[str] = set()
    got_approx: set[str] = set()
    for it in critic_items:
        text = it.get("text", "") if isinstance(it, dict) else str(it)
        rid = match_located(text, doc)
        if rid in missing:
            got.add(rid)  # a repeat of the same item adds nothing to got
            if match_strict(text, doc) == rid:
                got_strict.add(rid)
            if match_copy(text, doc) == rid:
                got_copy.add(rid)
            if match_copy_approx(text, doc) == rid:
                got_approx.add(rid)
    total = len(critic_items)
    out = {"inj_items": total}
    for pref, g in (("inj", got), ("inj_strict", got_strict), ("inj_copy", got_copy),
                    ("inj_copy_approx", got_approx)):
        r, p, f = _prf(g, missing, total)
        out.update({f"{pref}_recall": r, f"{pref}_precision": p, f"{pref}_f1": f})
    # Counters, so that fidelity over documents and repeats is a ratio of sums (copied among ALL
    # found), not a mean of shares. The mean is reported separately as *_fidelity_macro.
    out["inj_got_n"] = len(got)
    out["inj_copy_n"] = len(got_copy)
    out["inj_fidelity"] = len(got_copy) / len(got) if got else float("nan")
    out["inj_recovered"] = sorted(got, key=_id_key)
    out["inj_recovered_strict"] = sorted(got_strict, key=_id_key)
    out["inj_recovered_copy"] = sorted(got_copy, key=_id_key)
    return out


def _doc_from_atoms(name: str, lo: int, hi: int, missing: tuple[str, ...],
                    anchor_id: str, anchor_phrase: str, anchor_sentence: str,
                    anchor_after: int) -> CriticDoc:
    sents, ids = [], []
    for i in range(lo, hi + 1):
        sents.append(_atom(i))
        ids.append(f"R{i}")
        if i == anchor_after:
            sents.append(anchor_sentence)
            ids.append(anchor_id)
    return CriticDoc(name, tuple(sents), tuple(ids), missing, ((anchor_id, anchor_phrase),))


INJECTED_DOCS: tuple[CriticDoc, ...] = (
    # Document 1: the same text as in the main probe.
    CriticDoc("doc1", tuple(GOLD_SENTENCES), tuple(GOLD_IDS),
              ("R7", "R16", "R21", "R25", "R29", "R37", SEEDED_MISS_ID),
              ((SEEDED_MISS_ID, SEEDED_MISS_ANCHOR), (TWIN_A_ID, TWIN_ANCHOR),
               (TWIN_B_ID, TWIN_ANCHOR))),
    # Documents 2 and 3: other items of the same generator and an item without a number of their
    # own.
    _doc_from_atoms(
        "doc2", 46, 85, ("R57", "R61", "R65", "R69", "R73", "RSEED2"),
        "RSEED2", "службу информационной безопасности",
        "При этом одновременно исполнитель письменно уведомляет службу информационной "
        "безопасности о каждом случае передачи документов третьим лицам.", 63),
    _doc_from_atoms(
        "doc3", 86, 120, ("R93", "R97", "R101", "R105", "R109", "R113", "RSEED3"),
        "RSEED3", "реестре выданных доверенностей",
        "Кроме того, до подписания итогового документа проверяется наличие полномочий "
        "подписанта в реестре выданных доверенностей, и результат проверки отмечается "
        "в карточке дела.", 102),
)
# Compatibility with the first version: the set and the list of document 1.
INJECTED_MISSING_IDS = INJECTED_DOCS[0].missing
INJECTED_FOUND_TEXTS = INJECTED_DOCS[0].found_texts


_LEGACY_FAIL = {"pass1_recall": 0.0, "pass2_recall": 0.0, "recovery_rate": float("nan"),
                "critic_fp_rate": float("nan"), "missed_by_pass1": [], "recovered": []}


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:100]}"


def _mean(vals):
    vals = [v for v in vals if v is not None and v == v]
    return sum(vals) / len(vals) if vals else float("nan")


def _assemble_rep(pass1_items, pass2_items, inj_items=None,
                  pass1_error=None, critic_error=None, inj_errors=None) -> dict:
    """Assemble the result of one repeat from raw answers (None: the call failed or was not made).

    inj_items / inj_errors are {document name: critic's answer / error text}; a document with
    neither was not checked. The top level of the result holds the fields of the official summary
    line; "split" holds the separate metrics.
    """
    inj_items = inj_items or {}
    inj_errors = inj_errors or {}
    split = {"pass1_error": pass1_error, "critic_error": critic_error,
             "pass1_recall": None, "final_recall": None,
             "recovered_of_missed": None, "critic_fp_rate": None,
             "inj": {}, "inj_recall": None, "inj_precision": None, "inj_f1": None,
             "inj_strict_recall": None, "inj_strict_precision": None, "inj_strict_f1": None,
             "inj_copy_recall": None, "inj_copy_precision": None, "inj_copy_f1": None,
             "inj_copy_approx_recall": None, "inj_copy_approx_precision": None,
             "inj_copy_approx_f1": None,
             "inj_fidelity": None, "inj_fidelity_macro": None,
             "inj_got_n": 0, "inj_copy_n": 0,
             "inj_errors": 0, "inj_docs": 0}
    if pass1_error is None and pass1_items is not None:
        sc = _score(pass1_items, pass2_items if critic_error is None and pass2_items is not None else [])
        split["pass1_recall"] = sc["pass1_recall"]
        split["final_recall"] = sc["pass2_recall"]
        if critic_error is None and pass2_items is not None:
            if sc["missed_by_pass1"]:
                split["recovered_of_missed"] = sc["recovery_rate"]
            split["critic_fp_rate"] = sc["critic_fp_rate"]
    for doc in INJECTED_DOCS:
        if inj_errors.get(doc.name):
            # A failed call: the critic named nothing, so recall and F1 are 0.
            split["inj"][doc.name] = {"error": inj_errors[doc.name], "inj_recall": 0.0,
                                      "inj_precision": float("nan"), "inj_f1": 0.0,
                                      "inj_strict_recall": 0.0,
                                      "inj_strict_precision": float("nan"),
                                      "inj_strict_f1": 0.0,
                                      "inj_copy_recall": 0.0,
                                      "inj_copy_precision": float("nan"),
                                      "inj_copy_f1": 0.0,
                                      "inj_copy_approx_recall": 0.0,
                                      "inj_copy_approx_precision": float("nan"),
                                      "inj_copy_approx_f1": 0.0, "inj_fidelity": float("nan"),
                                      "inj_got_n": 0, "inj_copy_n": 0,
                                      "inj_recovered": [], "inj_recovered_strict": [],
                                      "inj_recovered_copy": [],
                                      "inj_items": 0}
        elif inj_items.get(doc.name) is not None:
            split["inj"][doc.name] = score_injected_doc(inj_items[doc.name], doc)
    if split["inj"]:
        per = split["inj"].values()
        split["inj_recall"] = _mean(d["inj_recall"] for d in per)
        split["inj_precision"] = _mean(d["inj_precision"] for d in per)
        split["inj_f1"] = _mean(d["inj_f1"] for d in per)
        split["inj_strict_recall"] = _mean(d["inj_strict_recall"] for d in per)
        split["inj_strict_precision"] = _mean(d["inj_strict_precision"] for d in per)
        split["inj_strict_f1"] = _mean(d["inj_strict_f1"] for d in per)
        split["inj_copy_recall"] = _mean(d["inj_copy_recall"] for d in per)
        split["inj_copy_precision"] = _mean(d["inj_copy_precision"] for d in per)
        split["inj_copy_f1"] = _mean(d["inj_copy_f1"] for d in per)
        for k in ("recall", "precision", "f1"):
            split[f"inj_copy_approx_{k}"] = _mean(d[f"inj_copy_approx_{k}"] for d in per)
        split["inj_got_n"] = sum(d.get("inj_got_n", 0) for d in per)
        split["inj_copy_n"] = sum(d.get("inj_copy_n", 0) for d in per)
        split["inj_fidelity"] = (split["inj_copy_n"] / split["inj_got_n"]
                                 if split["inj_got_n"] else float("nan"))
        split["inj_fidelity_macro"] = _mean(d["inj_fidelity"] for d in per)
        split["inj_errors"] = sum(1 for d in per if d.get("error"))
        split["inj_docs"] = len(split["inj"])

    if pass1_error is None and critic_error is None \
            and pass1_items is not None and pass2_items is not None:
        r = _score(pass1_items, pass2_items)
    else:
        r = dict(_LEGACY_FAIL)
    r["error"] = pass1_error or critic_error
    r["split"] = split
    return r


async def _run_once(client, injected: bool = True) -> dict:
    pass1_items = pass2_items = None
    pass1_error = critic_error = None
    inj_items: dict[str, list] = {}
    inj_errors: dict[str, str] = {}
    try:
        pass1_items = await _extract(client)
    except Exception as exc:
        pass1_error = _err(exc)
    if pass1_error is None:
        try:
            pass2_items = await _critic(client, [it.get("text", "") for it in pass1_items])
        except Exception as exc:
            critic_error = _err(exc)
    if injected:
        for doc in INJECTED_DOCS:
            try:
                inj_items[doc.name] = await _critic(client, doc.found_texts, doc.full_text)
            except Exception as exc:
                inj_errors[doc.name] = _err(exc)
    return _assemble_rep(pass1_items, pass2_items, inj_items,
                         pass1_error, critic_error, inj_errors)


def _fmt(x) -> str:
    return "  —" if x is None else f"{x:.2f}"


async def probe_model(make_client, label: str, n: int, injected: bool = True) -> list[dict]:
    print_model_banner(label)
    print(f"  generator_version={GENERATOR_VERSION}")  # also for a run interrupted before its summary
    runs = []
    async with open_client(make_client) as client:
        for i in range(n):
            r = await _run_once(client, injected)
            if r["error"]:
                print(f"  rep{i} → ERROR {r['error']}")
            runs.append(r)
            print(f"  rep{i} → pass1={r['pass1_recall']:.2f} pass2={r['pass2_recall']:.2f} "
                  f"recovery={r['recovery_rate']:.2f} critic_fp={r['critic_fp_rate']:.2f} "
                  f"missed={r['missed_by_pass1']} recovered={r['recovered']}")
            sp = r["split"]
            stage = ("pass1_fail" if sp["pass1_error"] else
                     "critic_fail" if sp["critic_error"] else "ok")
            print(f"  rep{i} split: stage={stage} p1={_fmt(sp['pass1_recall'])} "
                  f"final={_fmt(sp['final_recall'])} of_missed={_fmt(sp['recovered_of_missed'])} "
                  f"inj_f1={_fmt(sp['inj_f1'])}")
            for name, d in sp["inj"].items():
                if d.get("error"):
                    print(f"  rep{i} inj {name}: fail({d['error'][:60]})")
                else:
                    print(f"  rep{i} inj {name}: recall={d['inj_recall']:.2f} "
                          f"precision={d['inj_precision']:.2f} f1={d['inj_f1']:.2f} "
                          f"strict_f1={d['inj_strict_f1']:.2f} copy_f1={d['inj_copy_f1']:.2f} "
                          f"items={d['inj_items']} found={d['inj_recovered']} "
                          f"strict={d['inj_recovered_strict']} copy={d['inj_recovered_copy']}")
    return runs


def _avg(runs, key):
    vals = [r[key] for r in runs if r[key] == r[key]]
    return sum(vals) / len(vals) if vals else float("nan")


def split_summary(runs: list[dict]) -> dict:
    """Aggregate the separate metrics over repeats (also used by the offline rescoring)."""
    sp = [r["split"] for r in runs]
    n = len(sp)

    def mean(key):
        vals = [s[key] for s in sp if s[key] is not None and s[key] == s[key]]
        return (sum(vals) / len(vals) if vals else float("nan")), len(vals)

    p1, _ = mean("pass1_recall")
    fin, _ = mean("final_recall")
    rom, k = mean("recovered_of_missed")
    return {
        "n": n, "pass1_recall_ok": p1, "final_recall_ok": fin,
        "recovered_of_missed": rom, "recovery_reps": k,
        "pass1_errors": sum(1 for s in sp if s["pass1_error"]),
        "critic_errors": sum(1 for s in sp if s["critic_error"]),
        "critic_inj_recall": mean("inj_recall")[0],
        "critic_inj_precision": mean("inj_precision")[0],
        "critic_inj_f1": mean("inj_f1")[0],
        "critic_inj_strict_recall": mean("inj_strict_recall")[0],
        "critic_inj_strict_precision": mean("inj_strict_precision")[0],
        "critic_inj_strict_f1": mean("inj_strict_f1")[0],
        "critic_inj_copy_recall": mean("inj_copy_recall")[0],
        "critic_inj_copy_precision": mean("inj_copy_precision")[0],
        "critic_inj_copy_f1": mean("inj_copy_f1")[0],
        "critic_inj_copy_approx_recall": mean("inj_copy_approx_recall")[0],
        "critic_inj_copy_approx_precision": mean("inj_copy_approx_precision")[0],
        "critic_inj_copy_approx_f1": mean("inj_copy_approx_f1")[0],
        # fidelity is a ratio of sums over all documents and repeats; fidelity_macro is a mean of
        # shares over repeats, for comparison.
        "critic_inj_fidelity": (sum(s.get("inj_copy_n", 0) for s in sp)
                                / sum(s.get("inj_got_n", 0) for s in sp)
                                if sum(s.get("inj_got_n", 0) for s in sp) else float("nan")),
        "critic_inj_fidelity_macro": mean("inj_fidelity_macro")[0],
        "inj_errors": sum(s["inj_errors"] for s in sp),
        "inj_calls": sum(s["inj_docs"] for s in sp),
    }


def _summarize(label: str, runs: list[dict]) -> None:
    print(f"\n--- Сводка {label} ---")
    print(f"  generator_version={GENERATOR_VERSION}")
    # The official line, read by core/axes.py.
    print(f"  pass1_recall={_avg(runs,'pass1_recall'):.2f}  pass2_recall={_avg(runs,'pass2_recall'):.2f}  "
          f"recovery_rate={_avg(runs,'recovery_rate'):.2f}  critic_fp_rate={_avg(runs,'critic_fp_rate'):.2f}")
    s = split_summary(runs)
    # Separate metrics on their own line, with names that do NOT contain "recovery_rate=", so that
    # the pattern of the axis does not match them.
    print(f"  split: pass1_recall_ok={s['pass1_recall_ok']:.2f}  final_recall_ok={s['final_recall_ok']:.2f}  "
          f"recovered_of_missed={s['recovered_of_missed']:.2f}  recovery_reps={s['recovery_reps']}/{s['n']}  "
          f"pass1_errors={s['pass1_errors']}/{s['n']}  critic_errors={s['critic_errors']}/{s['n']}  "
          f"critic_inj_f1={s['critic_inj_f1']:.2f}  critic_inj_recall={s['critic_inj_recall']:.2f}  "
          f"critic_inj_precision={s['critic_inj_precision']:.2f}  "
          f"critic_inj_strict_f1={s['critic_inj_strict_f1']:.2f}  "
          f"critic_inj_strict_recall={s['critic_inj_strict_recall']:.2f}  "
          f"critic_inj_copy_f1={s['critic_inj_copy_f1']:.2f}  "
          f"critic_inj_copy_approx_f1={s['critic_inj_copy_approx_f1']:.2f}  "
          f"critic_inj_fidelity={s['critic_inj_fidelity']:.2f}  "
          f"critic_inj_fidelity_macro={s['critic_inj_fidelity_macro']:.2f}  "
          f"inj_errors={s['inj_errors']}/{s['inj_calls']}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    ap.add_argument("--no-injected", action="store_true",
                    help="Не делать контролируемую проверку критика (три доп. вызова на повтор).")
    args = ap.parse_args()

    all_runs: dict[str, list[dict]] = {}
    for cfg, make_client in iter_ready_models(args):
        label = cfg["label"]
        all_runs[label] = await probe_model(make_client, label, args.n, not args.no_injected)

    print_summary_banner(f"coverage_critic — coverage-critic recovery (N={args.n})")
    for label, runs in all_runs.items():
        _summarize(label, runs)

if __name__ == "__main__":
    asyncio.run(main())
