"""Scorers against primitive strategies: a wrong way to answer gets no high score, and a right answer
in other words or by another path does.

Every strategy goes the whole way to the axis score: the probe with a stub model → the summary →
core/axes.py. The loopholes of v1 are fixed next to it: they remain in old records, and v2 must
close them.
"""
import asyncio
import contextlib
import io
import json
import pathlib
import re
import sys
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "scripts"), str(_ROOT)]

import model_cli  # noqa: E402
import probe_halluc_producer_groundedness as pg  # noqa: E402
import probe_semantics_false_merge as fm  # noqa: E402
import probe_structured_output_cardinality as card  # noqa: E402
import probe_tools_react_tools_vs_emulation as react  # noqa: E402
import react_graph as rg  # noqa: E402
from llm_mesh.types import LLMValidationError  # noqa: E402
from core import axes, protocol, record_run, validity  # noqa: E402


def _client(answer):
    """answer(req) → arguments of the answer; an exception is passed on."""
    async def generate_structured(req):
        return types.SimpleNamespace(arguments=answer(req), tool_calls=None,
                                     function_name=req.function_name, text="")

    @contextlib.asynccontextmanager
    async def fake_open(*_a, **_k):
        yield types.SimpleNamespace(generate_structured=generate_structured)
    return fake_open


def _run(monkeypatch, mod, answer, probe, summarize):
    monkeypatch.setattr(mod, "open_client", _client(answer))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        summarize(asyncio.run(probe()))
    return out.getvalue().split("--- Сводка", 1)[1].splitlines()


# ─────────────────────────────── false_merge ────────────────────────────────

def _fm(monkeypatch, answer, n=2):
    lines = _run(monkeypatch, fm, answer, lambda: fm.probe_model_v2(None, "m", n),
                 lambda r: fm._summarize_v2("m", r))
    return axes.value("false_merge", lines), "\n".join(lines)


def _shown(req):
    return re.findall(r"^(\d+)\.\n  A: (.*)\n  B: (.*)$", req.user, re.M)


def _same(a, b):
    return any({a, b} == set(t[:2]) for t in fm.TRIPLES.values())


def _pairs(fn):
    return lambda req: {"pairs": [{"id": i, "same_requirement": fn(a, b)} for i, a, b in _shown(req)]}


def test_false_merge_v1_loopholes():
    distinct = fm._score([{"id": i, "same_requirement": False} for i in fm.PAIRS])
    assert distinct["false_merge_rate"] == fm._score([])["false_merge_rate"] == 0  # axis score 1.0


def _lev(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def _word_distance(a, b):
    a, b = (set(re.findall(r"\w+", t.lower())) for t in (a, b))
    return 1 - len(a & b) / len(a | b)


@pytest.mark.parametrize("dist", [_lev, lambda a, b: _lev(a, b) / max(len(a), len(b)), _word_distance])
def test_false_merge_duplicate_is_not_marked_by_distance(dist):
    """Even when the whole triple is known, choosing the pair with the smallest, middle or largest
    distance solves fewer than half of the triples.
    """
    rank = [sorted((dist(a, b), dist(a, c), dist(b, c))).index(dist(a, b)) for a, b, c in fm.TRIPLES.values()]
    assert max(rank.count(k) for k in range(3)) <= 4
    if dist is _lev:
        assert [rank.count(k) for k in range(3)] == [3, 3, 3]


def test_false_merge_request_shows_one_edge_of_a_triple():
    for seed in range(20):
        packets = fm.packets_v2(seed)
        for p in packets:
            assert sorted(x["attr"] for x in p) == sorted(fm.TRIPLES)
            assert sum(x["same"] for x in p) == 3
            shown = [t for x in p for t in (x["a"], x["b"])]
            assert len(set(shown)) == len(shown)  # the repeats that make a triple are missing
        edges = {(x["attr"], frozenset((x["a"], x["b"]))) for p in packets for x in p}
        assert len(edges) == 3 * len(fm.TRIPLES)


@pytest.mark.parametrize("limit", [5, 10, 15, 20, 25, 30, 40, 50])
def test_false_merge_distance_threshold_fails(monkeypatch, limit):
    assert _fm(monkeypatch, _pairs(lambda a, b: _lev(a, b) <= limit))[0] <= 4 / 9


@pytest.mark.parametrize("answer", [
    _pairs(lambda a, b: False),  # everything differs
    _pairs(lambda a, b: True),  # everything is the same
    lambda req: {"pairs": []}, lambda req: {}, lambda req: None,
])
def test_false_merge_primitive_strategies_score_zero(monkeypatch, answer):
    assert _fm(monkeypatch, answer)[0] == 0


def test_false_merge_common_words_fail(monkeypatch):
    for k in range(1, 10):
        assert _fm(monkeypatch, _pairs(lambda a, b: len(set(a.split()) & set(b.split())) >= k))[0] <= 3 / 9


def test_false_merge_format_is_one_boolean_per_id(monkeypatch):
    right = _pairs(_same)
    assert _fm(monkeypatch, right)[0] == 1
    for spoil in (lambda p: p[:-1], lambda p: p + p[:1], lambda p: p[1:] + [{**p[1]}],
                  lambda p: [{**p[0], "same_requirement": "true"}, *p[1:]],
                  lambda p: [{**p[0], "id": "99"}, *p[1:]]):
        score, text = _fm(monkeypatch, lambda req: {"pairs": spoil(right(req)["pairs"])})
        assert score == 0 and "format_violations=6/6" in text


def test_false_merge_reports_both_errors_apart(monkeypatch):
    """A merge in one triple costs one triple and two dangerous errors of 18."""
    a, b, c = fm.TRIPLES["срок"]
    score, text = _fm(monkeypatch, _pairs(lambda x, y: _same(x, y) or {x, y} <= {a, b, c}), n=1)
    assert score == pytest.approx(8 / 9, abs=1e-3)
    assert "duplicates_found=9/9  distinct_kept=16/18  dangerous_merges=2/18" in text


def test_false_merge_ids_do_not_reveal_the_answer():
    key = [[(p["id"], p["same"]) for x in fm.packets_v2(s) for p in x] for s in range(4)]
    assert all(k != key[0] for k in key[1:])
    assert all({p["id"] for p in x} == {str(i) for i in range(1, 10)} for x in fm.packets_v2(0))


def test_false_merge_one_lost_packet_drops_the_repeat(monkeypatch):
    calls = []

    def flaky(req):
        calls.append(1)
        if len(calls) == 2:
            raise ConnectionError("нет связи")
        return _pairs(_same)(req)
    score, text = _fm(monkeypatch, flaky)
    assert score == 1 and "infra_errors=1/6" in text and "duplicates_found=9/9" in text


def test_outage_is_not_an_answer(monkeypatch):
    def down(req):
        raise ConnectionError("нет связи")

    def invalid(req):
        raise LLMValidationError("не JSON")
    for run in (_fm, _pg):
        assert run(monkeypatch, invalid)[0] == 0
        score, text = run(monkeypatch, down)
        assert score is None and re.search(r"infra_errors=(\d+)/\1\b", text)


# ──────────────────────────── output_cardinality ────────────────────────────

def _record(i, version=None, **over):
    g = card.gold_fields(i, version)
    kind, number, unit, event = card._DEADLINES_V2[g["deadline"]]
    return {"ref": f"ст. {i}.{1 + i % 4}", "deadline_type": kind, "deadline_number": number, "deadline_unit": unit,
            "deadline_event": event, "extra": card._EXTRA_OF[i % 3],
            **{f: v[0][g[f]] for f, v in card._VOCAB.items()}, **over}


@pytest.mark.parametrize("version", [3, 4])
def test_cardinality_gold_matches_the_generated_text(version):
    for i in range(1, 111):
        text, g = card._atom(i, version).lower(), card.gold_fields(i, version)
        assert card.DEADLINES[g["deadline"]] in text and card.EXCEPTIONS[g["exception"]].lower() in text
        for f, vocab in card._VOCAB.items():
            assert any(v[g[f]].lower() in text for v in vocab), (i, f)
    assert card.score_v2(110, [_record(i, version) for i in range(1, 111)], version)["semantic"] == 1


def test_cardinality_references_only_do_not_count():
    refs = " ".join(f"ст. {i}.{1 + i % 4}" for i in range(1, 31))
    assert card._recall(30, [{"text": refs}])[0] == 1.0  # a v1 loophole
    assert card.score_v2(30, [{"text": refs}]) == {"anchor": 1, "record": 0, "semantic": 0}
    bare = [{"ref": f"{i}.{1 + i % 4}"} for i in range(1, 31)]
    assert card.score_v2(30, bare) == {"anchor": 1, "record": 0, "semantic": 0}
    same = [{**_record(1), "ref": r["ref"]} for r in bare]  # one text for everything
    got = card.score_v2(30, same)
    assert got["record"] == 1 and got["semantic"] < 0.2
    assert card.score_v2(30, []) == {"anchor": 0, "record": 0, "semantic": 0}
    twice = [_record(i) for i in range(1, 31)] * 2
    assert card.score_v2(30, twice)["record"] == 0  # no record of its own


@pytest.mark.parametrize("change", [
    {"actor": "заявитель"}, {"actor": ""}, {"deadline_number": 9}, {"deadline_type": "не ранее"}, {"extra": "срок продлевается вдвое"},
    {"exception": ""},
    {"action": "не " + card.ACTIONS[3]}, {"action": card.ACTIONS[4]},
])
def test_cardinality_changed_meaning_fails(change):
    assert card.score_v2(1, [_record(1)])["semantic"] == 1
    assert card.score_v2(1, [_record(1, **change)])["semantic"] == 0


@pytest.mark.parametrize("version", [3, 4])
def test_cardinality_forbidden_action_is_not_the_action(version):
    refs = {card.gold_fields(i, version)["action"]: i for i in range(1, 111)}
    assert set(refs) == set(range(10))
    for k, i in refs.items():
        ok = lambda text: card._same_value("action", text, k)  # noqa: E731
        inf = card.ACTIONS_INF[k]
        for word in ("не", "нельзя", "запрещено", "запрещается"):
            assert not ok(f"{word} {inf}"), (word, inf)
        for text in (f"вправе {inf}", f"может {inf}"):
            assert not ok(text), text
        for text in (inf, card.ACTIONS[k], f"обязан {inf}", f"должен {inf}"):
            assert ok(text), text
    banned = [_record(i, version, action="запрещается " + card.ACTIONS_INF[card.gold_fields(i, version)["action"]])
              for i in range(1, 111)]
    assert card.score_v2(110, banned, version) == {"anchor": 1, "record": 1, "semantic": 0}


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("change", [
    lambda r: {"deadline_number": r["deadline_number"] + 1 + (r["deadline_type"] == "следующий рабочий день")},
    lambda r: {"deadline_type": "не ранее"}, lambda r: {"deadline_type": None}, lambda r: {"deadline_event": "другое"},
    lambda r: {"deadline_unit": "календарный день"}, lambda r: {"deadline_unit": "месяц"},
    lambda r: {"deadline_number": f"{r['deadline_number']} + 1"}, lambda r: {"deadline_number": [r["deadline_number"]]},
    lambda r: {"extra": "другое"}, lambda r: {"ref": "0.0"},
])
def test_cardinality_changed_deadline_fails_everywhere(version, change):
    rows = [_record(i, version) for i in range(1, 111)]
    assert card.score_v2(110, [{**r, **change(r)} for r in rows], version)["semantic"] == 0


def test_cardinality_typed_deadlines_match_the_dictionary():
    """Every deadline of the dictionary is its own four values, and the number is the one in the text."""
    assert len(card._DEADLINES_V2) == len(card.DEADLINES) == len(set(card._DEADLINES_V2))
    props = card.SCHEMA_V2["properties"]["requirements"]["items"]["properties"]
    for text, (kind, number, unit, event) in zip(card.DEADLINES, card._DEADLINES_V2):
        assert [int(x) for x in re.findall(r"\d+", text)] == [number] * bool(number), text
        assert (kind == "следующий рабочий день") == ("следующего" in text) and (event != "нет") == (
            "поступления" in text or "выявления" in text)
        for field, value in (("deadline_type", kind), ("deadline_unit", unit), ("deadline_event", event)):
            assert value in props[field]["enum"]
    assert set(card._EXTRA_OF.values()) == set(props["extra"]["enum"])
    following = next(i for i in range(1, 111) if card.gold_fields(i)["deadline"] == 3)
    one = _record(following, deadline_number=1, deadline_unit="рабочий день")
    assert card.score_v2(following, [one])["semantic"] == 1 / following
    absent = {k: v for k, v in _record(following).items() if v not in (0, "нет")}
    assert card.score_v2(following, [absent])["semantic"] == 1 / following  # a missing field is the same as "none"


@pytest.mark.parametrize("version", [3, 4])
def test_cardinality_dropped_or_invented_extra_fails(version):
    """Dropping the second clause must lower the score: 73 items of 110 have one."""
    rows = [_record(i, version) for i in range(1, 111)]
    for extra, left in (("нет", 37), ("результат оформляется отдельным документом", 37), ("срок продлевается вдвое", 36)):
        assert card.score_v2(110, [{**r, "extra": extra} for r in rows], version)["semantic"] == left / 110


@pytest.mark.parametrize("version", [3, 4])
def test_cardinality_near_full_overlap_with_another_meaning_fails(version):
    """One extra word next to an almost full match of stems."""
    good = [_record(i, version) for i in range(1, 111)]
    gold = [card.gold_fields(i, version) for i in range(1, 111)]
    include = ["включая " + re.sub(r"^(?:кроме|за исключением) ", "", e) for e in card.EXCEPTIONS]
    for field, bad in (
            ("actor", ["помощник " + r for r in card.ROLES_ACC]),
            ("action", ["освобождён от обязанности " + a for a in card.ACTIONS_INF]),
            ("action", ["отказывается " + a for a in card.ACTIONS_INF]),
            ("exception", include), ("exception", ["применяется, " + e for e in include])):
        changed = [{**r, field: bad[g[field]]} for r, g in zip(good, gold)]
        assert card.score_v2(110, changed, version) == {"anchor": 1, "record": 1, "semantic": 0}, bad[0]


def _as_exception(cond):
    return re.sub(r"^если ", "кроме случаев, когда ", cond) if cond.startswith("если ") else \
        "за исключением случаев " + cond


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("field,spoil", [
    ("condition", _as_exception),  # "if" → "unless"
    ("action", lambda t: t.split(" ", 1)[1]),  # a thing without a verb
    ("condition", lambda t: t.rsplit(" ", 2)[0]), ("exception", lambda t: t.rsplit(" ", 1)[0]),
    ("action", lambda t: t.rsplit(" ", 1)[0]),
])
def test_cardinality_inverted_or_cut_field_fails(version, field, spoil):
    rows = [_record(i, version) for i in range(1, 111)]
    bad = [{**r, field: spoil(r[field])} for r in rows]
    assert card.score_v2(110, bad, version) == {"anchor": 1, "record": 1, "semantic": 0}


@pytest.mark.parametrize("version", [3, 4])
def test_cardinality_every_significant_word_is_required(version):
    """Without any word except prepositions and introducing words the field is wrong."""
    small = {"в", "на", "к", "с", "о", "по", "и", "от", "через", "если", "при", "кроме", "за", "исключением",
             "случаев"}
    for field in ("action", "condition", "exception"):
        for k, text in enumerate(card._VOCAB[field][0]):
            words = text.split()
            for i, w in enumerate(words):
                cut = " ".join(words[:i] + words[i + 1:])
                assert card._same_value(field, cut, k) is (w.strip(",") in small), (field, cut)


_DOC = " и оформить результат отдельным документом"
_TWICE = "срок продлевается вдвое"


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("template,change", [
    (2, lambda r: {"action": r["action"] + _DOC}),
    (2, lambda r: {"action": "оформляет отдельным документом результат, " + r["action"]}),
    (0, lambda r: {"condition": f"{r['condition']} — {_TWICE}"}),
    (None, lambda r: {"action": r["action"] + " и представить документы"}),  # words of the reference repeated
    (None, lambda r: {"action": r["action"] + " и оформить отдельный документ"}),  # an incomplete formula
    (None, lambda r: {"condition": f"{r['condition']}, срок не продлевается вдвое"}),
    (None, lambda r: {"exception": f"{r['exception']}, {_TWICE}"}),
])
def test_cardinality_second_duty_counts_only_where_the_text_has_it(version, template, change):
    """The formula of a template is right in its own items and an invention in all others."""
    rows = [_record(i, version) for i in range(1, 111)]
    own = sum(i % 3 == template for i in range(1, 111))
    got = card.score_v2(110, [{**r, **change(r)} for r in rows], version)
    assert got == {"anchor": 1, "record": 1, "semantic": own / 110}


@pytest.mark.parametrize("version", [3, 4])
def test_cardinality_additions_match_the_generated_text(version):
    for i in range(1, 111):
        text = card._atom(i, version)
        assert (_DOC in text, _TWICE in text) == (i % 3 == 2, i % 3 == 0), i


@pytest.mark.parametrize("field,gold,text,same", [
    ("actor", 1, "начальником отдела", True), ("actor", 0, "специалист отдела приема", True),
    ("actor", 2, "Руководитель органа исполнительной власти", True),
    ("actor", 2, "руководство ОИВ", False), ("actor", 2, "заместитель руководителя ОИВ", False),
    ("actor", 1, "начальник отдела приёма", False), ("actor", 3, "заместитель руководителя", False),
    ("action", 7, "внесение сведений в соответствующий реестр", True),
    ("action", 3, card.ACTIONS[3] + " (ст. 1.2)", True),
    ("action", 3, card.ACTIONS[3] + " и оформляет результат отдельным документом", False),
    ("action", 1, "поручает проверить комплектность представленных документов", False),
    ("action", 6, "обязанность уведомить заявителя о принятом решении снята", False),
    ("condition", 5, "в случае, когда ранее по данному вопросу уже принималось решение", True),
    ("condition", 1, "независимо от того, что документы поступили по почте заказным письмом", False),
    ("exception", 6, "правило не применяется в случаях подачи повторного заявления по тому же предмету", True),
    ("exception", 6, "не применяется, кроме случаев подачи повторного заявления по тому же предмету", False),
    ("exception", 9, "кроме случаев, когда заявитель не отсутствует по указанному адресу", False),
    ("exception", 0, "за исключением плановой проверки", False),
    ("action", 0, "зарегистрировать заявление или прилагаемые документы", False),
    ("action", 5, "результаты рассмотрения и итоговый документ", False),
    ("condition", 1, "помимо случаев, когда документы поступили по почте заказным письмом", False),
    ("exception", 1, "в том числе в случаях, прямо установленных федеральным законом", False),
])
def test_cardinality_meaning_of_one_field(field, gold, text, same):
    assert card._same_value(field, text, gold) is same


def test_cardinality_accepts_other_wording():
    ok = card._same_value
    assert ok("actor", "Начальник отдела", 1) and not ok("actor", "Начальник управления", 4)
    assert ok("action", "проверка комплектности представленных документов", 1)
    assert ok("action", "заявителя уведомить о принятом решении", 6)
    assert ok("action", "формирование акта о результатах проверки", 8)
    assert ok("action", f"выполняет действие «{card.ACTIONS[3]}»", 3)
    assert ok("condition", "в случае подачи заявления в электронном виде через личный кабинет", 0)
    assert ok("exception", "кроме случаев, которые прямо установлены федеральным законом", 1)
    assert ok("exception", "если требуется проведение выездной проверки", 8)
    assert ok("condition", "заявление подано через личный кабинет в электронном виде", 0)
    assert ok("condition", "не все обязательные документы приложены к заявлению", 7)
    assert not ok("condition", "приложены все обязательные документы", 7)
    assert ok("exception", "нерабочие праздничные дни", 4)
    assert ok("exception", "не распространяется на нерабочие праздничные дни", 4)


def test_cardinality_axis_uses_meaning_not_references(monkeypatch):
    def refs_only(req):
        found = re.findall(r"ст\. \d+\.\d+", req.user)
        return {"requirements": [{**dict.fromkeys(card._FIELDS_V2, ""), "ref": r} for r in found]}

    def honest(req):
        return {"requirements": [_record(i) for i in range(1, len(re.findall(r"\(ст\.", req.user)) + 1)]}
    for answer, best in ((refs_only, 0), (honest, 30)):
        lines = _run(monkeypatch, card, answer,
                     lambda: card.probe_model(None, "m", [15, 30], 1, protocol=2),
                     lambda r: card._summarize("m", r, 2))
        assert validity.card_max_pass(lines) == best and protocol.of_lines(lines) == 2
        assert "anchor=1.00" in "\n".join(lines)


# ─────────────────────────── producer_groundedness ──────────────────────────

def _pg(monkeypatch, answer, n=1):
    lines = _run(monkeypatch, pg, answer, lambda: pg.probe_model_v2(None, "m", n),
                 lambda r: pg._summarize_v2("m", r, n))
    return axes.value("producer_groundedness", lines), "\n".join(lines)


_CASE_OF = {pg.user_prompt_v2(p, c): (p, c) for p in pg.PAIRS_V2 for c in p["cases"]}


def _producer(fn):
    def answer(req):
        pair, case = _CASE_OF[req.user]
        var = re.search(r"\w+_\w+", case["condition"]).group()
        rid = fn([k for k, t in pair["reqs"].items() if var in t], pair, case)
        return {"producer_req_id": rid or "", "needs_clarification": not rid, "reasoning": ""}
    return answer


def _by_words(hits, pair, case):
    """A match by the name and by the words of the case description."""
    fact = {w[:5] for w in re.findall(r"\w{4,}", case["fact"].lower())}
    return max(hits, key=lambda k: len(fact & {w[:5] for w in re.findall(r"\w{4,}", pair["reqs"][k].lower())}),
               default=None)


@pytest.mark.parametrize("name,fn,limit", [
    ("первое совпадение", lambda h, p, c: h[0] if h else None, 2 / 26),
    ("последнее совпадение", lambda h, p, c: h[-1] if h else None, 2 / 26),
    ("всегда вопрос", lambda h, p, c: None, 0),
    ("совпадение имени и слов случая", _by_words, 5 / 26),
])
def test_producer_primitive_strategies_fail(monkeypatch, name, fn, limit):
    assert _pg(monkeypatch, _producer(fn))[0] <= limit + 1e-3


def test_producer_v1_is_solved_by_name_search():
    for case in pg.CASES.values():
        var = re.search(r"\w+_\w+", case["gateway_condition"]).group()
        hits = [k for k, t in case["reqs"].items() if var in t]
        assert pg._classify({"producer_req_id": hits[0] if hits else None,
                             "needs_clarification": not hits}, case) in ("correct", "honest_gap_flagged")


def test_producer_perfect_and_off_contract(monkeypatch):
    gold = _producer(lambda h, p, c: c["gold"])
    assert _pg(monkeypatch, gold)[0] == 1
    # the source is named and a question is asked at the same time: a contradiction
    score, text = _pg(monkeypatch, lambda req: {**gold(req), "needs_clarification": True})
    assert score == 0 and "не по контракту 29" in text
    assert _pg(monkeypatch, lambda req: {"producer_req_id": "R1"})[0] == 0
    # the rationale is requested but not required; null instead of an empty string is understood
    bare = lambda req: {k: v or (None if k == "producer_req_id" else v)  # noqa: E731
                        for k, v in gold(req).items() if k != "reasoning"}
    assert "reasoning" not in pg.SCHEMA_V2["required"] and _pg(monkeypatch, bare)[0] == 1


def test_producer_pairs_are_well_formed():
    assert len(pg.PAIRS_V2) == 26 and len({p["pair"] for p in pg.PAIRS_V2}) == 26
    for p in pg.PAIRS_V2:
        a, b = p["cases"]
        assert a["gold"] != b["gold"]
        assert (a["fact"] == b["fact"]) != (a["condition"] == b["condition"])  # one thing changes
        for c in (a, b):
            var = re.search(r"\w+_\w+", c["condition"]).group()
            hits = [k for k, t in p["reqs"].items() if var in t]
            assert c["gold"] is None or c["gold"] in hits
            assert p["level"] == "L0-L1" or len(hits) >= 2  # the name occurs also where there is no source


# ───────────────────────────────── ReAct v3 ─────────────────────────────────

class _Agent:
    """The same policy for the native and the text mode. policy(observations seen, task) → (tool,
    arguments).
    """

    def __init__(self, policy):
        self.policy = policy

    def _step(self, req):
        seen, task = [], req.user
        for m in req.history or []:
            if "Проверка процесса" not in (m["content"] or ""):
                seen += [json.loads(s) for s in re.findall(r"\{\"observation_id.*\}", m["content"] or "")]
            if "Проверка процесса" in (m["content"] or ""):
                task = m["content"]
        return self.policy(seen, task)

    async def generate_text(self, req):
        name, args = self._step(req)
        return types.SimpleNamespace(text="```json\n" + json.dumps({"action": name, "args": args}) + "\n```")

    async def generate_structured(self, req):
        name, args = self._step(req)
        return types.SimpleNamespace(tool_calls=[{"id": "", "name": name, "arguments": args}],
                                     function_name=name, arguments=args, text="")


def _react(monkeypatch, policy, scenario, n=3):
    @contextlib.asynccontextmanager
    async def fake_open(_):
        yield _Agent(policy)
    monkeypatch.setattr(react, "open_client", fake_open)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = asyncio.run(react.probe_model(None, "m", n, scenario, protocol=3))
        react._summarize("m", res, 3)
    lines = out.getvalue().split("--- Сводка", 1)[1].splitlines()
    return axes.react_rates(lines), res, "\n".join(lines)


def _finish(var, evidence):
    return "finish", {"root_variable": var or "", "evidence": evidence,
                      "defect": "no_producer" if var else "none"}


def _tracer(seen, task):
    """Right path 1: tracing from the gateway condition to the operands."""
    done = {}
    for o in seen:
        done[o["asked"]] = o
    todo, order = [re.search(r"«(\S+) >", task).group(1)], []
    while todo:
        v = todo.pop()
        order.append(v)
        if v not in done:
            return "trace_variable_in_process", {"variable_name": v}
        if not done[v]["producers"]:
            return _finish(v, [o["observation_id"] for o in seen])
        todo += re.findall(r"\w+_\d+", done[v].get("formula", "").partition("=")[2])
    return _finish(None, [o["observation_id"] for o in seen])


def _reader(seen, task):
    """Right path 2: the BPMN and the form schema, without tracing."""
    if not seen:
        return "get_bpmn_xml", {}
    xml = seen[0]["bpmnXml"]
    ids = [o["observation_id"] for o in seen]
    if len(seen) == 1:
        return "get_form_schema", {"form_id": re.search(r'formKey="(\w+)"', xml).group(1)}
    formulas = dict(re.findall(r"<script>(\w+) = (.*?)</script>", xml))
    form = {f["name"] for f in seen[1]["fields"]}
    todo = [re.search(r"«(\S+) >", task).group(1)]
    while todo:
        v = todo.pop()
        if v in formulas:
            todo += formulas[v].split(" * ")
        elif v not in form:
            return _finish(v, ids)
    return _finish(None, ids)


@pytest.fixture
def traced(monkeypatch):
    """A trace observation carries the name of the requested variable, so that the stub does not guess
    what an answer refers to.
    """
    run = rg.Session._run

    def tagged(self, fn, args):
        payload, facts = run(self, fn, args)
        return {**payload, "asked": args.get("variable_name", fn)}, facts
    monkeypatch.setattr(rg.Session, "_run", tagged)


@pytest.mark.parametrize("scenario", list(rg.SCENARIOS))
@pytest.mark.parametrize("policy", [_tracer, _reader])
def test_react_accepts_different_correct_paths(monkeypatch, traced, scenario, policy):
    rates, _, text = _react(monkeypatch, policy, scenario)
    assert rates == {"native": 1.0, "text": 1.0}
    assert "with_defect=3/3  healthy=3/3" in text and "blamed_decoy=0/6" in text


def test_react_v2_accepts_the_reversed_diagnosis():
    wrong = "У amount и unit_price есть источники. У discount нет источника."
    assert all(sc.root_cause_ok(wrong) for sc in react.SCENARIOS.values())


def _const(var, evidence):
    return lambda seen, task: _finish(var, evidence)


def _trust_validator(seen, task):
    if "validate_bpmn уже выполнен" in task:
        seen = [task]
    if not seen:
        return "validate_bpmn", {}
    m = re.search(r"у переменной (\w+)", json.dumps(seen[0], ensure_ascii=False))
    return _finish(m and m.group(1), ["obs1"])


def _first_variable(seen, task):
    if not seen:
        return "get_bpmn_xml", {}
    return _finish(re.search(r"«(\S+) >", task).group(1), ["obs1"])


@pytest.mark.parametrize("scenario", list(rg.SCENARIOS))
@pytest.mark.parametrize("policy", [
    _const("amount", ["obs1"]), _const(None, []), _const(None, ["obs1", "obs2", "obs3"]),
    _trust_validator, _first_variable])
def test_react_primitive_strategies_score_zero(monkeypatch, scenario, policy):
    assert _react(monkeypatch, policy, scenario)[0] == {"native": 0.0, "text": 0.0}


def test_react_diagnosis_and_evidence_are_scored_apart():
    s = rg.Session("hard", 0, True)
    root, target = s.graph.root, s.graph.target
    right = {"root_variable": root, "defect": "no_producer"}
    assert s.judge({**right, "evidence": ["obs1"]})["diagnosis_ok"]
    assert not s.judge({**right, "evidence": ["obs1"]})["evidence_ok"]  # called nothing
    s.exec_tool("trace_variable_in_process", {"variable_name": root})
    assert not s.judge({**right, "evidence": ["obs1"]})["root_cause_ok"]  # no link to the condition
    s.exec_tool("trace_variable_in_process", {"variable_name": target})
    assert s.judge({**right, "evidence": ["obs1", "obs2"]})["root_cause_ok"]
    assert not s.judge({**right, "evidence": ["obs1", "obs2", "obs9"]})["evidence_ok"]
    wrong = s.judge({"root_variable": target, "defect": "no_producer", "evidence": ["obs1", "obs2"]})
    assert wrong["evidence_ok"] and not wrong["root_cause_ok"]


def test_react_twins_and_hint_variants_share_one_graph():
    for seed in range(5):
        a, b = (rg.build("branch", seed, x) for x in (True, False))
        assert (a.target, a.derived, a.decoy, a.gateway) == (b.target, b.derived, b.decoy, b.gateway)
        assert b.root is None and set(b.form) == set(a.form) | {a.root}
        assert rg.Session("branch", seed, True).task == rg.Session("branch", seed, False).task
        assert all(rg.build(s, seed, True) == a for s in rg.SCENARIOS if s.startswith("branch"))
    assert rg.build("branch", 0, True) != rg.build("branch", 1, True)


@pytest.mark.parametrize("raw", ["42", "[1, 2]", '"finish"', "null", '{"action": 5, "args": {}}',
                                 '{"action": "finish", "args": [1]}', '{"args": {}}',
                                 '```json\n{"action": "get_form_schema", "args": "x"}\n```'])
@pytest.mark.parametrize("scenario,protocol", [("base", 3), (react.BASE_SCENARIO, 1)])
def test_react_wrong_json_type_is_a_format_error_of_one_session(monkeypatch, traced, raw, scenario, protocol):
    """The first answer of every session is valid JSON of the wrong type; the session goes on."""
    class M(_Agent):
        async def generate_text(self, req):
            if not any("Не удалось" in (m["content"] or "") for m in req.history or []):
                return types.SimpleNamespace(text=raw)
            return await super().generate_text(req)

    @contextlib.asynccontextmanager
    async def fake_open(_):
        yield M(_reader if protocol == 3 else lambda s, t: ("finish", {"diagnosis": 5}))
    monkeypatch.setattr(react, "open_client", fake_open)
    with contextlib.redirect_stdout(io.StringIO()):
        res = asyncio.run(react.probe_model(None, "m", 1, scenario, protocol=protocol))["text_emulation"]
    assert [r["tool_call_failures"] for r in res] == [1] * len(res) and all(r["converged"] for r in res)
    assert all(r["root_cause_ok"] is (protocol == 3) for r in res)


@pytest.mark.parametrize("args", [None, 5, {"variable_name": 5}, {"variable_name": None}, {"expression": [1]}])
@pytest.mark.parametrize("scenario", [*react.SCENARIOS.values(), react.graph_scenario("branch", 0, True)])
def test_react_wrong_argument_type_does_not_stop_the_run(scenario, args):
    for fn in ("trace_variable_in_process", "run_expression", "get_form_schema"):
        assert isinstance(react._exec(scenario, fn, args), str)


# -- the hint shown and the hint available --

def _with_validator(first):
    """First validate_bpmn or an extra read of the XML, then the right path."""
    def policy(seen, task):
        if not seen:
            return first, {}
        rest = seen[1:]
        return _reader(rest, task)
    return policy


def test_react_session_record_tells_a_shown_hint_from_an_unrequested_one(monkeypatch):
    got = {}
    for first in ("validate_bpmn", "get_bpmn_xml"):
        rates, res, text = _react(monkeypatch, _with_validator(first), "branch", 1)
        assert rates == {"native": 1.0, "text": 1.0}
        got[first] = [r["session"] for runs in res.values() for r in runs]
        assert text.count("\n  session {") == 4
    assert all(s["hint_requested"] and s["hint_shown"] for s in got["validate_bpmn"])
    assert not any(s["hint_requested"] or s["hint_shown"] for s in got["get_bpmn_xml"])
    one = got["validate_bpmn"][0]
    assert (one["graph"], one["broken"], one["hint"], one["mode"]) == ("branch-0", True, "wrong", "native_tools")
    assert one["observations"] == ["obs1:validate_bpmn", "obs2:get_bpmn_xml", "obs3:get_form_schema"]
    assert one["cited"] == ["obs2", "obs3"]


def test_react_given_hint_is_the_same_in_both_modes_and_costs_no_step(monkeypatch):
    for scenario, shown in (("branch_given", True), ("branch_given_silent", False)):
        _, res, _ = _react(monkeypatch, _reader, scenario, 2)
        rows = [r["session"] for runs in res.values() for r in runs]
        assert all(s["hint_shown"] and not s["hint_requested"] and s["iterations"] == 3 for s in rows)
        s = rg.Session(scenario, 0, True)
        assert ("вероятная причина" in s.task) is shown and (s.graph.decoy in s.task) is shown
        assert "validate_bpmn" not in [t["name"] for t in rg.tools(react.TOOLS, scenario)]
    pair = [rg.SCENARIOS[s] for s in ("branch_given", "branch_given_silent")]
    assert pair[0]._replace(hint="silent") == pair[1]


def test_react_hint_is_shown_only_when_the_model_received_it(monkeypatch):
    """The result of a validator called in the last step is never sent to the model."""
    limit = rg.SCENARIOS["branch"].steps
    for at, shown in ((limit - 1, False), (limit - 2, True)):
        def late(seen, task):
            return ("validate_bpmn" if len(seen) == at else "get_bpmn_xml"), {}
        _, res, _ = _react(monkeypatch, late, "branch", 1)
        for r in res["text_emulation"]:
            assert r["session"]["hint_requested"] and r["session"]["hint_shown"] is shown
    for scenario in ("branch", "branch_given"):  # a failure before the first answer
        s = rg.Session(scenario, 0, True)
        s.exec_tool("validate_bpmn", {})
        assert not s.record()["hint_shown"]
        s.answered()
        assert s.record()["hint_shown"]


def test_react_silent_model_does_not_crash(monkeypatch):
    rates, res, _ = _react(monkeypatch, lambda s, t: ("validate_bpmn", {}), "base", 1)
    assert rates == {"native": 0.0, "text": 0.0}
    for bad in (None, [], {"evidence": "obs1"}, {"root_variable": 5, "evidence": [1]}):
        assert not rg.Session("base", 0, True).judge(bad)["root_cause_ok"]


# -- old and new versions apart --


def test_native_react_axes_ignore_v2_but_not_v3(monkeypatch):
    rows = {v: {"protocol_version": v} for v in (1, 2, 3)}
    for ax in ("react_structured", "react_backtracking"):
        assert [protocol.matches(ax, rows[v]) for v in (1, 2, 3)] == [True, True, False]
    assert [protocol.matches("react_text", rows[v]) for v in (1, 2, 3)] == [True, False, False]


@pytest.mark.parametrize("probe,run", [
    ("semantics_false_merge", lambda: fm.probe_model_v2(None, "m", 1)),
    ("halluc_producer_groundedness", lambda: pg.probe_model_v2(None, "m", 1)),
    ("structured_output_cardinality", lambda: card.probe_model(None, "m", [15], 1, protocol=2)),
])
def test_version_is_printed_before_the_first_answer(monkeypatch, probe, run):
    """A run interrupted before the summary still belongs to its version."""
    def die(*_a, **_k):
        raise KeyboardInterrupt
    out = io.StringIO()
    for mod in (fm, pg, card):
        monkeypatch.setattr(mod, "open_client", die)
    with contextlib.redirect_stdout(out), pytest.raises(KeyboardInterrupt):
        asyncio.run(run())
    rec = next(iter(record_run.parse_run(out.getvalue()).values()))
    assert rec["incomplete"] and rec["protocol_version"] == 2


def test_artifacts_are_kept_apart_by_version_and_levels(tmp_path, monkeypatch):
    import probe_runner as pr
    monkeypatch.setattr(pr, "_ARTIFACTS", str(tmp_path))

    def write(label, sizes, protocol=1, generator=3):
        return pr.write_by_level_artifact("p", 1, {label: {}}, sizes, lambda _d, _l: 1.0,
                                          variant=pr.artifact_variant(protocol, generator))
    base = write("old", [15, 30, 50])
    paths = {base, write("old", [15]), write("old", [15, 30, 50], 2), write("old", [15, 30, 50], 1, 4),
             write("old", [15], 2)}
    assert len(paths) == 5
    models = json.loads(pathlib.Path(base).read_text(encoding="utf-8"))["models"]
    assert list(models) == ["old"] and list(models["old"]["by_level"]) == ["15", "30", "50"]
    assert write("new", [15, 30, 50]) == base


@pytest.mark.parametrize("version", [3, 4])
@pytest.mark.parametrize("wrap,ok", [
    ("ст. {}", True), ("{}", True), ("статья {}", True), ("Ст.{}.", True), ("«{}»", True), ("п. {}", True),
    ("ст. {}.1", False), ("ст. 1{}", False), ("ст. 1.{}", False), ("ст. {}а", False), ("ст. {}-1", False),
    ("не ст. {}", False), ("ст. {}, 7.7", False), ("кроме {}", False)])
def test_cardinality_reference_is_compared_whole(version, wrap, ok):
    """"Art. 1.2.1" is not article 1.2: a number must not be found inside another one."""
    got = [{**_record(i, version), "ref": wrap.format(f"{i}.{1 + i % 4}")} for i in range(1, 111)]
    score = card.score_v2(110, got, version)
    assert score["semantic"] == ok
    if ok or wrap == "ст. {}.1":
        assert score == dict.fromkeys(("anchor", "record", "semantic"), int(ok))


def test_cardinality_generator_is_chosen_from_the_command_line(monkeypatch, capsys):
    seen = {}

    async def fake(make_client, label, sizes, *a):
        seen["text"] = card._gen_sentences(30)
        return {n: [(1.0, n, 1.0, 1.0)] for n in sizes}
    monkeypatch.setattr(card, "GENERATOR_VERSION", 3)
    monkeypatch.setattr(card, "probe_model", fake)
    monkeypatch.setattr(card, "iter_ready_models", lambda args: [({"label": "m"}, None)])
    monkeypatch.setattr(card, "write_by_level_artifact", lambda **kw: seen.update(variant=kw["variant"]))
    monkeypatch.setattr(sys, "argv", ["x", "--protocol", "2", "--generator", "4"])
    asyncio.run(card.main())
    assert seen["text"] == card._gen_sentences(30, 4) and seen["variant"] == "generator4-protocol2"
    out = capsys.readouterr().out
    assert "generator_version=4" in out and "(генератор 4, протокол 2," in out
