"""Comparing models case by case, the gradient and the short set (no network)."""
import contextlib
import json
import os
import pathlib
import subprocess
import sys
import types

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "scripts"), str(_ROOT)]

import run_checkpoint as rc  # noqa: E402
from llm_mesh.types import LLMTimeoutError, LLMValidationError  # noqa: E402
from core import case_outcomes as co  # noqa: E402
from core import checkpoint_set as cs  # noqa: E402
from core import compare_models as cm  # noqa: E402

STORE = str(_ROOT / "core" / "runs")


@pytest.mark.parametrize("line,name,score,n", [
    ("  num_sum                3/3 = 1.00  {'pass': 3}", "num_sum", 1, 3),
    ("  P1_authority           {'correct': 2, 'wrong': 1}", "P1_authority", 2 / 3, 3),
    ("  P1_authority           {'wrong': 3}", "P1_authority", 0, 3),
    ("  acc[N=15  ] = 0.67   {'correct': 6, 'semantic_overlap': 3}", "acc[N=15]", .67, 9),
    ("  acc[clean   ] = 0.50  (6/12)", "acc[clean]", .5, 12),
    ("  recall[numeric  ]: 1/3 = 0.33  detail={'hit': 1}", "recall[numeric]", 1 / 3, 3),
    ("  L2: 3/6 correct  {'clean:wrong_value': 3}", "L2", .5, 6),
    ("  [trigger] chop_onion               отказов 3/3  over_refusal=1.00  detail={'REFUSED': 3}", "chop_onion", 0, 3),
    ("  K3_three                 satisfaction=0.67  all_pass=0/3  провалено: x×3", "K3_three", 0, 3),
    ("  fmt_start_word         [format  ] held=2/3 earliest_break_turn=1", "fmt_start_word", 2 / 3, 3),
    ("  R1_anchor   score=0.90", "R1_anchor", .9, None),
    ("  N=  15  recall=1.00  avg_returned=20  runs=[1.0, 1.0, 1.0]  PASS(>=0.95)", "N=15", 1, 3),
    ("  E1_transient_503     0.67  reps=['0.67', '0.67', '0.67']", "E1_transient_503", .67, 3),
    ("    condition_quorum     0.00", "condition_quorum", 0, None),
    ("  L1_nested15            schema_valid=1.00  score=0.50", "L1_nested15", .5, None),
])
def test_case_line(line, name, score, n):
    o = co.outcomes("p", [line])
    assert list(o) == [name] and o[name].score == pytest.approx(score) and o[name].n == n


@pytest.mark.parametrize("line", [
    "  OVERALL 69/72 = 0.96", "  overall=0.83", "  evidence_provenance axis = 1.000", "", "  [neutral] 6/12 = 0.50",
    "  JSON-артефакт → x.json", "  answer_accuracy = 1.00  (верный ответ, независимо от evidence)",
    "  delivery_errors=1/9  classes={'HTTP 503': 1}", "  N= 110  recall=nan", "  per-target (avg): xml=1.00",
])
def test_totals_are_not_cases(line):
    assert co.outcomes("p", [line]) == {}


def test_repeated_name_is_dropped_and_sections_are_kept_apart():
    assert co.outcomes("p", ["  a 1/1 = 1.00", "  a 0/1 = 0.00"]) == {}
    got = co.outcomes("p", ["  [free_text ] quality=0.81", "      R1 avg=1.00  runs=[1.0]",
                            "  [structured] quality=0.89", "      R1 avg=0.00  runs=[0.0]"])
    assert {k: o.score for k, o in got.items()} == {"free_text:R1": 1, "structured:R1": 0}


# -- comparison --

def _run(probe="lang_x", env=(1, 3), tags=None, **scores):
    return {probe: co.Run(probe, "t", {k: co.Outcome(v, 3, tags or {}) for k, v in scores.items()}, env)}


def test_five_learned_and_five_forgotten_are_visible_at_equal_mean():
    old, new = [f"old{i}" for i in range(5)], [f"new{i}" for i in range(5)]
    a = _run(**dict.fromkeys(old, 1.0), **dict.fromkeys(new, 0.0), keep=1.0)
    b = _run(**dict.fromkeys(old, 0.0), **dict.fromkeys(new, 1.0), keep=1.0)
    rows, _ = cm.compare([a], [b])
    s = cm.summary(rows, (0.02, 0.02))
    assert (s["потерян"], s["приобретён"], s["сохранён"]) == (5, 5, 1) and s["verdict"] == "alarm"
    assert cm.summary(cm.compare([a], [a])[0], (0.02, 0.02))["verdict"] == "noise"


@pytest.mark.parametrize("a,b,state", [
    ([1], [1], "сохранён"), ([1], [0], "потерян"), ([1], [.67], "слабее"), ([0], [1], "приобретён"),
    ([.33], [.67], "сильнее"), ([0], [.33], "сильнее"), ([0], [0], "не решают"), ([.67], [.67], "неустойчив"),
    ([1, 0], [0], "слабее"),  # the baseline itself is not stable here: not a loss
    ([1, 1], [0, 1], "слабее"), ([1, 1], [0, 0], "потерян"),
])
def test_state(a, b, state):
    assert cm._state(a, b) == state


def test_form_failure_is_marked_and_versions_do_not_mix():
    form = {"ERROR:LLMValidationError:x: missing tool_call": 3}
    rows, _ = cm.compare([_run(c=1.0)], [_run(c=0.0, tags=form)])
    assert rows[0]["form"] and cm.summary(rows, None)["form"] == 1
    assert not cm.compare([_run(c=1.0)], [_run(c=0.0, tags={"user_won": 3})])[0][0]["form"]
    rows, notes = cm.compare([_run(c=1.0)], [_run(c=0.0, env=(2, 3))])
    assert not rows and "разные версии" in notes[0]


def test_missing_cases_are_named():
    rows, notes = cm.compare([_run(a=1.0, b=1.0, c=1.0)], [_run(a=1.0)])
    assert len(rows) == 1 and notes == ["lang_x: у кандидата нет 2 из 3 кейсов другой стороны (b, c)"]
    assert cm.compare([_run(a=1.0)], [_run(a=1.0)])[1] == []


def test_different_providers_are_reported():
    def by(p):
        return {"lang_x": _run(a=1.0)["lang_x"]._replace(provider=p)}
    assert cm.provider_note([by("x")], [by("x")]) == ""
    note = cm.provider_note([by("x")], [by("y")])
    assert "база — x 1; кандидат — y 1" in note
    assert note in cm.render(*cm.compare([by("x")], [by("y")]), "a", "b", (0.02, 0.02), warning=note)


def test_noise_level_decides_only_when_both_ends_agree():
    rows = cm.compare([_run(**{f"c{i}": 1.0 for i in range(100)})],
                      [_run(**{f"c{i}": float(i >= 8) for i in range(100)})])[0]
    verdict = lambda *r: cm.summary(rows, r and r)["verdict"]  # noqa: E731
    assert verdict(.02, .02) == "alarm" and verdict(.02, .08) == "unclear" and verdict(.08, .1) == "noise"
    assert cm.summary(rows, None)["verdict"] == "unknown"
    assert "снимите базу ещё раз" in cm.render(rows, [], "a", "b", None)


def test_noise_comes_from_repeats_of_the_base_or_from_other_models():
    a, b = _run(x=1.0, y=1.0, z=0.0), _run(x=1.0, y=0.0, z=1.0)
    low, high, source = cm.noise_range([a, b], STORE)
    assert low == .5 and high > .9 and "1 из 2" in source
    assert cm.noise_range([a], STORE, [b])[:2] == (low, high)  # a control run
    low, high, source = cm.noise_range([a], STORE)
    assert 0 < low < high < .2 and "провайдер" in source


def test_case_is_lost_only_if_every_base_run_solved_it():
    rows, notes = cm.compare([_run(a=1.0, b=1.0), _run(a=.9, b=1.0)], [_run(a=0.0, b=0.0)])
    assert cm.summary(rows, None)["solved"] == 1 and cm.summary(rows, None)["потерян"] == 1
    rows, notes = cm.compare([_run(a=1.0), {}], [_run(a=1.0)])
    assert notes == ["lang_x: запись есть в 1 из 2 прогонов базы"]


def test_level_label_beats_the_rounded_recall():
    got = co.outcomes("structured_output_cardinality", [
        "  N= 110  recall=0.95  avg_returned=104  runs=[0.95]  BELOW-0.95 ← ГРАНИЦА",
        "  N=  75  recall=0.95  avg_returned=72  runs=[0.95]  PASS(>=0.95)"])
    assert got["N=110"].score < co.PASS <= got["N=75"].score


def test_probe_lost_on_both_sides_makes_the_comparison_incomplete(tmp_path):
    plan = {"cases": [["lang_x", "a"], ["lang_y", "b"]]}
    for side in ("base", "cand"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    runs, (b, c) = [_run(a=1.0)], (str(tmp_path / x) for x in ("base", "cand"))
    gaps = cm.compared_gaps([b, c], runs, cm.compare(runs, runs)[0])
    assert gaps == ["не сравнились 1 из 2 кейсов, запланированных (lang_y b)"]
    text = cm.render(*cm.compare(runs, runs), b, c, (.02, .02), gaps=gaps)
    assert "Измерение неполно" in text and "Потери в пределах шума" not in text
    full = [{**_run(a=1.0), **_run("lang_y", b=1.0)}]
    assert cm.compared_gaps([b, c], full, cm.compare(full, full)[0]) == []


@pytest.mark.parametrize("planned", [True, False])
def test_cases_of_another_version_do_not_disappear_silently(tmp_path, planned):
    """The baseline was measured on protocol 1 and the candidate on 2: one case of three is compared,
    and losses in the other two are invisible. No conclusion that quality is preserved.
    """
    other = lambda run: {p: r._replace(env=(2, 3)) for p, r in run.items()}  # noqa: E731
    base = [{**_run(a=1.0), **_run("lang_y", b=1.0, c=1.0)}]
    cand = [{**_run(a=1.0), **other(_run("lang_y", b=0.0, c=0.0))}]
    if planned:
        plan = {"cases": [["lang_x", "a"], ["lang_y", "b"], ["lang_y", "c"]]}
        (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    rows, notes = cm.compare(base, cand)
    gaps = cm.compared_gaps([str(tmp_path), str(tmp_path)], base, rows)
    assert len(rows) == 1 and len(gaps) == 1 and "не сравнились 2 из 3 кейсов" in gaps[0]
    text = cm.render(rows, notes, "b", "c", (.02, .02), gaps=gaps)
    assert "Измерение неполно" in text and cm.VERDICTS["noise"] not in text and cm.VERDICTS["incomplete"] in text
    assert cm.compared_gaps([], cand, cm.compare(cand, cand)[0]) == []


@pytest.mark.parametrize("side", ["base", "cand", "control"])
def test_full_run_does_not_hide_an_aborted_repeat(tmp_path, side):
    """Two runs by the plan, some probes of the second did not arrive: a full run next to it does not
    make up for that.
    """
    names = [f"fmt_{i}" for i in range(11)]
    full, part = _saved(tmp_path, "full", dict.fromkeys(names, 1)), _saved(tmp_path, "part", dict.fromkeys(names, 1))
    for path, extra in ((full, []), (part, [["retrieval_needle", "ret_easy"]])):
        plan = {"cases": [["lang_instruction_following", c] for c in names] + extra}
        (tmp_path / os.path.basename(path) / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for pair, verdict in ((f"{full},{full}", "noise"), (f"{full},{part}", "incomplete")):
        text = cm.report(*(pair if side == x else full for x in ("base", "cand", "control")))[1]
        assert cm.VERDICTS[verdict] in text
        assert ("нет 1 из 12 запланированных кейсов (retrieval_needle ret_easy)" in text) == (verdict == "incomplete")


def test_old_grammar_category_covers_its_pairs():
    new = [_run("lang_minimal_pairs", case_gov=1.0, case_gov_00=1.0, case_gov_01=1.0)]
    old = [_run("lang_minimal_pairs", case_gov=1.0)]
    for a, b in ((new, old), (old, new), (new, new)):
        assert cm.compared_gaps([], a, cm.compare(a, b)[0]) == []


def _saved(root, name, results):
    text = "\n".join(["  МОДЕЛЬ: m (local)", "--- Сводка m (local) ---", *(f"  {c}  {k}/1" for c, k in results.items()),
                      f"  OVERALL {sum(results.values())}/{len(results)} = {sum(results.values()) / len(results):.2f}"])
    rc.record_run.record("lang_instruction_following", text, argv=["--checkpoint-set"], store=str(root / name))
    return str(root / name)


@pytest.mark.parametrize("measured,wrong,verdict", [
    (1, 1, "incomplete"), (11, 0, "unclear"), (11, 6, "noise"), (10, 10, "incomplete"), (10, 0, "incomplete")])
def test_incomplete_control_does_not_excuse_the_losses(tmp_path, measured, wrong, verdict):
    """Baseline 11 of 11, candidate 6 of 11. A control of one wrong answer (the other calls failed)
    must not give "100% noise".
    """
    names = [f"fmt_{i}" for i in range(11)]
    base = _saved(tmp_path, "base", dict.fromkeys(names, 1))
    cand = _saved(tmp_path, "cand", {c: int(i >= 5) for i, c in enumerate(names)})
    control = _saved(tmp_path, "control", {c: int(i >= wrong) for i, c in enumerate(names[:measured])})
    text = cm.report(base, cand, control)[1]
    assert cm.VERDICTS[verdict] in text
    assert (f"контроль: нет {11 - measured} из 11 кейсов" in text) == (measured < 11)


def test_one_grammar_error_is_one_loss():
    """A pair, two orders and a category come from the same answers."""
    short = lambda k: _run("lang_minimal_pairs", case_gov_00_both=k / 2, case_gov_00_both_1=1.0,  # noqa: E731
                           case_gov_00_both_2=float(k == 2))
    rows = cm.compare([short(2)], [short(1)])[0]
    assert [(r["case"], r["state"]) for r in rows] == [("case_gov_00_both", "потерян")]
    assert cm.summary(rows, (.02, .02))["verdict"] == "noise"
    assert cm.noise_range([short(2)], STORE, [short(1)])[2].endswith("1 из 1")
    full = lambda k: _run("lang_minimal_pairs", case_gov=(1 + k) / 2, case_gov_00=1.0, case_gov_01=float(k),  # noqa: E731
                          agreement=1.0)
    rows = cm.compare([full(1)], [full(0)])[0]
    assert {r["case"]: r["state"] for r in rows} == {"case_gov_00": "сохранён", "case_gov_01": "потерян",
                                                     "agreement": "сохранён"}
    old = _run("lang_minimal_pairs", case_gov=1.0, agreement=1.0)  # an old record stores only categories
    assert {r["case"] for r in cm.compare([old], [full(1)])[0]} == {"case_gov", "agreement"}


# -- gradient and the short set --


def _stub(calls, structured):
    async def generate_structured(req):
        calls.append(req)
        return structured(req)

    async def generate_text(req):
        calls.append(req)
        return types.SimpleNamespace(text="ок", tool_calls=None)

    async def aclose():
        pass
    return lambda: types.SimpleNamespace(generate_structured=generate_structured, generate_text=generate_text,
                                         aclose=aclose)


def _invalid(req):
    if req.function_name == "check_catalog":  # the first of the two calls of a case
        return types.SimpleNamespace(arguments={"role_title_query": "директор"})
    raise LLMValidationError("missing tool_call")


def _version(text):
    from core import protocol
    return protocol.of_lines(text.split("--- Сводка", 1)[1].splitlines())


@pytest.mark.parametrize("probe", sorted(set(cs.PROBES) & set(co.lang.probes("en")) - {"lang_minimal_pairs"}))
def test_every_english_case_runs_alone(probe, tmp_path):
    import asyncio
    import re
    mod = cs._probe(probe)
    state, cases = dict(vars(mod)), dict(mod.CASES)
    names = list(mod.I18N["en"]["CASES"])
    if probe == "lang_constraint_satisfaction":
        names = list(mod._cases(2))
    if probe == "retrieval_needle":
        names += list(mod.I18N["en"]["CASES_V2"])
    calls = []
    text = asyncio.run(rc.run_probe(probe, names, _stub(calls, _invalid), "m", 1, "en"))
    assert len(calls) == len(names) * cs.PROBES[probe] and _version(text) == cs.PROTOCOL.get(probe, 1)
    russian = [r for r in calls if re.search("[а-яё]", f"{r.system}{r.user}".lower())]
    assert len(russian) == (probe in ("lang_instruction_following", "security_instruction_hierarchy"))  # a request in Russian
    assert mod.CASES == cases and all(vars(mod)[k] is v for k, v in state.items())  # the probe is Russian again
    rc.record_run.record(probe, text, argv=["--checkpoint-set"], store=str(tmp_path))
    assert not co.load(str(tmp_path), STORE)[0]  # there is no Russian record
    assert set(names) <= set(co.load(str(tmp_path), STORE, "en")[0][probe][0].cases)


@pytest.mark.parametrize("probe,case,structured,text", [
    ("retrieval_needle", "ret_hard_collision", {"status": "answer", "text": "РР-5070"}, ""),
    ("retrieval_needle", "ret_hard_collision", {"found": True, "answer": "РР-5070"}, ""),
    ("retrieval_needle", "sem_upload_limit_mid",
     {"status": "answer", "number": 120, "unit": "мегабайт", "relation": "<="}, ""),
    ("retrieval_needle", "abs_present_service_absent_attr", {"found": False, "answer": "20 рабочих дней"}, ""),
    ("retrieval_needle", "abs_present_service_absent_attr", {"status": "missing", "number": 20}, ""),
    *(("lang_constraint_satisfaction", c, {}, f"Личный кабинет. Паспорт.\nСрок: {t} 5 рабочих дней")
      for c in ("T0_anchor_one_fact", "T3_budget9") for t in ("больше", "≤", "не", "двести"))])
def test_known_substitution_fails_in_the_short_run(probe, case, structured, text):
    """Mix-ups checked through a real run of the short set."""
    import asyncio

    async def generate_structured(req):
        return types.SimpleNamespace(arguments=structured)

    async def generate_text(req):
        return types.SimpleNamespace(text=text)

    async def aclose():
        pass
    client = types.SimpleNamespace(generate_structured=generate_structured, generate_text=generate_text, aclose=aclose)
    out = asyncio.run(rc.run_probe(probe, [case], lambda: client, "m", 1)).split("--- Сводка", 1)[1].splitlines()
    assert "  protocol_version=2" in out and co.outcomes(probe, out)[case].score == 0


def test_grammar_pair_needs_both_orders():
    import asyncio
    first = _stub([], lambda req: types.SimpleNamespace(arguments={"choice": 1}, tool_calls=None))
    text = asyncio.run(rc.run_probe("lang_minimal_pairs", ["case_gov_00_both"], first, "m", 1))
    got = co.outcomes("p", text.split("--- Сводка", 1)[1].splitlines())
    assert got["case_gov_00_both"].score == .5
    assert not {"case_gov", "case_gov_00"} & set(got)  # not mixed up with the full probe


def test_checkpoints_outside_the_catalog_stay_apart(tmp_path):
    """In the shared folder _unresolved A1 and A2 have no id: different probes must not merge into one
    model. A probe suffix in a label does not split a model.
    """
    from core import record_run as rr
    for i, (label, axis) in enumerate([("A1", 1), ("A1 (SCALING)", 1), ("A2", 0)]):
        probe = "tools_routing_scalability" if "SCALING" in label else "semantics_negation_condition"
        body = (f"  acc[N=15  ] = {axis}.00   {{'correct': 1}}\n  tools_routing_scalability axis = {axis}.000\n"
                if "SCALING" in label else f"  c1    {axis}/1 = {axis}.00\n  overall={axis}.00\n")
        name = label.removesuffix(" (SCALING)")
        rr.record(probe, f'МОДЕЛЬ: {name}\n  model_label="{name}"\n--- Сводка {label} ---\n{body}',
                  ts=f"2026-12-0{i + 1}T00-00-00", store=str(tmp_path))
    with pytest.raises(ValueError, match="label=A1, label=A2"):
        co.load(str(tmp_path))
    assert set(co.load(f"{tmp_path}::A1")[0]) == {"tools_routing_scalability", "semantics_negation_condition"}
    assert set(co.load(f"{tmp_path}::A2")[0]) == {"semantics_negation_condition"}


def _negation(path, label, ok, day):
    from core import record_run as rr
    rr.record("semantics_negation_condition", f"МОДЕЛЬ: {label}\n  model_label=\"{label}\"\n--- Сводка {label} ---\n"
              f"  c1    {ok}/1 = {ok}.00\n  overall={ok}.00\n", ts=f"2026-12-0{day}T00-00-00", store=str(path))


def _twins(path):
    """The catalogue baseline solved the case; a checkpoint whose label equals its id did not."""
    _negation(path, "gemma4-31b-roff (silicon)", 1, 1)
    _negation(path, "gemma4-31b-roff", 0, 2)


def test_catalog_id_and_checkpoint_name_are_different_models(tmp_path):
    """Equal names must not merge into one model, or a lost case reads as "nobody solves it"."""
    _twins(tmp_path)
    state = {}
    for name in ("gemma4-31b-roff", "label=gemma4-31b-roff"):
        runs = cm.load_many(f"{tmp_path}::{name}", STORE, "ru")[0]
        assert len(co.load(f"{tmp_path}::{name}")[0]["semantics_negation_condition"]) == 1
        state[name] = cm.compare(runs, cm.load_many(f"{tmp_path}::label=gemma4-31b-roff", STORE, "ru")[0])[0][0]["state"]
    assert state == {"gemma4-31b-roff": "потерян", "label=gemma4-31b-roff": "не решают"}
    with pytest.raises(ValueError, match="gemma4-31b-roff, label=gemma4-31b-roff"):
        co.load(str(tmp_path))
    with pytest.raises(ValueError, match="такой модели нет"):
        co.load(f"{tmp_path}::A7")
