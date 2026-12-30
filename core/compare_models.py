"""Compare two models or checkpoints case by case: what is kept, lost and gained.

A mean score hides a trade-off: a model may learn five new cases and forget five old ones with the
score unchanged. Here the outcomes of the same cases (core/case_outcomes.py) are compared, from
records of one protocol version.

    lost              the base solves it in all runs, the candidate in none;
    gained            the reverse;
    kept              both solve it;
    weaker / stronger the pass rate moved by at least 0.3, but not all the way.

A loss is marked as "form" if most answers were rejected by the protocol (no function call, invalid
JSON): the skill may still be there. Several runs of one model are separated by commas; then a case
the base does not always pass is not counted as lost.

The number of losses is compared with noise: the share of cases an unchanged model solved in one run
and failed in the next. It is best measured on the base itself: a repeat, or another quantization of
it on the same setup, in --control. Otherwise the range USUAL_NOISE is used, and a conclusion is
drawn only if it holds at both ends.

A case planned in plan.json or solved by the base but not compared makes the comparison incomplete.
Cases of one probe are dependent, so p is only a guide.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from math import exp, lgamma, log

from core import case_outcomes as co
from core.ui import t

SHIFT = 0.3
# Share of solved cases an unchanged model failed in the next run: 12 of 437 over repeated runs of other
# models, and 11 of 138 at the worst provider.
USUAL_NOISE = (12 / 437, 11 / 138)
STATES = ("потерян", "слабее", "сохранён", "сильнее", "приобретён", "не решают", "неустойчив")
GROUPS = {"graph": "графы", "halluc": "честность и источники", "lang": "язык и инструкции",
          "retrieval": "поиск в тексте", "robust": "устойчивость", "security": "безопасность",
          "semantics": "смысл и правила", "structured": "структурированный вывод", "tools": "инструменты"}
GROUPS_EN = {"graph": "graphs", "halluc": "honesty and sources", "lang": "language and instructions",
             "retrieval": "finding facts in text", "robust": "robustness", "security": "security",
             "semantics": "meaning and rules", "structured": "structured output", "tools": "tools"}


def load_many(specs: str | list[str], store: str, language: str,
              provider: str | None = None) -> tuple[list[dict[str, co.Run]], list[str]]:
    """Runs of the model: one {probe: last record} per source."""
    out, skipped = [], []
    for spec in co.sources(specs, store):
        runs, bad = co.load(spec, store, language, provider)
        out.append({p: co.latest(v) for p, v in runs.items()})
        skipped += [f"{spec}: {x}" for x in bad]
    return out, skipped


def _state(a: list[float], b: list[float]) -> str:
    a_ok, a_bad = min(a) >= co.PASS, max(a) <= co.FAIL
    b_ok, b_bad = min(b) >= co.PASS, max(b) <= co.FAIL
    if a_ok and b_ok:
        return "сохранён"
    if a_ok and b_bad:
        return "потерян"
    if a_bad and b_ok:
        return "приобретён"
    shift = sum(b) / len(b) - sum(a) / len(a)
    if abs(shift) >= SHIFT:
        return "слабее" if shift < 0 else "сильнее"
    return "не решают" if a_bad and b_bad else "неустойчив"


def compare(base: list[dict[str, co.Run]], cand: list[dict[str, co.Run]]) -> tuple[list[dict], list[str]]:
    """(rows for the common cases, reasons why probes could not be compared)."""
    rows, notes = [], []
    probes = sorted({p for r in base + cand for p in r})
    for probe in probes:
        a, b = [r[probe] for r in base if probe in r], [r[probe] for r in cand if probe in r]
        if not a or not b:
            notes.append(t(f"{probe}: нет записи у {'базы' if not a else 'кандидата'}",
                           f"{probe}: not measured for the {'base' if not a else 'candidate'}"))
            continue
        names = t("базы", "base"), t("кандидата", "candidate")
        for side, mine, all_runs in ((names[0], a, base), (names[1], b, cand)):
            if len(mine) < len(all_runs):
                notes.append(t(f"{probe}: запись есть в {len(mine)} из {len(all_runs)} прогонов {side}",
                               f"{probe}: measured in {len(mine)} of {len(all_runs)} {side} runs"))
        if len({r.env for r in a + b}) > 1:
            notes.append(t(f"{probe}: разные версии протокола или генератора либо параметры пробы",
                           f"{probe}: the runs used different protocol versions or settings"))
            continue
        common = co.units(probe, set.intersection(*(set(r.cases) for r in a + b)))
        for side, mine, other in ((names[0], a, b), (names[1], b, a)):
            known = co.units(probe, set().union(*(r.cases for r in other)))
            lost = sorted(known - set.intersection(*(set(r.cases) for r in mine)))
            if common and lost:
                notes.append(t(f"{probe}: у {side} нет {len(lost)} из {len(known)} кейсов другой стороны (",
                               f"{probe}: the {side} lacks {len(lost)} of the {len(known)} cases of the other side (")
                             + ", ".join(lost[:5]) + ("…" if len(lost) > 5 else "") + ")")
        if not common:
            notes.append(f"{probe}: " + (t("исходы по кейсам не печатаются", "it reports no per-case outcomes")
                                         if probe in co.NO_CASES else t("общих кейсов нет", "no cases in common")))
        for case in sorted(common):
            x, y = [r.cases[case] for r in a], [r.cases[case] for r in b]
            state = _state([o.score for o in x], [o.score for o in y])
            rows.append({"probe": probe, "case": case, "state": state, "solved": min(o.score for o in x) >= co.PASS,
                         "base": sum(o.score for o in x) / len(x), "cand": sum(o.score for o in y) / len(y),
                         "form": state in ("потерян", "слабее") and all(co.format_failure(o) for o in y),
                         "why": max(y[-1].tags, key=y[-1].tags.get) if y[-1].tags else ""})
    return rows, notes


def providers(runs: list[dict[str, co.Run]]) -> str:
    """"nanogpt 30, vsegpt 5": how many probes came from each provider."""
    count = Counter(x.provider or t("не указан", "unknown") for r in runs for x in r.values())
    return ", ".join(f"{p} {n}" for p, n in count.most_common())


def provider_note(base: list[dict[str, co.Run]], cand: list[dict[str, co.Run]]) -> str:
    """A different provider means a different build or quantization, which cannot be told apart from a
    change in skill. Empty if both have the same single provider.
    """
    names = {x.provider for r in base + cand for x in r.values()}
    if len(names) < 2:
        return ""
    return t(f"Внимание: записи сняты у разных провайдеров (проб: база — {providers(base)}; кандидат — "
             f"{providers(cand)}). Часть разницы может быть от провайдера; выбрать одного — --base-provider и --cand-provider.",
             f"Warning: the runs come from different providers (probes: base {providers(base)}; candidate "
             f"{providers(cand)}). Part of the difference may come from the provider, not the model.")


def _flips(probe: str, a: dict[str, co.Outcome], b: dict[str, co.Outcome]) -> tuple[int, int]:
    """(solved in a and failed in b, solved in a)."""
    ok = [c for c in co.units(probe, set(a) & set(b)) if a[c].score >= co.PASS]
    return sum(b[c].score <= co.FAIL for c in ok), len(ok)


def upper(lost: int, solved: int) -> float:
    """Upper 95% bound of the share lost/solved (one-sided, exact)."""
    lo, hi = lost / solved, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 1 - tail(solved, mid, lost + 1) > 0.05 else (lo, mid)
    return hi


def lower(lost: int, solved: int) -> float:
    """Lower 95% bound of the share, the counterpart of upper."""
    lo, hi = 0.0, lost / solved
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if tail(solved, mid, lost) > 0.05 else (mid, hi)
    return lo


def control_gaps(base: list[dict[str, co.Run]], control: list[dict[str, co.Run]], rows: list[dict]) -> list[str]:
    """Cases solved by the base and absent from every control run of the same version. A delivery
    failure in the control does not look like a loss: a handful of cases remains, and one random
    error among them looks like huge noise.
    """
    env = {p: x.env for r in base for p, x in r.items()}
    seen = {(p, c) for r in control for p, x in r.items() if x.env == env.get(p) for c in x.cases}
    need = [(r["probe"], r["case"]) for r in rows if r["solved"]]
    lost = [c for c in need if c not in seen]
    return [t(f"контроль: нет {len(lost)} из {len(need)} кейсов, решённых базой",
              f"control: {len(lost)} of the {len(need)} cases the base solves are missing") + _names(lost)] if control and lost else []


def noise_range(base: list[dict[str, co.Run]], store: str,
                control: list[dict[str, co.Run]] = (), complete: bool = True) -> tuple[float, float, str] | None:
    """(lower share, upper share, source). Repeats of the base and the control take priority over
    USUAL_NOISE. The control is the same model on the same setup without further training, for
    example another quantization: its loss share is at least the noise. An incomplete control
    (complete = False) does not define the share by itself: the lower end is the bound, not the
    mean.
    """
    lost = solved = 0
    for x, y in [*zip(base, base[1:]), *((base[0], c) for c in control)]:
        for probe in set(x) & set(y):
            if x[probe].env == y[probe].env:
                k, n = _flips(probe, x[probe].cases, y[probe].cases)
                lost, solved = lost + k, solved + n
    if solved:
        return lost / solved if complete else lower(lost, solved), upper(lost, solved), t(
            f"{'контроль' if control else 'повторы базы'}, {lost} из {solved}",
            f"{'control run' if control else 'repeats of the base'}, {lost} of {solved}")
    return *USUAL_NOISE, t("повторы других моделей, среднее и худший провайдер",
                           "repeated runs of other models, average and worst provider")


def tail(n: int, p: float, k: int) -> float:
    """P(at least k losses out of n) with noise share p. The tail itself is summed: 1 − the rest loses
    small probabilities to rounding.
    """
    if k <= 0:
        return 1.0
    if not 0 < p < 1:
        return float(p >= 1 and k <= n)
    return min(1.0, sum(exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p))
                        for i in range(k, n + 1)))


def _p(p: float) -> str:
    text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    return t(text.replace(".", ","), text)


def summary(rows: list[dict], rate: tuple[float, float] | None) -> dict:
    """verdict: alarm, more losses than noise at any share in the range; noise, not more at any;
    unclear, depends on the share; unknown, noise not measured.
    """
    count = {s: sum(r["state"] == s for r in rows) for s in STATES}
    solved = sum(r["solved"] for r in rows)
    form = sum(r["state"] == "потерян" and r["form"] for r in rows)
    out = {**count, "solved": solved, "form": form, "verdict": "unknown"}
    if rate is None:
        return out
    ps = [tail(solved, x, count["потерян"]) for x in rate]
    many = [p < 0.05 and count["потерян"] > 1 for p in ps]
    return {**out, "expected": [solved * x for x in rate], "p": ps,
            "verdict": "alarm" if all(many) else "unclear" if any(many) else "noise"}


VERDICTS = {
    "alarm": "Потерь больше, чем объясняет шум: нужна расширенная проверка.",
    "noise": "Потери в пределах шума.",
    "unclear": "Вывод зависит от уровня шума: снимите базу ещё раз в том же окружении и передайте "
               "повтор в --control.",
    "incomplete": "Измерено не всё нужное: доснимите недостающие кейсы, прежде чем делать вывод.",
    "empty": "База не решила ни одного общего кейса: терять нечего, о сохранности навыков вывода нет.",
    "settings": "Прогоны сняты с разными или незаписанными настройками, и разница может быть от них: повторите с одинаковыми или, если "
                "проверяете саму настройку, добавьте --ignore-settings.",
    "unknown": "Шум не измерен: снимите базу ещё раз и передайте повтор в --control."}
VERDICTS_EN = {
    "alarm": "More losses than noise explains: this change needs a closer look.",
    "noise": "The losses are within noise.",
    "unclear": "The answer depends on the noise level: run the base once more in the same setup and pass "
               "that run as --control.",
    "incomplete": "Not everything needed was measured: finish the missing cases before drawing a conclusion.",
    "empty": "The base solves none of the common cases: there was nothing to lose, so this says nothing about kept skills.",
    "settings": "The runs used different or unrecorded settings, and the difference may come from them: repeat with the same settings or, "
                "if the setting is the change you test, add --ignore-settings.",
    "unknown": "Noise is not measured: run the base once more and pass that run as --control."}


def verdict_text(verdict: str) -> str:
    return t(VERDICTS[verdict], VERDICTS_EN[verdict])


def _noise_text(s: dict, rate: tuple[float, float] | None, source: str) -> str:
    if rate is None or s["verdict"] in ("empty", "settings"):
        return verdict_text(s["verdict"] if s["verdict"] in ("empty", "settings") else "unknown")
    span = lambda v, f: f(v[0]) if f(v[0]) == f(v[1]) else f"{f(v[0])}–{f(v[1])}"  # noqa: E731
    losses, share = span(s["expected"], lambda x: f"{x:.1f}"), span(rate, lambda x: f"{x:.1%}")
    return (t(f"Шум дал бы {losses} потерь (доля {share}; {source}), ",
              f"Noise alone would lose {losses} cases (rate {share}; {source}), ") + _p(s["p"][0])
            + (f" … {_p(s['p'][1])}" if _p(s["p"][0]) != _p(s["p"][1]) else "") + ". " + verdict_text(s["verdict"]))


def _names(cases: list[tuple[str, str]]) -> str:
    return " (" + ", ".join(" ".join(c) for c in cases[:5]) + ("…" if len(cases) > 5 else "") + ")"


def _planned(spec: str) -> list[tuple[str, str]]:
    """Cases from the plan.json of a short set."""
    path = os.path.join(spec.strip().partition("::")[0], "plan.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [(p, c) for p, c in json.load(f)["cases"]]


def plan_gaps(specs: str | list[str], runs: list[dict[str, co.Run]], side: str, store: str = co.STORE) -> list[str]:
    """Planned cases without an outcome, per run: a complete run does not make up for an interrupted
    repeat.
    """
    out = []
    for spec, got in zip(co.sources(specs, store), runs):
        plan = _planned(spec)
        if lost := [(p, c) for p, c in plan if p not in got or c not in got[p].cases]:
            out.append(t(f"{side} {spec.strip()}: нет {len(lost)} из {len(plan)} запланированных кейсов",
                         f"{side} {spec.strip()}: {len(lost)} of {len(plan)} planned cases are missing") + _names(lost))
    return out


def compared_gaps(specs: list[str | list[str]], base: list[dict[str, co.Run]], rows: list[dict],
                  store: str = co.STORE) -> list[str]:
    """What the comparison lacks: planned cases and those solved by the base. The reason does not
    matter: a case that was not compared cannot be called kept.
    """
    got = {(r["probe"], r["case"]) for r in rows}
    # an old record stores the grammar category, a new one also its pairs: these are the same
    # answers
    got |= {(p, c) for r in base for p in r for c in r[p].cases
            if p == "lang_minimal_pairs" and any(p == q and re.fullmatch(re.escape(k) + r"_\d+", c) for q, k in got)}
    plan = {x for side in specs for spec in co.sources(side, store) for x in _planned(spec)}
    solved = {(p, c) for p in {p for r in base for p in r}
              for c in co.units(p, set().union(*(r[p].cases for r in base if p in r)))
              if min(r[p].cases[c].score for r in base if p in r and c in r[p].cases) >= co.PASS}
    out = []
    for need, what in ((plan, t("запланированных", "planned")), (solved - plan, t("решённых базой", "solved by the base"))):
        if lost := sorted(need - got):
            out.append(t(f"не сравнились {len(lost)} из {len(need)} кейсов, {what}",
                         f"{len(lost)} of {len(need)} cases {what} could not be compared") + _names(lost))
    return out


SETTINGS = ("kind", "reasoning", "tool_choice", "max_tokens", "extra_body")


def _settings(spec: str) -> dict | None:
    """Generation settings from plan.json; None for a run without a plan (a stored model)."""
    path = os.path.join(spec.strip().partition("::")[0], "plan.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        model = json.load(f).get("model") or {}
    return {k: model[k] for k in SETTINGS if k in model}


def settings_gaps(base: list[str], others: list[str]) -> list[str]:
    """Settings in which runs differ from the first run of the base. An unrecorded setting is a
    difference too: with another answer limit or function calling mode the same skill gives another
    result.
    """
    known = [(s, _settings(s)) for s in [*base, *others]]
    if not any(x for _, x in known):  # stored models and run_checkpoint: provider_note checks their conditions
        return []
    show = lambda x, k: json.dumps(x[k], ensure_ascii=False) if k in x else t("не записано", "not recorded")  # noqa: E731
    first, one = known[0]
    if lost := [s.strip() for s, x in known if not x]:
        return [t(f"настройки не записаны: {', '.join(lost)}", f"settings are not recorded: {', '.join(lost)}")]
    return [f"{k}: {first.strip()} {show(one, k)}, {spec.strip()} {show(x, k)}" for spec, x in known[1:] for k in SETTINGS
            if (k in one or k in x) and (k not in one or k not in x or one[k] != x[k])]


def judge(rows: list[dict], rate: tuple[float, float] | None, gaps: list[str] | None = None,
          settings: list[str] | None = None) -> dict:
    """summary adjusted for incompleteness: an alarm stays an alarm even on part of the cases, but not
    with different settings.
    """
    s = summary(rows, rate)
    if not s["solved"]:
        s["verdict"] = "empty"
    elif settings:
        s["verdict"] = "settings"
    elif gaps and s["verdict"] != "alarm":
        s["verdict"] = "incomplete"
    return s


def render(rows: list[dict], notes: list[str], base: str, cand: str, rate: tuple[float, float] | None,
           examples: int = 40, warning: str = "", source: str = "", gaps: list[str] | None = None,
           settings: list[str] | None = None) -> str:
    s = judge(rows, rate, gaps, settings)
    out = [t(f"# Сравнение по кейсам: {base} → {cand}", f"# Case by case: {base} → {cand}"), "", t(
           f"Общих кейсов {len(rows)}, база решает {s['solved']}. Сохранено {s['сохранён']}, "
           f"**потеряно {s['потерян']}** (из них по форме ответа {s['form']}), "
           f"**приобретено {s['приобретён']}**, слабее {s['слабее']}, сильнее {s['сильнее']}.",
           f"{len(rows)} cases in common, the base solves {s['solved']}. Kept {s['сохранён']}, "
           f"**lost {s['потерян']}** ({s['form']} of them by answer format, so the skill may still be there), "
           f"**gained {s['приобретён']}**, weaker {s['слабее']}, stronger {s['сильнее']}."), "",
           *([warning, ""] if warning else []),
           *([t("**Настройки не совпадают**: ", "**Different settings**: ") + "; ".join(settings) + ".", ""] if settings else []),
           *([t("**Измерение неполно**, вывод о сохранности делать нельзя: ",
                "**The measurement is incomplete**, so it cannot show that skills were kept: ") + "; ".join(gaps) + ".", ""] if gaps else []),
           _noise_text(s, rate, source), "",
           t("| Навык | Кейсов | База | Кандидат | Потеряно | Приобретено |",
             "| Skill | Cases | Base | Candidate | Lost | Gained |"), "|---|---:|---:|---:|---:|---:|"]
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["probe"].split("_")[0]].append(r)
    for g, rs in sorted(by.items(), key=lambda x: -sum(r["state"] == "потерян" for r in x[1])):
        out.append(f"| {t(GROUPS, GROUPS_EN).get(g, g)} | {len(rs)} | {sum(r['base'] for r in rs) / len(rs):.0%} | "
                   f"{sum(r['cand'] for r in rs) / len(rs):.0%} | {sum(r['state'] == 'потерян' for r in rs)} | "
                   f"{sum(r['state'] == 'приобретён' for r in rs)} |")
    for state, title in (("потерян", t("Потеряны", "Lost")), ("приобретён", t("Приобретены", "Gained"))):
        got = [r for r in rows if r["state"] == state]
        if got:
            out += ["", f"## {title}", "", t("| Проба | Кейс | База | Кандидат | Причина |",
                                                 "| Probe | Case | Base | Candidate | Reason |"), "|---|---|---:|---:|---|"]
            for r in got[:examples]:
                why = (t("форма: ", "format: ") if r["form"] else "") + r["why"].replace("|", "/")[:70]
                out.append(f"| {r['probe']} | {r['case']} | {r['base']:.2f} | {r['cand']:.2f} | {why} |")
            if len(got) > examples:
                out.append(t(f"\nЕщё {len(got) - examples}, полный список — в --csv.",
                             f"\n{len(got) - examples} more; the full list is in --json."))
    if notes:
        out += ["", t("## Не сравнивались", "## Not compared"), ""] + [f"- {n}" for n in notes]
    return "\n".join(out) + "\n"


def report(base_spec: str, cand_spec: str, control_spec: str = "", store: str = co.STORE, language: str = co.lang.DEFAULT,
           noise_rate: float | None = None, base_provider: str | None = None,
           cand_provider: str | None = None, ignore_settings: bool = False) -> tuple[list[dict], str, dict]:
    """(rows by case, report, summary with the verdict and the list of gaps)."""
    base_specs, control_specs, cand_specs = (co.sources(x, store) for x in (base_spec, control_spec, cand_spec))
    base, bad_a = load_many(base_specs, store, language, base_provider)
    control, bad_c = load_many(control_specs, store, language)
    cand, bad_b = load_many(cand_specs, store, language, cand_provider)
    rows, notes = compare(base, cand)
    if not rows:
        raise ValueError(t("общих кейсов нет: ", "no cases in common: ") + "; ".join(notes[:5]))
    names = t("база", "base"), t("кандидат", "candidate"), t("контроль", "control")
    missing = control_gaps(base, control, rows) + plan_gaps(control_specs, control, names[2], store)
    found = ((noise_rate, noise_rate, t("задана --noise", "set by --noise")) if noise_rate is not None
             else noise_range(base, store, control, not missing))
    rate, source = (found[:2], found[2]) if found else (None, "")
    gaps = (plan_gaps(base_specs, base, names[0], store) + plan_gaps(cand_specs, cand, names[1], store)
            + compared_gaps([base_specs, cand_specs], base, rows, store) + missing)
    skipped = [t(f"запись пропущена, {x}", f"run skipped, {x}") for x in bad_a + bad_b + [f"{names[2]} {x}" for x in bad_c]]
    settings = [] if ignore_settings else settings_gaps(base_specs, cand_specs + control_specs)
    text = render(rows, notes + skipped, base_spec, cand_spec, rate, warning=provider_note(base, cand),
                  source=source, gaps=gaps, settings=settings)
    return rows, text, {**judge(rows, rate, gaps, settings), "gaps": gaps, "settings": settings}
