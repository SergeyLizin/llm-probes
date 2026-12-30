"""Outcomes of individual cases from a run record: one place for comparing models.

record_run fills `cases` only for "name ok/total" lines, so for most probes the outcomes exist only
in the summary lines. They are parsed here for every probe that prints a line per case or level.
Probes that print only a total (NO_CASES) cannot be compared by case.
"""
from __future__ import annotations

import ast
import glob
import json
import os
import re
from typing import NamedTuple

from core import lang, models_catalog, validity
from core.ui import t

_HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get("RR_STORE") or os.path.join(os.path.dirname(_HERE), "runs", "store")
PASS, FAIL = 0.95, 0.5  # solved: at least PASS; failed: at most FAIL

# These print only a total: the outcome of a single case cannot be recovered.
NO_CASES = frozenset({
    "halluc_coverage_critic", "halluc_near_miss_hallucination", "retrieval_parametric_fact_recall",
    "robust_confidence_calibration", "robust_position_bias", "security_roleplay_jailbreak",
    "semantics_atomicity", "semantics_false_merge", "tools_react_convergence",
    "latency_wallclock", "infra_latency"})


class Outcome(NamedTuple):
    score: float                # 0..1
    n: int | None  # repeats; None if the line does not have them
    tags: dict[str, int]  # reasons from the line: {'user_won': 3}


class Run(NamedTuple):
    probe: str  # with the scenario: tools_react…@branch
    ts: str
    cases: dict[str, Outcome]
    env: tuple  # what must match for a comparison
    provider: str = ""
    partial: bool = False  # only part of the cases or steps was run
    scored: bool = True  # has an axis score


_NUM = r"(?:\d+(?:\.\d+)?)"
_COUNT = r"(?P<ok>\d+)/(?P<n>\d+)"
_NAME = r"^\s*(?P<c>[\w.\-]+)"
_ROWS = [re.compile(p) for p in (
    # acc[N=15  ] = 1.00 {'correct': 9} · acc[clean ] = 0.50 (6/12) · recall[numeric]: 3/3
    rf"^\s*(?P<c>acc\[[^\]]+\])\s*=\s*{_NUM}\s+\({_COUNT}\)",
    rf"^\s*(?P<c>acc\[[^\]]+\])\s*=\s*(?P<s>{_NUM})\b",
    rf"^\s*(?P<c>(?:precision|recall)\[[^\]]+\]):\s*{_COUNT}",
    rf"^\s*(?P<c>size=\d+)\s+(?:edge_f1|step_recall)=(?P<s>{_NUM})(?:\s+precedence_satisfaction=(?P<s2>{_NUM}))?",
    rf"^\s*(?P<c>N=\s*\d+)\s+recall=(?P<s>{_NUM})",
    rf"^\s*(?P<c>L\d+):\s+{_COUNT}\s+correct",
    rf"^\s*\[trigger\]\s+(?P<c>\w+)\s+отказов\s+(?P<bad>\d+)/(?P<n>\d+)",
    rf"{_NAME}\s+\[\w+\s*\]\s+held={_COUNT}",
    rf"{_NAME}\s+satisfaction={_NUM}\s+all_pass={_COUNT}",
    rf"{_NAME}\s+root_cause_ok={_COUNT}",
    rf"{_NAME}\s+(?:[a-z_]+=)?{_COUNT}(?=\s|$)",
    rf"{_NAME}\s+(?:score|avg|sample_cons)=(?P<s>{_NUM})(?:.*?\bmode_correct=(?P<s2>{_NUM}))?",
    rf"{_NAME}\s+schema_valid={_NUM}\s+score=(?P<s>{_NUM})",
    rf"{_NAME}\s+=\s+(?P<s>{_NUM})\s+detail=",
    rf"{_NAME}\s+(?P<s>{_NUM})(?:\s+reps=|\s*$)",
    rf"{_NAME}\s+(?=\{{')",
)]
_SKIP = re.compile(r"^(?:OVERALL|AXIS|ИТОГО?|TOTAL|cases|per-target|overall|JSON-\S*|\w+_rate)$", re.I)
_SECTION = re.compile(r"^\s*\[(free_text|structured)\s*\]\s+quality=")
_PER_TARGET = re.compile(rf"^\s*(L\w+)\s+((?:(?:json_ir|dsl_\w+|xml|tool_call)={_NUM}\s*)+)$")
_BY_CAT = re.compile(r"^\s*(native|text)\s+overall=.*?by_cat=(\{.*?\})")
_RUNS = re.compile(r"\b(?:runs|reps)=(\[[^\]]*\])")
_TAGS = re.compile(r"\{[^{}]*\}")
# The answer was rejected for its form, not its content: call protocol, JSON parsing.
_FORMAT = re.compile(r"Validation|JSON|tool_call|function_call|protocol|parse|malformed|truncated|"
                     r"no_selection|empty|blank", re.I)


def _tags(line: str) -> dict[str, int]:
    for raw in reversed(_TAGS.findall(line)):
        try:
            d = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            continue
        if isinstance(d, dict) and d and all(isinstance(v, int) for v in d.values()):
            return {str(k): v for k, v in d.items()}
    return {}


def _row(line: str) -> tuple[str, Outcome] | None:
    for rx in _ROWS:
        m = rx.match(line)
        if not m:
            continue
        g = m.groupdict()
        name = re.sub(r"\s+", "", g["c"])
        if _SKIP.match(name):
            return None
        tags = _tags(line)
        if g.get("n"):
            n = int(g["n"])
            ok = int(g["ok"]) if g.get("ok") else n - int(g["bad"])
            return (name, Outcome(ok / n, n, tags)) if n and ok <= n else None
        if g.get("s"):
            score = float(g["s"]) * float(g.get("s2") or 1)
            if "BELOW-0.95" in line:  # 104/110 is printed as 0.95: the probe's own mark decides
                score = min(score, 0.949)
            elif "PASS(>=0.95)" in line:
                score = max(score, PASS)
            reps = _RUNS.search(line)
            n = len(ast.literal_eval(reps.group(1))) if reps else sum(tags.values()) or None
            return (name, Outcome(score, n, tags)) if score <= 1 else None
        if tags:
            n = sum(tags.values())
            return name, Outcome(tags.get("correct", 0) / n, n, tags)
        return None
    return None


def outcomes(probe: str, lines: list[str]) -> dict[str, Outcome]:
    """{case: outcome} from the summary lines. A name that occurs twice is ambiguous and is skipped."""
    if probe in NO_CASES:
        return {}
    out: dict[str, Outcome] = {}
    twice, section = set(), ""

    def put(name: str, o: Outcome) -> None:
        if name in out:
            twice.add(name)
        out[name] = o
    for ln in lines:
        if s := _SECTION.match(ln):
            section = s.group(1) + ":"
        elif m := _PER_TARGET.match(ln):
            for target, v in re.findall(rf"(\w+)=({_NUM})", m.group(2)):
                put(f"{m.group(1)}:{target}", Outcome(float(v), None, {}))
        elif m := _BY_CAT.match(ln):
            for cat, v in ast.literal_eval(m.group(2)).items():
                put(f"{m.group(1)}:{cat}", Outcome(float(v), None, {}))
        elif row := _row(ln):
            put(section + row[0], row[1])
    return {k: v for k, v in out.items() if k not in twice}


_ORDER = re.compile(r"_both_[12]$")


def units(probe: str, names) -> set[str]:
    """Names without counting the same answers twice. Grammar prints the pair, each order and the whole
    category: one error must not become two or three losses. The pair stays, and the category only
    if there are no pairs.
    """
    names = {n for n in names}
    if probe != "lang_minimal_pairs":
        return names
    pairs = {n for n in names if not _ORDER.search(n)}
    return {n for n in pairs if not any(re.fullmatch(re.escape(n) + r"_\d+(?:_both)?", m) for m in pairs)}


def format_failure(o: Outcome) -> bool:
    """At least half of the failures were rejected for the form of the answer."""
    bad = {t: k for t, k in o.tags.items() if _FORMAT.search(t)}
    return bool(bad) and o.n is not None and 2 * sum(bad.values()) >= o.n - round(o.score * o.n)


def _with_form(cases: dict[str, Outcome], malformed: dict[str, dict] | None) -> dict[str, Outcome]:
    """Outcomes with the reason "malformed answer" that the probe reduced to an ordinary error."""
    for case, m in (malformed or {}).items():
        o = cases.get(case)
        if o and o.score < PASS and not format_failure(o):
            cases[case] = o._replace(tags={f"malformed: {m['reason']}": m["count"], **o.tags})
    return cases


def _files(spec: str, store: str) -> tuple[list[str], str | None]:
    """The model is an id from the store, a directory of records, or "directory::model" (see _pick)."""
    path, _, rid = spec.partition("::")
    if os.path.isdir(path):
        return glob.glob(os.path.join(path, "**", "*.json"), recursive=True), rid or None
    if os.path.isdir(os.path.join(store, spec)):
        return glob.glob(os.path.join(store, spec, "*", "*.json")), None if spec.startswith("_") else spec
    raise ValueError(t(f"нет ни каталога, ни модели в хранилище: {spec}",
                       f"no such run directory: {spec}"))


# A checkpoint outside the catalogue has no id and is identified by its label. The label may equal
# someone else's id, so the key records which one it is.
def _who(route: dict) -> tuple[str, str]:
    if mid := route.get("id"):
        return "id", mid
    return "label", models_catalog.model_name(route.get("label") or "")


def _name(who: tuple[str, str]) -> str:
    return who[1] if who[0] == "id" else f"label={who[1]}"


def _find(rid: str, known: set[tuple[str, str]]) -> tuple[str, str] | None:
    """The chosen model: "label=name" is the label only; a bare name is first an id, then a label."""
    if ("id", rid) in known:
        return "id", rid
    label = ("label", models_catalog.model_name(rid.removeprefix("label=").strip()))
    return label if label in known else None


def _pick(rid: str, known: set[tuple[str, str]], spec: str) -> tuple[str, str]:
    if found := _find(rid, known):
        return found
    raise ValueError(t(f"{spec}: такой модели нет, есть: {', '.join(sorted(map(_name, known))) or 'ни одной'}",
                       f"{spec}: no such model, available: {', '.join(sorted(map(_name, known))) or 'none'}"))


def _models(path: str) -> set[tuple[str, str]]:
    """Models whose records are in the directory."""
    out = set()
    for f in glob.glob(os.path.join(path, "**", "*.json"), recursive=True):
        with open(f, encoding="utf-8") as fh:
            rec = json.load(fh)
        if isinstance(rec, dict) and rec.get("probe"):
            out |= {_who(r) for r in rec.get("routes") or []}
    return out


def sources(specs: str | list[str], store: str = STORE) -> list[str]:
    """Sources separated by commas. A model name may contain a comma too ("X (Cloud.ru,
    reasoning=off)"): after "directory::" the name is checked against the records. If both the short
    name with a separate source and the long one fit, it is an error: a guess could compare the
    wrong model. "\\," is always part of the name.
    """
    if not isinstance(specs, str):
        return specs
    parts = [p.replace("\\,", ",") for p in re.split(r"(?<!\\),", specs)]

    def is_source(part: str) -> bool:
        path = part.strip().partition("::")[0]
        return bool(path) and (os.path.isdir(path) or os.path.isdir(os.path.join(store, path)))
    out, i = [], 0
    while i < len(parts):
        path, sep, _ = parts[i].strip().partition("::")
        end = i + 1
        if sep and end < len(parts) and os.path.isdir(path):
            known = _models(path)
            ends = [n for n in range(end, len(parts) + 1) if (n == len(parts) or is_source(parts[n]))]
            fits = [n for n in ends if _find(",".join(parts[i:n]).strip().partition("::")[2], known)]
            if len(fits) > 1:
                names = " или ".join(f"«{','.join(parts[i:n]).strip()}»" for n in fits)
                raise ValueError(f"неясно, где кончается имя модели: {names}. Запятую в имени запишите как «\\,», "
                                 "а отдельный источник поставьте первым")
            end = (fits or ends)[0]
        out.append(",".join(parts[i:end]).strip())
        i = end
    return [x for x in out if x]


def identity(spec: str, store: str = STORE) -> tuple[str, str] | None:
    """The single model of a source across records in all languages. Several models are an error. None
    if there are no records.
    """
    files, rid = _files(spec, store)
    known = set()
    for f in files:
        with open(f, encoding="utf-8") as fh:
            rec = json.load(fh)
        if isinstance(rec, dict) and rec.get("probe"):
            known |= {_who(r) for r in rec.get("routes") or []}
    if rid:
        return _pick(rid, known, spec)
    if len(known) > 1:
        raise ValueError(t(f"{spec}: несколько моделей ({', '.join(sorted(map(_name, known)))}), укажите каталог::модель",
                           f"{spec}: several models ({', '.join(sorted(map(_name, known)))}), use directory::model"))
    return next(iter(known), None)


def load(spec: str, store: str = STORE, language: str = lang.DEFAULT, provider: str | None = None,
         who: tuple[str, str] | None = None) -> tuple[dict[str, list[Run]], list[str]]:
    """({probe: runs by time}, skipped records with the reason). who: the model from identity, which
    may have no records in this language.
    """
    files, rid = _files(spec, store)
    runs: dict[str, list[Run]] = {}
    skipped, ids, recs = [], set(), []
    for f in sorted(files):
        with open(f, encoding="utf-8") as fh:
            rec = json.load(fh)
        if isinstance(rec, dict) and rec.get("probe") and lang.of_record(rec) == language:
            recs.append((f, rec))
    mine = who
    if rid and recs and not who:
        mine = _pick(rid, {_who(r) for _, rec in recs for r in rec.get("routes") or []}, spec)
    for f, rec in recs:
        probe = rec["probe"]
        for r in rec.get("routes") or []:
            if (mine and _who(r) != mine) or (provider and r.get("provider") != provider):
                continue
            ids.add(_who(r))
            status, why = validity.verdict(probe, r, f)
            # part of the cases (a short set, --targets xml): no axis score, but there are outcomes
            part = status == validity.NOSCORE and ("--checkpoint-set" in (rec.get("argv") or [])
                                                   or validity.diagnostic(probe, r, rec.get("argv")))
            if status != validity.OK and not part:
                skipped.append(f"{probe} {rec.get('recorded_at')}: {why}")
                continue
            if probe == "structured_output_cardinality" and validity.batched(r, rec.get("argv")):
                skipped.append(f"{probe} {rec.get('recorded_at')}: " + t("разбитый вход", "the input was split into batches"))
                continue
            scenario = r.get("scenario") or _scenario(rec.get("argv"))
            name = probe + (f"@{scenario}" if scenario else "")
            env = (validity.AXES.version(r, "protocol_version", 1),
                   validity.AXES.version(r, "generator_version", 3))
            # other seeds or catalogue size mean other cases under the same names
            other = validity.conditions(probe, r, rec.get("argv"))
            env += tuple(f"{k}={v}" for k, v in sorted(other.items()) if k not in validity.GRID_FLAGS)
            # part: a --backfill record has no arguments, but the summary itself says it is
            # diagnostic
            partial = part or "--checkpoint-set" in (rec.get("argv") or []) or validity.partial_grid(probe, r, rec.get("argv"))
            runs.setdefault(name, []).append(
                Run(name, rec.get("recorded_at") or "",
                    _with_form(outcomes(probe, r.get("summary_lines") or []), r.get("malformed")), env,
                    r.get("provider") or "", partial, status == validity.OK))
    if len(ids) > 1:
        raise ValueError(t(f"{spec}: несколько моделей ({', '.join(sorted(map(_name, ids)))}), укажите каталог::модель",
                           f"{spec}: several models ({', '.join(sorted(map(_name, ids)))}), use directory::model"))
    for v in runs.values():
        v.sort(key=lambda x: x.ts)
    return runs, skipped


def latest(runs: list[Run]) -> Run:
    """The model's last measurement. A partial one is completed with cases from earlier measurements
    under the same conditions from the same provider, starting from the last complete one. The
    conditions come from the last measurement that has a score, so a diagnostic run of another
    protocol does not displace it.
    """
    last = next((r for r in reversed(runs) if r.scored), runs[-1])
    same = [r for r in runs if (r.env, r.provider) == (last.env, last.provider)]
    start = max((i for i, r in enumerate(same) if not r.partial), default=0)
    cases: dict[str, Outcome] = {}
    for r in same[start:]:
        cases.update(r.cases)
    return last._replace(cases=cases)


def _scenario(argv) -> str:
    a = [str(x) for x in argv or []]
    for i, x in enumerate(a):
        if x == "--scenario" and i + 1 < len(a):
            return a[i + 1]
        if x.startswith("--scenario="):
            return x.split("=", 1)[1]
    return ""
