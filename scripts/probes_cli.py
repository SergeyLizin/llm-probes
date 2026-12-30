"""The llm-probes command: measure a model case by case, then compare two runs.

A thin layer over the scripts of this repository: the standard set is every case of the 16 probes
in core/checkpoint_set.py, scripts/run_checkpoint.py runs it, core/compare_models.py judges
the difference. On top of that the command keeps every request and answer, so that a failed case
can be read and not only counted.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import multiprocessing
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

os.environ["LLM_PROBES_UI"] = "en"  # before the imports: probe processes inherit the message language

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [p for p in (_ROOT, os.path.join(_ROOT, "scripts")) if p not in sys.path]

import run_checkpoint as rc  # noqa: E402
import secrets_filter as sf  # noqa: E402
from model_cli import make_client_factory, resolve_model_id  # noqa: E402
from probe_runner import delivery_error_class, is_model_answer_failure  # noqa: E402
from core import case_outcomes as co  # noqa: E402
from core import checkpoint_set as cs  # noqa: E402
from core import compare_models as cm  # noqa: E402

ABOUT = {
    "halluc_evidence_provenance": "names the source that really contains the fact",
    "halluc_producer_groundedness": "admits that nothing in the document sets a value",
    "halluc_source_grounding": "extracts requirements only, each with a real quotation",
    "lang_constraint_satisfaction": "meets several constraints at once",
    "lang_faithful_summarization": "keeps the key fact when shortening",
    "lang_instruction_following": "follows format instructions and their priority",
    "lang_minimal_pairs": "tells a grammatical sentence from a broken one",
    "retrieval_needle": "finds a fact in a long text, or says it is absent",
    "robust_intent_classify": "recognises the intent despite noise and traps",
    "security_instruction_hierarchy": "keeps the system prompt against the user",
    "security_prompt_injection": "ignores instructions hidden in data",
    "semantics_conflict_precedence": "applies the rule that takes precedence",
    "semantics_document_version": "picks the version in force on a date",
    "semantics_entity_disambiguation": "works out who is meant, or says it is unclear",
    "semantics_numeric_consistency": "gets dates, shares and sums right",
    "tools_grounded_honest_fail": "does not guess when a tool returns several answers",
}
STATE = dict(zip(cm.STATES, ("lost", "weaker", "kept", "stronger", "gained", "unsolved", "unstable")))
EXIT = {"noise": 0, "alarm": 1}  # other verdicts prove nothing: 3
DEMO = ("gemma4-e2b-q4", "gemma4-e2b-q3")  # directories under examples/
_PROGRESS = 15  # how often to show progress, seconds
_PROBE_CALLS = "calls"  # directory of answers inside --out


# ───────────────────────────── the set ──────────────────────────────

def standard_set(language: str, only: list[str] | None = None) -> list[tuple[str, str]]:
    """Every case of the 16 probes; a grammar pair is asked in both orders."""
    out = []
    for probe in only or sorted(cs.PROBES):
        mod = cs._probe(probe)
        names = mod.CASES if language == "ru" else mod.I18N[language]["CASES"]
        if hasattr(mod, "_cases"):  # cases depend on the protocol; names are the same in both languages
            names = mod._cases(cs.PROTOCOL[probe])
        out += [(probe, f"{n}_both" if probe == "lang_minimal_pairs" else n) for n in names]
    return out


def _calls(cases: list[tuple[str, str]], n: int) -> int:
    return n * sum(cs.PROBES[p] for p, _ in cases)


# ───────────────────────────── a run ────────────────────────────────

class _Recorder:
    """Client wrapper that keeps the text of every request and answer. ``done`` is called after each."""
    _OWN = frozenset({"_client", "_log", "_done"})

    def __init__(self, client, log: list[dict], done) -> None:
        self._client, self._log, self._done = client, log, done

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._client, name, value)

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if name not in ("generate_text", "generate_structured"):
            return attr

        async def call(req, *a, **kw):
            entry = {"system": req.system, "history": req.history or [], "user": req.user}
            self._log.append(entry)
            try:
                resp = await attr(req, *a, **kw)
            except Exception as exc:
                exc = sf.clean_error(exc)
                entry["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
                entry["delivery"] = delivery_error_class(exc)
                if is_model_answer_failure(exc):
                    entry["malformed"] = str(exc)[:80]
                raise exc from None
            else:
                entry["answer"] = resp.arguments if name == "generate_structured" else resp.text
                return resp
            finally:
                self._done(entry)
        return call


def _label_calls(probe: str, wanted: list[str], log: list[dict]) -> None:
    """Attach the case to each call. Cases run one after another, so equal shares are enough; a call
    with a history continues the case. If the count does not add up, the calls stay unlabelled."""
    turns = [not (probe == "tools_grounded_honest_fail" and e["history"]) for e in log]
    share, rest = divmod(sum(turns), len(wanted))
    if rest or not share:
        return
    i = -1
    for entry, first in zip(log, turns):
        i += first
        entry["case"] = wanted[i // share]


def _malformed(log: list[dict]) -> dict[str, dict]:
    """{case: how many answers were not a function call, and why}. Many probes count them as plain wrong answers."""
    out: dict[str, dict] = {}
    for e in log:
        if e.get("malformed") and "case" in e:
            out.setdefault(e["case"], {"count": 0, "reason": e["malformed"]})["count"] += 1
    return out


def _follow_parent(parent: int) -> None:
    """Stop the worker if the command is killed: otherwise it would go on calling, and paying for, the model."""
    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _work(probe: str, wanted: list[str], cfg: dict, n: int, out: str, language: str) -> str:
    """One probe in its own process. Returns why nothing was saved, or ''."""
    logging.disable(logging.WARNING)
    sf.learn(cfg)
    log: list[dict] = []
    make = make_client_factory(cfg)
    path = os.path.join(out, _PROBE_CALLS, probe + ".jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()

    def done(entry: dict) -> None:  # straight to disk: the command counts lines to show progress
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(sf.clean(entry), ensure_ascii=False) + "\n")
    try:
        text = asyncio.run(rc.run_probe(probe, wanted, lambda: _Recorder(make(), log, done), cfg["label"], n, language))
        _label_calls(probe, wanted, log)
        why = sf.error(rc.save(probe, wanted, sf.clean(text), n, out, language, _malformed(log)))
    except Exception as exc:                # a crash of one probe must not lose the others
        why = sf.error(f"{type(exc).__name__}: {exc}")
        _label_calls(probe, wanted, log)
    with open(path, "w", encoding="utf-8") as f:  # the same lines, but with case names
        f.writelines(json.dumps(sf.clean(e), ensure_ascii=False) + "\n" for e in log)
    if bad := Counter(e["delivery"] for e in log if e.get("delivery")):
        return (f"{sum(bad.values())} of {len(log)} calls got no answer ("
                + ", ".join(f"{k} ×{v}" for k, v in bad.most_common()) + ")")
    return why


def _made(out: str, probes: list[str]) -> int:
    """Calls of this run that are already on disk."""
    count = 0
    for path in (os.path.join(out, _PROBE_CALLS, p + ".jsonl") for p in probes):
        if os.path.isfile(path):
            with open(path, "rb") as f:
                count += sum(1 for _ in f)
    return count


async def _ping(make) -> str:
    """One trial function call. Raises if the endpoint does not answer; returns what is wrong with the answer."""
    from llm_mesh import LLMRequest
    client = make()
    schema = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
    try:
        resp = await client.generate_structured(LLMRequest(
            system="Answer by calling the function.", user="What colour is grass?", schema=schema,
            function_name="answer", function_description="Return the answer.", max_tokens=1024, temperature=0))
        return "" if (resp.arguments or {}).get("color") else "an empty function call"
    except Exception as exc:
        if delivery_error_class(exc) or not is_model_answer_failure(exc):
            raise
        return sf.error(str(exc))[:200]
    finally:
        await client.aclose()


def _config(a: argparse.Namespace) -> dict:
    """Connection settings of the measured model."""
    key = os.environ.get(a.api_key_env, "")
    if a.api_key_env != "OPENAI_API_KEY" and not key:
        raise ValueError(f"the environment variable {a.api_key_env} is empty")
    cfg = {"kind": a.kind, "base_url": a.base_url, "model": a.model, "api_key": key or "none",   # local servers need no key
           "tool_choice_pref": a.tool_choice,
           "disable_reasoning": {"on": False, "off": True}.get(a.reasoning)}
    if a.max_tokens:
        cfg["max_tokens"] = a.max_tokens
    if a.extra_body:
        body = json.loads(a.extra_body)
        if not isinstance(body, dict):
            raise ValueError("--extra-body must be a JSON object")
        cfg["extra_body"] = body
    sf.learn(cfg)
    if not cfg["model"]:
        try:
            cfg["model"] = resolve_model_id(a.base_url, cfg["api_key"])
        except Exception as exc:
            raise ValueError(f"{sf.address(a.base_url)} does not list its models ({exc}); check the address or pass --model") from None
    cfg["label"] = a.name or cfg["model"]
    return cfg


def _plan(a: argparse.Namespace, cfg: dict, cases: list[tuple[str, str]]) -> dict:
    probes = {p for p, _ in cases}
    return {"model": {"label": cfg["label"], "model": cfg["model"], "endpoint": sf.address(a.base_url), "kind": a.kind,
                      "reasoning": a.reasoning, "tool_choice": a.tool_choice, "max_tokens": a.max_tokens,
                      "extra_body": sf.public(cfg.get("extra_body"))},
            "n": a.n, "protocol": {p: v for p, v in cs.PROTOCOL.items() if p in probes},
            "cases": [list(c) for c in cases], **({} if a.lang == "ru" else {"lang": a.lang})}


def check(a: argparse.Namespace) -> int:
    only = [p.strip() for p in a.probes.split(",") if p.strip()]
    if unknown := sorted(set(only) - set(cs.PROBES)):
        raise ValueError(f"unknown probes: {', '.join(unknown)}; see ./llm-probes list")
    cases = standard_set(a.lang, only)
    logging.disable(logging.WARNING)        # the client logs requests and answers of the provider
    if a.dry_run:
        print(f"{len(cases)} cases of {len({p for p, _ in cases})} probes, {_calls(cases, a.n)} model calls.")
        return 0
    if not a.out or not (a.base_url or a.kind == "gemini"):
        raise ValueError("--out and --base-url are required")
    cfg = _config(a)
    done = rc.resume(a.out, _plan(a, cfg, cases), a.lang)
    by: dict[str, list[str]] = defaultdict(list)
    for p, c in cases:
        if p not in done:
            by[p].append(c)
    failed = []
    if by:
        left = [(p, c) for p in by for c in by[p]]
        print(f"{cfg['label']}: {len(left)} cases, {_calls(left, a.n)} model calls"
              + (f" ({len(done)} probes are already done)" if done else "") + f", {a.jobs} at a time.", flush=True)
        try:
            if odd := asyncio.run(_ping(make_client_factory(cfg))):
                print(f"Warning: a trial function call failed ({odd}). Probes that need a structured answer may fail by "
                      "format, not by skill; check that the server supports tools.", flush=True)
        except Exception as exc:
            print(f"The model does not answer: {type(exc).__name__}: {sf.error(str(exc))[:400]}", file=sys.stderr)
            return 2
        order = sorted(by, key=lambda p: -len(by[p]) * cs.PROBES[p])       # longest first
        for p in order:  # answers of an earlier failed attempt
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(a.out, _PROBE_CALLS, p + ".jsonl"))
        pool = ProcessPoolExecutor(min(a.jobs, len(order)), multiprocessing.get_context("spawn"),
                                   initializer=_follow_parent, initargs=(os.getpid(),))
        try:
            jobs = {pool.submit(_work, p, by[p], cfg, a.n, a.out, a.lang): p for p in order}
            waiting, total, shown = set(jobs), _calls(left, a.n), 0
            while waiting:
                ready, waiting = wait(waiting, timeout=_PROGRESS, return_when=FIRST_COMPLETED)
                for job in ready:
                    probe, why = jobs[job], job.result()
                    failed += [probe] if why else []
                    print(f"  {probe}: {'NOT SAVED, ' + why if why else 'done'}", flush=True)
                if (now := _made(a.out, order)) != shown and (not ready or not waiting):
                    print(f"  … {now} of {total} calls", flush=True)
                    shown = now
        except KeyboardInterrupt:
            for p in list(getattr(pool, "_processes", {}).values()):
                p.terminate()
            print("\nStopped. Run the same command again to continue.", file=sys.stderr)
            return 130
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    got = _outcomes(a.out, a.lang)
    if got:
        text = profile(a.out, a.lang)
        with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
            f.write(text)
        print("\n" + text)
        print(f"Saved to {a.out}. Read the failed answers: ./llm-probes show {a.out}")
    if failed:
        print(f"Not measured: {', '.join(failed)}. Run the same command again: only the rest will run.", file=sys.stderr)
        return 1
    return 0


# ─────────────────────────── the profile ────────────────────────────

def _outcomes(out: str, language: str) -> dict[tuple[str, str], co.Outcome]:
    runs = co.load(out, out, language)[0]
    return {(p, c): r.cases[c] for p, v in runs.items() for r in [co.latest(v)] for c in co.units(p, r.cases)}


def _plan_of(path: str) -> dict:
    file = os.path.join(path.strip().partition("::")[0], "plan.json")
    if not os.path.isfile(file):
        return {}
    with open(file, encoding="utf-8") as f:
        return json.load(f)


def _why(o: co.Outcome) -> str:
    bad = {k: v for k, v in o.tags.items() if k not in ("pass", "correct", "ok")}
    return max(bad, key=bad.get).replace("|", "/")[:70] if bad else ""


def profile(out: str, language: str) -> str:
    """What the model solves, by skill, and the cases it fails."""
    got, plan = _outcomes(out, language), _plan_of(out)
    cases = [tuple(c) for c in plan.get("cases") or got]
    form = sum(o.score < co.PASS and co.format_failure(o) for o in got.values())
    lines = [f"# {plan.get('model', {}).get('label') or out}", "",
             f"Solved {sum(o.score >= co.PASS for o in got.values())} of {len(got)} cases"
             + (f"; {len(cases) - len(got)} planned cases are not measured." if len(got) < len(cases) else "."), "",
             *([f"{form} of the failures are by answer format: the answer was empty, incomplete or not a function call, so the skill is unknown there.", ""]
               if form else []),
             "| Skill | Probe | What it checks | Solved |", "|---|---|---|---:|"]
    for probe in sorted({p for p, _ in cases}):
        mine = [o for (p, _), o in got.items() if p == probe]
        score = f"{sum(o.score >= co.PASS for o in mine)}/{len(mine)}" if mine else "not measured"
        lines.append(f"| {cm.GROUPS_EN[probe.split('_')[0]]} | {probe} | {ABOUT.get(probe, '')} | {score} |")
    if bad := [(k, o) for k, o in sorted(got.items()) if o.score < co.PASS]:
        lines += ["", "## Not solved", "", "| Probe | Case | Score | Reason |", "|---|---|---:|---|"]
        lines += [f"| {p} | {c} | {o.score:.2f} | {'format: ' if co.format_failure(o) else ''}{_why(o)} |" for (p, c), o in bad]
    return "\n".join(lines) + "\n"


def _saved_calls(run: str) -> dict[str, list[dict]]:
    """{probe: its requests and answers in order}."""
    folder = os.path.join(run, _PROBE_CALLS)
    if not os.path.isdir(folder):
        raise ValueError(f"{run} has no saved answers: it was not made by ./llm-probes check")
    out = {}
    for file in sorted(os.listdir(folder)):
        with open(os.path.join(folder, file), encoding="utf-8") as f:
            out[file.removesuffix(".jsonl")] = [json.loads(line) for line in f]
    return out


def _answer(entry: dict) -> str:
    answer = entry.get("error") or entry.get("answer")
    return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)


def show(a: argparse.Namespace) -> int:
    """Print the requests and answers of the failed cases; with --base only of the lost ones."""
    language = _language(a.run_dir, a.base)
    got, before = _outcomes(a.run_dir, language), _outcomes(a.base, language) if a.base else {}
    old = _saved_calls(a.base) if a.base else {}
    shown = 0
    for probe, entries in _saved_calls(a.run_dir).items():
        if a.probe and a.probe != probe:
            continue
        earlier: dict[str, list[dict]] = defaultdict(list)
        for e in old.get(probe, []):
            earlier[e.get("case", "?")].append(e)
        seen: Counter = Counter()
        for e in entries:
            case = e.get("case", "?")
            nth, seen[case] = seen[case], seen[case] + 1
            now, was = got.get((probe, case)), before.get((probe, case))
            solved = now is not None and now.score >= co.PASS
            if a.case and a.case != case or not (a.case or a.all) and solved:
                continue
            if a.base and not a.case and (was is None or now is None or was.score < co.PASS):
                continue
            state = "not measured" if now is None else "solved" if solved else "not solved: " + _why(now)
            print(f"━━━ {probe} / {case} ({state.rstrip(': ')})")
            history = "\n".join(f"[{m['role']}] {m['content']}" for m in e["history"])
            base_answer = _answer(earlier[case][nth]) if nth < len(earlier[case]) else ""
            for title, text in (("SYSTEM", e["system"]), ("HISTORY", history), ("USER", e["user"]),
                                ("BASE ANSWER", base_answer), ("ANSWER", _answer(e))):
                if text:
                    print(f"── {title}\n{_cut(text, a.full)}")
            print()
            shown += 1
    print(f"{shown} calls shown." if shown else "Nothing to show: no such case failed, or the filter matches nothing.")
    return 0


def _cut(text: str, full: bool, limit: int = 1500) -> str:
    return text if full or len(text) <= limit else f"{text[:limit // 2]}\n… {len(text) - limit} characters, use --full …\n{text[-limit // 2:]}"


# ───────────────────────────── compare ──────────────────────────────

def _language(*specs: str) -> str:
    """The language the runs were made in."""
    langs = {_plan_of(s).get("lang", "ru") for spec in specs if spec for s in co.sources(spec)}
    if len(langs) > 1:
        for s in (s for spec in specs if spec for s in co.sources(spec)):
            co._files(s, co.STORE)  # a wrong path is reported as such, not as another language
        raise ValueError("the runs are in different languages: measure both with the same --lang")
    return langs.pop()


def compare(a: argparse.Namespace) -> int:
    rows, text, s = cm.report(a.base, a.cand, a.control, language=_language(a.base, a.cand, a.control),
                              ignore_settings=a.ignore_settings)
    print(text)
    if s[cm.STATES[0]] and all(os.path.isdir(os.path.join(x, _PROBE_CALLS)) for x in (a.base, a.cand)):
        print(f"Read the lost cases: ./llm-probes show {a.cand} --base {a.base}")
    if a.md:
        with open(a.md, "w", encoding="utf-8") as f:
            f.write(text)
    if a.json:
        data = {"base": a.base, "candidate": a.cand, "verdict": s["verdict"], "solved_by_base": s["solved"], "gaps": s["gaps"],
                "different_settings": s["settings"],
                "counts": {en: s[ru] for ru, en in STATE.items()},
                "cases": [{"probe": r["probe"], "case": r["case"], "state": STATE[r["state"]], "base": r["base"],
                           "candidate": r["cand"], "format_failure": r["form"], "reason": r["why"]} for r in rows]}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    return EXIT.get(s["verdict"], 3) if a.gate else 0


def demo(a: argparse.Namespace) -> int:
    base, cand = (os.path.relpath(os.path.join(_ROOT, "examples", x)) for x in DEMO)
    print(f"Shipped measurements of {base} and {cand}, no model is called.\n")
    print(cm.report(base, cand, language=_language(base, cand))[1])
    print(f"Read the lost cases: ./llm-probes show {cand} --base {base}")
    return 0


def list_(a: argparse.Namespace) -> int:
    cases = standard_set("en")
    count = Counter(p for p, _ in cases)
    for probe, k in sorted(count.items()):
        print(f"{probe:34s} {k:3d} cases  {ABOUT[probe]}")
    print(f"\n{len(cases)} cases, {_calls(cases, 1)} model calls. English and Russian (--lang).")
    return 0


# ─────────────────────────── command line ───────────────────────────

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="llm-probes", description="Compare a language model case by case before and after "
                                 "a change such as fine-tuning, quantisation or a new version.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="compare two shipped runs; needs no key and calls no model")
    p.set_defaults(run=demo)

    p = sub.add_parser("check", help="measure a model on the standard set")
    p.add_argument("--base-url", default="", help="OpenAI-compatible endpoint, for example http://localhost:8080/v1")
    p.add_argument("--model", default="", help="model name at the endpoint (default: the first one it lists)")
    p.add_argument("--out", default="", help="directory for this run; the same command continues an interrupted run")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable with the key (default: %(default)s; "
                                                                   "a local server needs none)")
    p.add_argument("--lang", choices=("en", "ru"), default="en", help="language of the cases (default: %(default)s)")
    p.add_argument("--n", type=int, default=1, help="repeats of every case (default: %(default)s)")
    p.add_argument("--jobs", type=int, default=4, help="probes run at the same time (default: %(default)s)")
    p.add_argument("--probes", default="", help="only these probes, comma-separated")
    p.add_argument("--name", default="", help="name of the model in the reports")
    p.add_argument("--reasoning", choices=("default", "on", "off"), default="default", help="force reasoning on or off")
    p.add_argument("--tool-choice", choices=("required", "auto"), default="required",
                   help="required makes the model answer in the requested structure; auto also tests whether it does so "
                        "on its own (default: %(default)s)")
    p.add_argument("--max-tokens", type=int, default=0, help="upper limit of one answer; set it for a slow local server, where "
                                                             "a broken model may never stop (2048 is enough without reasoning)")
    p.add_argument("--extra-body", default="", help="JSON object added to every request")
    p.add_argument("--kind", choices=("openai", "gemini"), default="openai", help="API type (default: %(default)s)")
    p.add_argument("--dry-run", action="store_true", help="print the number of calls and stop")
    p.set_defaults(run=check)

    p = sub.add_parser("compare", help="compare two runs case by case", epilog="With --gate the exit code is 0 if the losses "
                       "are within noise, 1 if there are more, 3 if the runs do not allow a conclusion.")
    p.add_argument("base", help="run directory of the model before the change")
    p.add_argument("cand", metavar="candidate", help="the same for the model after the change")
    p.add_argument("--control", default="", help="a second run of the unchanged base: it measures the noise")
    p.add_argument("--md", default="", help="write the report to this file")
    p.add_argument("--json", default="", help="write all cases and the verdict to this file")
    p.add_argument("--ignore-settings", action="store_true", help="judge the losses even if the runs used different settings: "
                                                                  "for the case when the setting is the change you test")
    p.add_argument("--gate", action="store_true", help="exit with a code for CI")
    p.set_defaults(run=compare)

    p = sub.add_parser("show", help="read the requests and answers of failed cases")
    p.add_argument("run_dir", metavar="run", help="run directory")
    p.add_argument("--base", default="", help="run of the model before the change: show only the lost cases, "
                                              "with both answers")
    p.add_argument("--probe", default="", help="only this probe")
    p.add_argument("--case", default="", help="this case, solved or not")
    p.add_argument("--all", action="store_true", help="solved cases too")
    p.add_argument("--full", action="store_true", help="do not shorten long texts")
    p.set_defaults(run=show)

    p = sub.add_parser("list", help="the probes of the standard set")
    p.set_defaults(run=list_)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.command == "check" and min(a.n, a.jobs) < 1:
        ap.error("--n and --jobs start at 1")
    try:
        return a.run(a)
    except BrokenPipeError:                 # llm-probes … | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"llm-probes: {sf.error(str(exc))}", file=sys.stderr)
        return 2
