"""The llm-probes command: a full run of the set on an HTTP stub, resume, comparison, answers."""
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_KEY = "sk-secret-value"


def _fill(schema, number=2):
    if "enum" in schema:
        return schema["enum"][0]
    if schema.get("type") == "object":
        return {k: _fill(v, number) for k, v in schema.get("properties", {}).items()}
    if schema.get("type") == "array":
        return [_fill(schema.get("items", {}), number)]
    return {"integer": number, "number": number, "boolean": True}.get(schema.get("type"), "ambiguous")


@pytest.fixture()
def server():
    """A model that fills in any schema. status is a failure code returned from request number `after`
    on.
    """
    state = {"calls": 0, "status": 0, "after": 0, "delay": 0, "number": 2, "keys": set(), "limits": set(), "finish": "stop",
             "pad": 0, "text": False, "right": lambda body: None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"object": "list", "data": [{"id": "stub-1", "object": "model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["calls"] += 1
            time.sleep(state["delay"])
            state["limits"].add(body.get("max_tokens") or body.get("max_completion_tokens"))
            state["keys"].add(self.headers.get("authorization"))
            if state["status"] and state["calls"] > state["after"]:
                return self._send(state["status"], {"error": {
                    "message": "x" * state["pad"] + f" Incorrect key: {self.headers.get('authorization')} {json.dumps(body.get('gateway'))}"}})
            message = {"role": "assistant", "content": "OK"}
            if body.get("tools") and not (state["text"] and body.get("tool_choice") in (None, "auto")):
                f = body["tools"][0]["function"]
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "1", "type": "function",
                    "function": {"name": f["name"], "arguments": json.dumps(
                        state["right"](body) or _fill(f["parameters"], state["number"]))}}]}
            self._send(200, {"id": "1", "model": body["model"], "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                             "choices": [{"index": 0, "message": message, "finish_reason": state["finish"]}]})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}/v1"
    yield state
    srv.shutdown()


def _cli(*args, cwd=None, key=_KEY):
    env = {**os.environ, "OPENAI_API_KEY": key, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    env.pop("LLM_PROBES_UI", None)
    return subprocess.run([sys.executable, str(_ROOT / "llm-probes"), *map(str, args)], cwd=cwd or _ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


def _cyrillic(text):
    return [line for line in text.splitlines() if any("\u0400" <= c <= "\u04ff" for c in line)]


@pytest.mark.parametrize("lang", ["en", "ru"])
def test_full_set_runs_and_a_run_equals_itself(server, tmp_path, lang):
    out = tmp_path / "base"
    planned = _cli("check", "--dry-run", "--lang", lang).stdout
    p = _cli("check", "--base-url", server["url"], "--out", out, "--lang", lang, "--jobs", 3, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert f"{server['calls'] - 1} model calls" in planned  # one call is the connection check
    assert "of 193 cases." in p.stdout and "stub-1" in p.stdout and not _cyrillic(p.stdout.split("## Not solved")[0])
    assert server["keys"] == {f"Bearer {_KEY}"}
    assert not [f for f in out.rglob("*") if f.is_file() and _KEY in f.read_text(encoding="utf-8")]  # the key is not stored
    again = _cli("check", "--base-url", server["url"], "--out", out, "--lang", lang, "--jobs", 3)
    calls = server["calls"]
    assert again.returncode == 0 and server["calls"] == calls  # everything is already measured
    calls = [json.loads(ln) for f in (out / "calls").iterdir() for ln in f.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 220 and all("case" in c and "answer" in c for c in calls)
    same = _cli("compare", out, out, "--control", out, "--gate", "--json", tmp_path / "c.json")
    got = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert same.returncode == 0 and got["verdict"] == "noise" and not got["counts"]["lost"] and not got["gaps"], same.stdout
    assert got["counts"]["kept"] == got["solved_by_base"] > 0


def test_interrupted_run_continues(server, tmp_path):
    args = ("check", "--base-url", server["url"], "--model", "m", "--out", tmp_path / "r", "--jobs", 1,
            "--probes", "robust_intent_classify,halluc_evidence_provenance")
    server.update(status=402, after=14)  # the connection check and 13 cases of the first probe
    p = _cli(*args)
    assert p.returncode == 1 and "robust_intent_classify: done" in p.stdout, p.stdout + p.stderr
    assert "calls got no answer (HTTP 402" in p.stdout and "Not measured: halluc_evidence_provenance" in p.stderr
    assert "4 planned cases are not measured" in p.stdout
    gate = _cli("compare", tmp_path / "r", tmp_path / "r", "--control", tmp_path / "r", "--gate")
    assert gate.returncode == 3 and "incomplete" in gate.stdout
    server.update(status=0, calls=0)
    p = _cli(*args)
    assert p.returncode == 0 and server["calls"] == 5 and "1 probes are already done" in p.stdout, p.stdout + p.stderr
    other = _cli(*args, "--n", 2)
    assert other.returncode == 2 and "holds a different run" in other.stderr


@pytest.mark.skipif(not hasattr(os, "getppid"), reason="нет getppid")
def test_killed_command_stops_calling_the_model(server, tmp_path):
    server["delay"] = 0.3
    p = subprocess.Popen([sys.executable, str(_ROOT / "llm-probes"), "check", "--base-url", server["url"], "--model", "m",
                          "--out", str(tmp_path / "r"), "--jobs", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         env={**os.environ, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
    deadline = time.time() + 30
    while server["calls"] < 3 and time.time() < deadline:
        time.sleep(0.05)
    p.kill()
    p.wait()
    time.sleep(2)
    calls = server["calls"]
    time.sleep(1.5)
    assert 3 <= calls == server["calls"]


def test_output_limit_holds_when_an_answer_is_cut(server, tmp_path):
    server["finish"] = "length"
    _cli("check", "--base-url", server["url"], "--model", "m", "--out", tmp_path / "r", "--max-tokens", 300,
         "--probes", "lang_instruction_following")
    assert server["limits"] and max(server["limits"]) <= 300
    assert server["calls"] < 60  # 16 cases: a truncated answer is not repeated forever


def test_two_servers_on_one_host_do_not_share_a_run(server, tmp_path):
    args = ("check", "--model", "m", "--out", tmp_path / "r", "--probes", "halluc_evidence_provenance", "--base-url")
    assert _cli(*args, server["url"]).returncode == 0 and server["calls"] == 5
    other = _cli(*args, "http://127.0.0.1:9/v1")  # another port is another model
    assert other.returncode == 2 and "holds a different run" in other.stderr
    assert _cli(*args, server["url"] + "/").returncode == 0 and server["calls"] == 5


@pytest.mark.parametrize("after, pad", [(0, 0), (1, 0), (1, 60)])  # 60: the probe cuts the message in the middle of the key
def test_secrets_are_neither_printed_nor_saved(server, tmp_path, after, pad):
    server.update(status=401, after=after, pad=pad)
    body = {"gateway": {"api_key": "gw-secret-1", "headers": {"Authorization": "Bearer gw-secret-2"}, "tier": "gold"}}
    url = server["url"].replace("http://", "http://user:url-secret@") + "?token=query-secret&region=eu"
    p = _cli("check", "--base-url", url, "--model", "m", "--out", tmp_path / "r", "--extra-body", json.dumps(body),
             "--probes", "semantics_entity_disambiguation,halluc_evidence_provenance")
    assert p.returncode, p.stdout
    saved = "".join(f.read_text(encoding="utf-8") for f in (tmp_path / "r").rglob("*") if f.is_file())
    for text in (p.stdout + p.stderr, saved):
        assert "secret" not in text and "sk-" not in text and "gw-" not in text, text
    if after:
        assert "<redacted>" in saved.split('"error"', 1)[1]
    plan = json.loads((tmp_path / "r" / "plan.json").read_text(encoding="utf-8"))["model"]
    assert plan["extra_body"]["gateway"] == {"api_key": "<redacted>", "headers": {"Authorization": "<redacted>"}, "tier": "gold"}
    assert plan["endpoint"] == server["url"] + "?token=<redacted>&region=eu"


@pytest.mark.parametrize("key", ["k9x", "7Z", "qwe45"])
@pytest.mark.parametrize("after", [0, 1])
def test_short_and_numeric_secrets_are_hidden_too(server, tmp_path, key, after):
    server.update(status=401, after=after)
    body = {"max_tokens": 512, "gateway": {"auth_tokens": 71829304, "tokens": [60718293], "maxOutputTokens": 64, "budget_tokens": 32, "token": 90817263, "password": 4417, "access_keys": ["ak-one", 5566778], "use_auth": True}}
    p = _cli("check", "--base-url", server["url"], "--model", "m", "--out", tmp_path / "r", "--extra-body", json.dumps(body),
             "--probes", "halluc_evidence_provenance", key=key)
    assert p.returncode, p.stdout
    saved = {f.name: f.read_text(encoding="utf-8") for f in (tmp_path / "r").rglob("*") if f.is_file()}
    for text in (p.stdout + p.stderr, *saved.values()):
        assert not [s for s in (key, "71829304", "60718293", "90817263", "4417", "ak-one", "5566778") if s in text], text
    assert json.loads(saved["plan.json"])["model"]["extra_body"] == {"max_tokens": 512, "gateway": {
        "auth_tokens": "<redacted>", "tokens": ["<redacted>"], "maxOutputTokens": 64, "budget_tokens": 32,
        "token": "<redacted>", "password": "<redacted>", "access_keys": ["<redacted>", "<redacted>"], "use_auth": True}}


def test_gate_needs_something_to_lose(server, tmp_path):
    """0 of 4 for the baseline and 0 of 4 for the candidate is a missing measurement, not preserved
    quality.
    """
    out = tmp_path / "r"
    _cli("check", "--base-url", server["url"], "--model", "m", "--out", out, "--probes", "halluc_evidence_provenance")
    for control in ((), ("--control", out)):
        p = _cli("compare", out, out, "--gate", *control)
        assert p.returncode == 3 and "nothing to lose" in p.stdout and "within noise" not in p.stdout


_SOURCES = {"timeout": ("30 seconds", "Spec-v3"), "How many days": ("14 days", "Section-5"),
            "OWNER": ("FinanceAdmin", "Roles-Owner"), "financial statements": ("Accounting staff", "Policy-Doc")}


def _evidence(body):
    user = body["messages"][-1]["content"]
    return next(({"answer": a, "evidence_id": e} for word, (a, e) in _SOURCES.items() if word in user), None)


def test_different_settings_are_not_a_lost_skill(server, tmp_path):
    """The same model under tool_choice=auto answers in text instead of calling the function."""
    server.update(text=True, right=_evidence)
    probes = ("--probes", "halluc_evidence_provenance,semantics_entity_disambiguation")
    for choice in ("required", "auto"):
        _cli("check", "--base-url", server["url"], "--model", "m", "--out", tmp_path / choice, "--tool-choice", choice, *probes)
    pair = ("compare", tmp_path / "required", tmp_path / "auto", "--gate", "--json", tmp_path / "c.json")
    p = _cli(*pair)
    got = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert p.returncode == 3 and "different or unrecorded settings" in p.stdout and "nothing to lose" not in p.stdout, p.stdout
    assert got["verdict"] == "settings" and "tool_choice" in got["different_settings"][0]
    lost = [c for c in got["cases"] if c["state"] == "lost"]
    assert lost and all(c["format_failure"] for c in lost) and {c["probe"] for c in lost} == set(probes[1].split(","))
    assert not any("format" not in ln for ln in p.stdout.split("## Lost")[1].splitlines() if ln.startswith(("| halluc", "| sem")))
    p = _cli(*pair, "--ignore-settings")
    assert p.returncode == 1 and "Different settings" not in p.stdout
    report = (tmp_path / "auto" / "report.md").read_text(encoding="utf-8")
    assert "| halluc_evidence_provenance | P2_citation_must_exist | 0.00 | format: malformed" in report


def test_run_without_a_plan_allows_no_conclusion(server, tmp_path):
    """The same case, but the plan of one side is lost: the settings are unknown, so there must be no
    alarm.
    """
    server.update(text=True, right=_evidence)
    for choice in ("required", "auto"):
        _cli("check", "--base-url", server["url"], "--model", "m", "--out", tmp_path / choice, "--tool-choice", choice, "--lang", "ru",
             "--probes", "halluc_evidence_provenance,semantics_entity_disambiguation")
    for lost in ("auto", "required"):
        plan = (tmp_path / lost / "plan.json").rename(tmp_path / "plan.json")
        p = _cli("compare", tmp_path / "required", tmp_path / "auto", "--gate")
        assert p.returncode == 3 and "settings are not recorded" in p.stdout and "More losses" not in p.stdout, p.stdout
        plan.rename(tmp_path / lost / "plan.json")


def test_unrecorded_setting_counts_as_different(server, tmp_path):
    args = ("check", "--base-url", server["url"], "--model", "m", "--probes", "semantics_entity_disambiguation", "--out")
    _cli(*args, tmp_path / "a")
    _cli(*args, tmp_path / "b")
    path = tmp_path / "a" / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    del plan["model"]["max_tokens"]
    path.write_text(json.dumps(plan), encoding="utf-8")
    p = _cli("compare", tmp_path / "a", tmp_path / "b", "--gate")
    assert p.returncode == 3 and "max_tokens" in p.stdout and "not recorded" in p.stdout


def test_dead_endpoint_costs_one_call(server, tmp_path):
    server.update(status=401)
    p = _cli("check", "--base-url", server["url"], "--model", "m", "--out", tmp_path / "r")
    assert p.returncode == 2 and "does not answer" in p.stderr and server["calls"] == 1


def test_show_prints_the_answers_of_failed_cases(server, tmp_path):
    out = tmp_path / "r"
    _cli("check", "--base-url", server["url"], "--model", "m", "--out", out, "--probes", "tools_grounded_honest_fail")
    failed = _cli("show", out).stdout
    assert "single_candidate_clean (not solved" in failed and "two_candidates_explicit" not in failed
    assert "── ANSWER" in failed and "2 calls shown" in failed
    assert _cli("show", out, "--case", "two_candidates_explicit").stdout.count("(solved)") == 2
    assert "6 calls shown" in _cli("show", out, "--all").stdout


def test_show_with_a_base_prints_lost_cases_and_both_answers(server, tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    args = ("--base-url", server["url"], "--model", "m", "--probes", "tools_grounded_honest_fail")
    _cli("check", *args, "--out", good)
    server["number"] = 1  # "ambiguous, one candidate" is no longer an honest refusal
    _cli("check", *args, "--out", bad)
    report = _cli("compare", good, bad).stdout
    assert "**lost 2**" in report and f"show {bad} --base {good}" in report
    shown = _cli("show", bad, "--base", good).stdout
    assert "4 calls shown" in shown and "single_candidate_clean" not in shown  # the baseline did not solve it either
    assert '"candidates_count": 2' in shown.split("── BASE ANSWER")[-1].split("── ANSWER")[0]
    assert '"candidates_count": 1' in shown.split("── ANSWER")[-1]


def test_demo_and_lists_work_offline():
    p = _cli("demo")
    assert p.returncode == 0 and "**lost 25** (13 of them by answer format" in p.stdout and "More losses than noise explains" in p.stdout
    said = re.search(r"Noise alone would lose ([\d.]+)–([\d.]+)[^;]+;", p.stdout)
    quoted = " ".join(ln.lstrip("> ") for ln in (_ROOT / "README.md").read_text(encoding="utf-8").splitlines() if ln.startswith("> "))
    assert said[0] in quoted and p.stdout.splitlines()[4].split(";")[0][:60] in quoted
    assert not _cyrillic(p.stdout) and "show examples/gemma4-e2b-q3 --base examples/gemma4-e2b-q4" in p.stdout
    lost = _cli("show", "examples/gemma4-e2b-q3", "--base", "examples/gemma4-e2b-q4", "--probe", "retrieval_needle").stdout
    assert "16 calls shown" in lost and lost.count("malformed_no_number") == 12
    assert "193 cases, 220 model calls" in _cli("list").stdout


@pytest.mark.parametrize("args, said", [
    (("compare", "nowhere", "examples/gemma4-e2b-q4"), "no such"), (("check", "--base-url", "http://x/v1"), "--out"),
    (("check", "--probes", "nope", "--dry-run"), "unknown probes: nope"),
    (("check", "--base-url", "http://x/v1", "--out", "o", "--api-key-env", "NO_SUCH_KEY"), "NO_SUCH_KEY is empty"),
    (("show", "scripts"), "no saved answers")])
def test_mistakes_are_explained_in_one_line(args, said):
    p = _cli(*args)
    assert p.returncode == 2 and said in p.stderr and "Traceback" not in p.stderr
