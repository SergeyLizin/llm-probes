"""Secrets in the arguments of run.sh are masked in full, including an --extra-body with spaces. The
real run.sh is run in a temporary copy with a dummy probe.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_PROBE = '''
import sys
print("=" * 78)
print("МОДЕЛЬ: fake-model (fake)")
print("=" * 78)
print("--- Сводка fake-model (fake) ---")
print("  OVERALL  fake = 1.00")
'''


def _copy(tmp_path, probe):
    """A temporary copy of the repository with a dummy probe → (directory, environment, store)."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "core").mkdir()
    shutil.copy(_ROOT / "run.sh", root / "run.sh")
    for f in (_ROOT / "core").glob("*.py"):
        shutil.copy(f, root / "core" / f.name)
    shutil.copy(_ROOT / "models.json", root / "models.json")
    shutil.copy(_ROOT / "scripts" / "model_cli.py", root / "scripts" / "model_cli.py")
    (root / ".env").write_text("")
    (root / "scripts" / "probe_fake.py").write_text(probe)
    store = tmp_path / "store"
    # run.sh calls python3: the same interpreter as the tests use (llm_mesh).
    env = dict(os.environ, RR_STORE=str(store),
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    return root, env, store


def test_secrets_in_argv_are_redacted_end_to_end(tmp_path):
    root, env, store = _copy(tmp_path, _PROBE)
    subprocess.run(
        ["./run.sh", "scripts/probe_fake.py", "--n", "0",
         "--api-key", "DUMMY_API", "--token=DUMMY_TOK",
         "--extra-body", '{"access_token": "DUMMY_JSON"}',
         "--extra-body={\"k\": \"DUMMY_EQ\"}"],
        cwd=root, env=env, capture_output=True, text=True, check=True)
    files = list(store.rglob("*.json"))
    assert files, "запись не создана"
    blob = "".join(f.read_text() for f in files)
    for secret in ("DUMMY_API", "DUMMY_TOK", "DUMMY_JSON", "DUMMY_EQ"):
        assert secret not in blob, secret
    argv = json.loads(files[0].read_text())["argv"]
    assert argv[:4] == ["--n", "0", "--api-key", "<redacted>"]
    assert "--extra-body" in argv and argv[argv.index("--extra-body") + 1] == "<redacted>"


@pytest.mark.parametrize("code", [0, 7])
def test_started_models_are_recorded_when_the_probe_crashes(tmp_path, code):
    """The probe crashed after two banners: both models are recorded as incomplete, and the probe's
    exit code is returned.
    """
    labels = ["fake-a (x)", "fake-b (x)"]
    probe = "import sys\n" + "".join(f'print("МОДЕЛЬ: {x}")\n' for x in labels) + f"sys.exit({code})\n"
    root, env, store = _copy(tmp_path, probe)
    r = subprocess.run(["./run.sh", "scripts/probe_fake.py", "--n", "1"], cwd=root, env=env,
                       capture_output=True, text=True)
    assert r.returncode == code
    routes = [x for f in store.rglob("*.json") for x in json.loads(f.read_text())["routes"]]
    assert {x["label"] for x in routes} == set(labels) and all(x["incomplete"] for x in routes)


_TWO = ("import sys\n"
        'for m in ("kimi-k3-ron (silicon)", "deepseek-v4-flash-ron (silicon)"):\n'
        '    print(f"МОДЕЛЬ: {m}\\n--- Сводка {m} ---\\n  overall=1.00", flush=True)\n')
# tee that saved one line and returned an error (the disk is full).
_TEE = '#!/bin/bash\nIFS= read -r l\nprintf "%s\\n" "$l" > "$1"\nprintf "%s\\n" "$l"\ncat\nexit 3\n'


def _broken_tee(root, env):
    d = root / "bin"
    d.mkdir()
    (d / "tee").write_text(_TEE)
    (d / "tee").chmod(0o755)
    return dict(env, PATH=f"{d}{os.pathsep}{env['PATH']}")


@pytest.mark.parametrize("probe_rc,want", [(0, 3), (7, 7)])
def test_lost_log_is_not_success(tmp_path, probe_rc, want):
    """The log is written in part: what is available is saved, the code is non-zero, the probe's code
    has priority.
    """
    root, env, store = _copy(tmp_path, _TWO + f"sys.exit({probe_rc})\n")
    r = subprocess.run(["./run.sh", "scripts/probe_fake.py"], cwd=root,
                       env=_broken_tee(root, env), capture_output=True, text=True)
    assert r.returncode == want, r.stderr
    routes = [x for f in store.rglob("*.json") for x in json.loads(f.read_text())["routes"]]
    assert len(routes) == 1 and routes[0]["incomplete"]


def test_failed_json_is_not_success(tmp_path):
    """The store is not available (a file instead of a directory): the probe succeeds, the wrapper does
    not.
    """
    root, env, store = _copy(tmp_path, _TWO)
    store.write_text("")
    r = subprocess.run(["./run.sh", "scripts/probe_fake.py"], cwd=root, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "could not write the JSON" in r.stderr
