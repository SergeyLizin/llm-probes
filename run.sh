#!/usr/bin/env bash
# Runs one probe against the models of the catalogue.
#
# Loads the keys from .env (in the repository root, ignored by git), sets PYTHONPATH, adds
# --models-config models.json unless --models-config or --kind is given, runs the probe, keeps the
# log and writes the run record.
#
#   ./run.sh scripts/probe_semantics_semantic_conflict.py --n 3
#   ./run.sh scripts/probe_structured_output_cardinality.py --n 3 --models "haiku"
#   ./run.sh scripts/probe_latency_wallclock.py --kind openai --model ... \
#       --base-url-env OPENROUTER_BASE_URL --api-key-env OPENROUTER_API_KEY
#
# Models without a key in .env are skipped with a [WARN ...] line.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$REPO_DIR/.env"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "run.sh: $ENV_FILE not found: put the keys of the providers there" >&2
  exit 1
fi

# Load .env and export everything it sets.
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# Alibaba MaaS: .env has QWEN_*, the catalogue reads QWEN36FLASH_*.
if [[ -n "${QWEN_BASE_URL:-}" && -z "${QWEN36FLASH_BASE_URL:-}" ]]; then
  export QWEN36FLASH_BASE_URL="$QWEN_BASE_URL"
fi
if [[ -n "${QWEN_API_KEY:-}" && -z "${QWEN36FLASH_API_KEY:-}" ]]; then
  export QWEN36FLASH_API_KEY="$QWEN_API_KEY"
fi

export PYTHONPATH="$REPO_DIR/scripts:$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
# Unbuffered stdout: otherwise the log is written only when the process ends.
export PYTHONUNBUFFERED=1

if [[ $# -eq 0 ]]; then
  echo "run.sh: name a probe, for example: ./run.sh scripts/probe_latency_wallclock.py --n 3" >&2
  exit 1
fi

args=("$@")
has_model_source=0
for a in "${args[@]}"; do
  case "$a" in
    --models-config|--models-config=*|--kind|--kind=*) has_model_source=1; break ;;
  esac
done
if [[ "$has_model_source" -eq 0 ]]; then
  args+=(--models-config "$REPO_DIR/models.json")
fi

# Text log for people, outside git: logs/<probe>-<timestamp>.log
mkdir -p "$REPO_DIR/logs"
probe_name="$(basename "${1%.py}")"
probe_key="${probe_name#probe_}"
log_file="$REPO_DIR/logs/${probe_name}-$(date +%Y%m%d-%H%M%S).log"
echo "run.sh: log -> $log_file" >&2
# A failed probe must not stop the wrapper: the record of the models that did start is still written.
# The exit code of the probe is kept and returned at the end.
set +e
python3 "${args[@]}" 2>&1 | tee "$log_file"
st=("${PIPESTATUS[@]}")   # in one step: the next command overwrites the array
set -e
rc=${st[0]}
if [[ "${st[1]}" -ne 0 ]]; then
  # The probe may have finished, but the log is incomplete, and so is the record made from it.
  # This is not a success.
  echo "run.sh: [ERROR] the log is incomplete (tee rc=${st[1]})" >&2
  [[ "$rc" -ne 0 ]] || rc=${st[1]}
fi

# -- Run record in the JSON store --
# runs/store/<model>/<probe>/<YYYY-MM-DDTHH-MM-SS>.json: raw data, one file per run and model.
# argv is passed as an array after "--": joined into one string, a value of --extra-body with spaces
# would be masked only in part. The available data are written whatever the exit code. Priority of the
# exit code: the probe, then tee, then the record.
rec=0
PYTHONPATH="$REPO_DIR" python3 "$REPO_DIR/core/record_run.py" \
  --probe "$probe_key" --log "$log_file" -- "${@:2}" >&2 || rec=$?
if [[ "$rec" -ne 0 ]]; then
  echo "run.sh: [ERROR] could not write the JSON record of the run (rc=$rec)" >&2
  [[ "$rc" -ne 0 ]] || rc=$rec
fi
exit "$rc"
