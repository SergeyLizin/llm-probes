# Contributing

Issues and pull requests are welcome, in English or Russian. Code comments are in English.

## Set up

```bash
python3 -m venv env && source env/bin/activate
pip install -r requirements.txt pytest
pytest                      # no network and no keys
```

## Report a wrong verdict

The most useful report is an answer that was scored wrongly. Find it with `./llm-probes show RUN --probe PROBE --case CASE`
and paste the question, the answer and what the verdict should be. Please remove anything private first.

## Change how answers are scored

- Add the answer to the tests of the probe, together with a similar answer that must get the opposite verdict.
- If the change can alter the score of answers that are already stored, raise the protocol version of the probe
  (`PROTOCOL` in `scripts/probe_*.py` and `core/protocol.py`). Runs of different versions are never compared.
- Do not add a model as a judge. A score must be a pure function of the answer.

## Add a case

A good case has one correct answer that code can check, and a known way to get it wrong. Write down that wrong way in the
tests. Keep the English and Russian cases in the same order: `tests/test_lang_en_probes.py` checks it.

## Add a language or a probe

- English cases live in the `I18N` dictionary at the end of a probe. It replaces module globals, so scoring stays shared.
- A new probe is a file `scripts/probe_<group>_<name>.py` with `probe_model` and `_summarize`, described in
  `docs/probes.md`. To join the standard set it must print one line per case and be listed in `PROBES` in
  `core/checkpoint_set.py` and in `ABOUT` in `scripts/probes_cli.py`.

## Runs and keys

Never commit keys: `.env` is ignored by git. Runs made by `./llm-probes check` keep full requests and answers, so check them
before you share them.
