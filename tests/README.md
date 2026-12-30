# Tests

They check the code around the models: no network, no keys, no model calls.

```bash
pip install -r requirements.txt pytest
pytest
```

- `test_probes_cli.py`: the `llm-probes` command from start to finish against a stub server.
- `test_compare_models.py`: the comparison of two models and the short set of cases.
- `test_scorer_strategies.py`: a wrong way to answer gets no high score, a right answer in other words does.
- `test_infra_errors_not_scored.py`, `test_delivery_and_resume.py`: a failed call is never counted as a wrong
  answer, and an interrupted run continues where it stopped.
- `test_run_sh_argv_redaction.py`: keys do not get into logs and records.
- `test_lang_en_probes.py`: the English cases match the Russian ones.
