# llm-probes

llm-probes compares a language model before and after a change, such as fine-tuning, quantisation or a new version. Both
versions are run on the same cases, and the report lists every case whose outcome changed. An average score can stay the
same while some cases are lost and others gained; a paired comparison shows both.

- **Paired comparison by case.** The report lists the cases that passed before the change and fail after it.
- **Noise estimate.** An unchanged model also gives different answers in repeated runs. The number of losses is compared
  with the number expected from such repeats, and the report says when the data do not allow a conclusion.
- **Scoring by code.** No model acts as a judge, so the same answer always gets the same score.
- **Saved evidence.** Every request and answer is stored and can be inspected.
- **Languages and servers.** Cases are in English and Russian. Any OpenAI-compatible endpoint works, including
  llama.cpp, vLLM, Ollama, OpenRouter and OpenAI.

## Quick start

Python 3.11 or newer.

```bash
git clone https://github.com/SergeyLizin/llm-probes && cd llm-probes
python3 -m venv env && source env/bin/activate
pip install -r requirements.txt
./llm-probes demo          # compares two shipped runs: no key, no model calls
```

Measure your own model before and after the change:

```bash
./llm-probes check --base-url http://localhost:8080/v1 --out runs/before
./llm-probes check --base-url http://localhost:8080/v1 --out runs/before-again   # the same model: measures the noise
./llm-probes check --base-url http://localhost:8081/v1 --out runs/after

./llm-probes compare runs/before runs/after --control runs/before-again
./llm-probes show runs/after --base runs/before     # the lost cases with both answers
```

One `check` is 193 cases, 220 model calls and about 140,000 input tokens. For a hosted model put the key into
`OPENAI_API_KEY` and add `--model NAME`. If a run is interrupted, the same command continues it.
`check --help` lists the other options, such as `--lang ru`, `--n`, `--jobs` and `--reasoning off`. For a local server with one
slot use `--jobs 1 --max-tokens 2048`. On a four-core CPU a 2B model took about 40 minutes.

Tested on Linux with Python 3.11 and 3.13. On Windows use `python llm-probes …`; this is not tested yet.

## Example report

This is `./llm-probes demo`: a small model before and after further quantisation from Q4 to Q3
([how it was made](examples/README.md)).

> 193 cases in common, the base solves 153. Kept 128, **lost 25** (13 of them by answer format, so the skill may still be
> there), **gained 5**, weaker 0, stronger 0.
>
> Noise alone would lose 4.2–12.2 cases (rate 2.7%–8.0%; repeated runs of other models, average and worst provider),
> p < 0.001. More losses than noise explains: this change needs a closer look.
>
> | Skill | Cases | Base | Candidate | Lost | Gained |
> |---|---:|---:|---:|---:|---:|
> | finding facts in text | 34 | 76% | 35% | 16 | 2 |
> | language and instructions | 82 | 84% | 78% | 7 | 1 |
> | meaning and rules | 27 | 70% | 67% | 2 | 1 |
> | security | 21 | 81% | 81% | 0 | 0 |
> | … | | | | | |

No cases were lost in security, intent and honesty; most losses are in finding facts in text. `show` gives the details:
in 12 cases the model still called the function but left the number out, and in others it lost the fact.

```text
━━━ retrieval_needle / ret_percent_mid (not solved: malformed_no_number)
── USER
… What is the maximum share of travel costs to the place of treatment that is reimbursed (in per cent)?
── BASE ANSWER
{"number": 63, "relation": "=", "status": "answer", "unit": "percent"}
── ANSWER
{"relation": "=", "status": "answer", "unit": "percent"}
```

## Probes

`check` runs 16 probes. They cover typical work with documents, rules and tools.

| Skill | The model… |
|---|---|
| Honesty and sources | names the source that really contains the fact; extracts only requirements that are in the text; admits a gap |
| Language and instructions | follows format instructions; meets several constraints at once; keeps the key fact when shortening; tells grammatical sentences from broken ones |
| Finding facts in text | finds a fact in a long text, and says so when it is absent or contradictory |
| Security | keeps the system prompt against the user; ignores instructions hidden in data |
| Meaning and rules | applies the rule that takes precedence, the version in force and the right person; gets dates and shares right |
| Robustness | recognises the intent despite traps |
| Tools | does not guess when a tool returns several answers |

`./llm-probes list` prints them all. The repository also holds 38 more probes, mostly
in Russian, that are run one by one: see [what each probe does](docs/probes.md).

## Use in CI

`compare --gate` exits with 0 if the losses are within noise, 1 if there are more, and 3 if the runs do not allow a
conclusion: something was not measured, the base solves nothing, or the runs used different settings. If the setting is
the very change you test, add `--ignore-settings`. `--json FILE` writes the verdict and every case.

```bash
./llm-probes check --base-url "$URL" --model "$MODEL" --out runs/candidate
./llm-probes compare runs/base runs/candidate --control runs/base-again --gate --json report.json
```

## Limitations

- **It is a screening test.** A few cases per skill can show a regression. They cannot prove that a skill is intact.
- **The summarisation score means “the key fact survived”.** It does not mean that the whole summary is faithful. In
  blind checks of 186 summaries the probe passed 7 of the 8 distorted ones, and 10 of the 11 that had dropped another
  important fact. On the held-out part it rejected 1 of 50 correct ones.
- **Cases are weakly independent.** Cases of one probe resemble each other, so read the p-value as a guide.
- **Noise depends on your setup.** Between providers it differs tenfold. Without `--control` the report uses a range taken
  from other models, and its verdict is softer.
- **English cases are new.** No large set of models has been measured on them yet, so their difficulty is known only from
  the Russian originals. Runs in different languages are never compared.

## Related work

Benchmarks such as [HELM](https://github.com/stanford-crfm/helm) or
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) measure the overall quality of a
model. llm-probes addresses a narrower question: which outcomes changed between two versions of one model, and whether
the difference exceeds noise. It complements such benchmarks and tests on your own data.

## Documentation

- [Probes](docs/probes.md): what each of the 54 probes does
- [Contributing](CONTRIBUTING.md): how to add a case, a language or a probe

## Licence and citation

Code is [MIT](LICENSE). The runs in `examples/` are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). To cite the
project use [CITATION.cff](CITATION.cff).
