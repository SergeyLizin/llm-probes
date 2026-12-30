# Example runs

Two runs of the standard set in English, made with `./llm-probes check` on a CPU with llama.cpp (temperature 0, reasoning
off, 29 December 2026). `./llm-probes demo` compares them.

| Directory | Model |
|---|---|
| `gemma4-e2b-q4` | Gemma 4 E2B instruct, quantisation-aware Q4 (`unsloth/gemma-4-E2B-it-qat-GGUF`, UD-Q4_K_XL) |
| `gemma4-e2b-q3` | the same file requantised to Q3_K_M with `llama-quantize --allow-requantize` |

The second file is a deliberately strong change: it was made from the Q4 weights, not from the full ones, so it says nothing
about a properly made Q3.
Both runs used the same settings, including the limit of 2048 tokens per answer. The verdicts were recomputed from the saved
answers whenever the scoring became stricter.

`calls/` holds every request and answer, `plan.json` the settings, `report.md` the profile of the model.
