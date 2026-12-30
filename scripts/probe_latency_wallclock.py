"""latency: wall-clock time of ONE simple structured task for every model.

The call is taken from `probe_structured_output_cardinality.py` with `N=15`, which is light enough
not to hit recall limits, so the metric mostly reflects the time per call.

Metrics: avg_latency_s, p50/min/max, HTTP and network failure rate. Defaults: N=3, temp=0.
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import time

from probe_runner import (  # noqa: E402
    add_probe_args,
    iter_ready_models,
    open_client,
    print_model_banner,
    print_summary_banner,
)
from probe_structured_output_cardinality import (  # noqa: E402
    GENERATOR_VERSION,
    _call, _gen_sentences, _recall,
)

N_ATOMS = 15

async def probe_model(make_client, label: str, n: int) -> dict:
    print_model_banner(label)
    print(f"  generator_version={GENERATOR_VERSION}")  # also for a run interrupted before its summary
    sentences = _gen_sentences(N_ATOMS)
    latencies: list[float] = []
    errors = 0
    recalls: list[float] = []
    async with open_client(make_client) as client:
        for i in range(n):
            t0 = time.monotonic()
            try:
                got = await _call(client, sentences, max_tokens=16384)
                dt = time.monotonic() - t0
                recall, _hit, _n = _recall(N_ATOMS, got)
                latencies.append(dt)
                recalls.append(recall)
                print(f"  rep{i} → {dt:.2f}s  recall={recall:.2f}")
            except Exception as exc:
                dt = time.monotonic() - t0
                errors += 1
                print(f"  rep{i} → {dt:.2f}s  ERROR {type(exc).__name__}: {str(exc)[:100]}")
    return {"label": label, "latencies": latencies, "errors": errors, "recalls": recalls}

def _summarize(r: dict, n: int) -> None:
    if not r:
        return
    lat = r["latencies"]
    if not lat:
        print(f"  {r['label']:34s} ВСЕ {r['errors']}/{n} вызовов упали, latency не измерена")
        return
    avg = statistics.mean(lat)
    p50 = statistics.median(lat)
    avg_recall = statistics.mean(r["recalls"]) if r["recalls"] else float("nan")
    print(f"  {r['label']:34s} avg={avg:.2f}s  p50={p50:.2f}s  min={min(lat):.2f}s  max={max(lat):.2f}s  "
          f"errors={r['errors']}/{n}  avg_recall={avg_recall:.2f}  "
          f"generator_version={GENERATOR_VERSION}")

async def main() -> None:
    ap = argparse.ArgumentParser()
    add_probe_args(ap, n_default=3)
    args = ap.parse_args()

    results = []
    for cfg, make_client in iter_ready_models(args):
        results.append(await probe_model(make_client, cfg["label"], args.n))

    print_summary_banner(f"latency (N={args.n}, N_ATOMS={N_ATOMS})")
    for r in results:
        # One summary per model, with this word in the header: core/record_run.py recognizes a
        # block only by it and takes summary_lines only from there.
        print(f"\n--- Сводка {r['label']} ---")
        _summarize(r, args.n)

if __name__ == "__main__":
    asyncio.run(main())
