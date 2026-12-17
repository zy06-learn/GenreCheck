"""One line per smoke-tested config: failures, score spread, per-bin seconds, peak memory, source coverage.

Smoke sets have ~3 items per bin, so these numbers only check that each config runs sensibly; they are not
results. Usage: python3 scripts/summarize_smoke.py results/smoke_20261006 [dev]
"""
import json
import statistics
import sys
from pathlib import Path

root, split = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "dev")
print(f"{'config':28} {'n':>3} {'fail':>4} {'distinct':>8} {'min':>6} {'max':>6} {'load_s':>6} {'total_s':>8} "
      f"{'>8K_s/it':>8} {'peakGB':>6} {'params_M':>8} {'read_min':>8}")
for d in sorted(root.glob(f"*/{split}")):
    if not (d / "meta.json").exists():
        continue
    meta = json.loads((d / "meta.json").read_text())
    rows = [json.loads(l) for l in open(d / "scores.jsonl")]
    cost = [json.loads(l) for l in open(d / "cost.jsonl")]
    s = [r["score"] for r in rows if r["score"] is not None]
    peak = max((c["memory_end"] or {}).get("gpu_peak_alloc_bytes", 0) for c in cost) / 2 ** 30
    long = [c for c in cost if c["batch_id"] == ">8K"]
    reads = [r["aux"].get("coverage", {}).get("source_read_frac") for r in rows]
    reads = [x for x in reads if x is not None]
    print(f"{d.parent.name:28} {len(rows):>3} {meta['n_failed']:>4} {len(set(round(x, 6) for x in s)):>8} "
          f"{min(s) if s else float('nan'):>6.3f} {max(s) if s else float('nan'):>6.3f} {meta['load_s']:>6.1f} "
          f"{sum(c['batch_elapsed_s'] for c in cost):>8.2f} "
          f"{(long[0]['amortized_s_per_attempt'] if long else float('nan')):>8.2f} {peak:>6.2f} "
          f"{meta['unique_parameters'] / 1e6:>8.1f} {(min(reads) if reads else float('nan')):>8.2f}")
