# RQ1 final (2026-12-11)

Final analysis: scripts/analyze_rq1_v17_20261211.py = analyze_rq1_v13 base + v14..v17 append blocks
(scripts/v14_append_20261211.py ... v17_append_20261211.py). Run:
  envs/main/bin/python -u scripts/analyze_rq1_v17_20261211.py results/rq1_natural_20261203 results/rq1_natural_20261203/analysis_v17

Final outputs: analysis_v17/ (every earlier output is byte-identical to analysis_v13..v16c).
Used by Benchmark Results section 1 (RQ1, natural distribution):
  - overall metrics, configs, latency           -> v13 outputs
  - genres vs all genres (values, shift, slope) -> nat_values.csv, nat_summary.csv (v15)
  - rankings per genre                          -> nat_summary.csv (v15)
  - efficiency: frontier + gap                  -> frontier_natural.csv (v17)
Used by section 2 (RQ2, equal length): lm_values.csv, lm_summary.csv (v14) and the v13 equal-length outputs.
Dropped: compute return (v16: compute_return_natural.csv, compute_return_values.csv) - not in the docs.
Plot/table scripts: local repo scripts/rq1_final_20261211/.
