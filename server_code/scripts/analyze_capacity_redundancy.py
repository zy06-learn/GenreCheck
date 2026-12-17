"""Capacity vs redundancy (CPU only) from E1 logs: per method and mode, R, FLOPs and quality.

  PYTHONPATH=src envs/main/bin/python scripts/analyze_capacity_redundancy.py results/e1_20261021

N  = matmul parameters each token passes through (meta-device counts, docs/E1_VERIFIER_FORMULAS_ZH.md).
R  = tokens the model processed (real, not padded) / cl100k tokens of (source + summary). Tokenizers differ
     from cl100k by ~10-30%, so R is approximate across methods but exact in its ratios between modes.
FLOPs per timed batch (encoders) = 2*N*P + 4*L*d*(P/E)*P (+ method extras), with P = padded tokens and
E = model examples of the batch (Sum T^2 approximated by E * (P/E)^2), split evenly over the batch's items.
API judge: no FLOPs; R from the API's own input-token counts, cost in USD.
Quality: summary-level AUROC per dataset (complete parents + AggreFact), macro over datasets, for whole
summary (A), and sentence mode (S) aggregated by min and mean. dQ = mean - whole.
Writes <run>/analysis/capacity_redundancy{,_per_dataset}.csv.
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from svb.common import TRACKS, summary_only_sentences

RUN = sys.argv[1]
GOLD = {"Supported": 1, "Unsupported": 0}
# N (per token), L, d, and extra FLOPs per padded token (DeBERTa relative attention; T5 cross-attention K/V)
ARCH = {
    "summac-conv-vitc": dict(N=1208e6, L=24, d=2048, extra_tok=0.0, extra_ex=0.0),
    "alignscore-large": dict(N=302e6, L=24, d=1024, extra_tok=0.0, extra_ex=0.0),
    "factcg-official": dict(N=302e6, L=24, d=1024, extra_tok=4 * 24 * 1024 * 512, extra_ex=0.0),
    "minicheck-ft5": dict(N=308.3e6, L=24, d=1024, extra_tok=4 * 24 * 1024 ** 2, extra_ex=2 * (408.9e6 + 32.9e6)),
    "hhem-2.1-open": dict(N=84.9e6, L=12, d=768, extra_tok=0.0, extra_ex=0.0),
    # Qwen3.5-9B judge: counters see every prefill and decode forward of model.model; the output head runs once
    # per forward per sequence (= model examples). Attention (8 full layers) is <1% here and left out (L=0).
    "judge-qwen3.5-9b-whole": dict(N=6918.5e6, L=0, d=4096, extra_tok=0.0, extra_ex=2 * 1017.1e6),
}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


parents = {g["id"]: g for g in read_jsonl(TRACKS / "indexes/summary_gold_and_strata.jsonl")}
targets = {g["id"]: g for g in read_jsonl(TRACKS / "indexes/sentence_gold_and_strata.jsonl")}
by_parent = collections.defaultdict(list)
for t in targets.values():
    by_parent[t["parent_id"]].append(t)
complete = {p for p, ts in by_parent.items() if all(t["status"] in ("eligible", "non_factual") for t in ts)}
skip = {t["id"] for t in targets.values() if t["status"] == "non_factual"}
skip |= {r["id"] for r in summary_only_sentences() if not re.search(r"\w", r["summary"])}
size = {p: int(g["D_tokens"]) + int(g["S_tokens"]) for p, g in parents.items()}


def done(cfg, mode):
    return os.path.exists(os.path.join(RUN, cfg, mode, "meta.json"))


def per_item(cfg, mode):
    """{id: (score, parent_id, real_tokens, flops, usd, api_in_tokens)}"""
    d = os.path.join(RUN, cfg, mode)
    rows = {r["id"]: r for r in read_jsonl(os.path.join(d, "scores.jsonl"))}
    real, flops = collections.defaultdict(float), collections.defaultdict(float)
    a = ARCH.get(cfg)
    for c in read_jsonl(os.path.join(d, "cost.jsonl")):
        if c.get("batch_status") == "error" or not c["attempted_count"]:
            continue
        k = c["counters"] or {}
        tok, pad, ex = k.get("model_input_tokens") or 0, k.get("padded_model_input_tokens") or 0, k.get("model_examples") or 0
        f = 0.0
        if a and ex:
            f = 2 * a["N"] * pad + 4 * a["L"] * a["d"] * (pad / ex) * pad + a["extra_tok"] * pad + a["extra_ex"] * ex
        n = c["attempted_count"]
        for i in c["sample_ids"]:
            real[i] += tok / n
            flops[i] += f / n
    out = {}
    for i, r in rows.items():
        aux = r.get("aux", {})
        out[i] = (r["score"], r.get("parent_id") or i, real[i], flops[i], aux.get("usd", 0.0), aux.get("input_tokens"))
    return out


def summaries(cfg):
    """{agg: {parent: (score, real_tokens, flops, usd, api_in)}}"""
    A = per_item(cfg, "A")
    res = {"whole": {p: (s, t, f, u, ai) for p, (s, _, t, f, u, ai) in A.items()}}
    grp = collections.defaultdict(list)
    for i, v in per_item(cfg, "S").items():
        if i not in skip:
            grp[v[1]].append(v)
    mn, me = {}, {}
    for p, vs in grp.items():
        sc = [v[0] for v in vs]
        tot = (sum(v[2] for v in vs), sum(v[3] for v in vs), sum(v[4] for v in vs),
               sum(v[5] or 0 for v in vs) if all(v[5] is not None for v in vs) else None)
        ok = None not in sc
        mn[p] = (min(sc) if ok else None, *tot)
        me[p] = (sum(sc) / len(sc) if ok else None, *tot)
    res["min"], res["mean"] = mn, me
    return res


def auroc(ps, sc):
    pts = [(GOLD.get(parents[p]["gold"]), sc[p][0]) for p in ps if sc[p][0] is not None]
    pts = [(y, s) for y, s in pts if y in (0, 1)]
    if len({y for y, _ in pts}) < 2:
        return None
    return roc_auc_score([y for y, _ in pts], [s for _, s in pts])


def main():
    cfgs = [c for c in sorted(os.listdir(RUN)) if done(c, "A") and done(c, "S")]
    rows, per_ds = [], []
    for cfg in cfgs:
        res = summaries(cfg)
        common = [p for p in res["whole"] if p in res["mean"] and p in parents
                  and (parents[p]["dataset"] == "AggreFact" or p in complete)]
        dss = sorted({parents[p]["dataset"] for p in common})
        stat = {}
        for agg in ("whole", "min", "mean"):
            sc = res[agg]
            aus = {ds: auroc([p for p in common if parents[p]["dataset"] == ds], sc) for ds in dss}
            stat[agg] = dict(
                macro=float(np.mean([v for v in aus.values() if v is not None])), per_ds=aus,
                R=float(np.mean([sc[p][1] / size[p] for p in common])),
                tflops=float(np.mean([sc[p][2] for p in common])) / 1e12,
                usd_1k=1000 * float(np.mean([sc[p][3] for p in common])),
                api_R=(float(np.mean([sc[p][4] / res["whole"][p][4] for p in common
                                      if sc[p][4] and res["whole"][p][4]])) if agg != "whole" else 1.0))
        w, m = stat["whole"], stat["mean"]
        dflops = m["tflops"] - w["tflops"]
        rows.append(dict(config=cfg, N_M=ARCH[cfg]["N"] / 1e6 if cfg in ARCH else None,
                         R_whole=w["R"], R_sent=m["R"], api_R_sent_over_whole=m["api_R"] if cfg not in ARCH else None,
                         tflops_whole=w["tflops"], tflops_sent=m["tflops"],
                         usd_1k_whole=w["usd_1k"], usd_1k_sent=m["usd_1k"],
                         auroc_whole=w["macro"], auroc_min=stat["min"]["macro"], auroc_mean=m["macro"],
                         dQ_mean_minus_whole=m["macro"] - w["macro"],
                         dQ_per_extra_tflop=((m["macro"] - w["macro"]) / dflops) if dflops > 0 else None,
                         n_summaries=len(common)))
        for ds in dss:
            per_ds.append(dict(config=cfg, dataset=ds, auroc_whole=w["per_ds"][ds], auroc_min=stat["min"]["per_ds"][ds],
                               auroc_mean=m["per_ds"][ds],
                               dQ=(m["per_ds"][ds] - w["per_ds"][ds]) if None not in (m["per_ds"][ds], w["per_ds"][ds]) else None))
    os.makedirs(os.path.join(RUN, "analysis"), exist_ok=True)
    for name, rs in [("capacity_redundancy", rows), ("capacity_redundancy_per_dataset", per_ds)]:
        with open(os.path.join(RUN, "analysis", f"{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    fmt = lambda v, p=3: "-" if v is None else f"{v:.{p}f}"
    print(f"{'config':30s} {'N(M)':>6s} {'R_w':>5s} {'R_s':>5s} {'TF_w':>6s} {'TF_s':>6s} {'$1k_w':>6s} {'$1k_s':>6s} "
          f"{'Q_w':>6s} {'Q_min':>6s} {'Q_mean':>6s} {'dQ':>6s}")
    for r in rows:
        print(f"{r['config']:30s} {fmt(r['N_M'],0):>6s} {fmt(r['R_whole'],1):>5s} {fmt(r['R_sent'],1):>5s} "
              f"{fmt(r['tflops_whole'],2):>6s} {fmt(r['tflops_sent'],2):>6s} {fmt(r['usd_1k_whole'],2):>6s} "
              f"{fmt(r['usd_1k_sent'],2):>6s} {fmt(r['auroc_whole']):>6s} {fmt(r['auroc_min']):>6s} "
              f"{fmt(r['auroc_mean']):>6s} {fmt(r['dQ_mean_minus_whole']):>6s}"
              + (f"  (API input tokens: sentence/whole = {r['api_R_sent_over_whole']:.2f}x)" if r["api_R_sent_over_whole"] else ""))
    print("\nper dataset dQ (mean - whole):")
    dss = sorted({r["dataset"] for r in per_ds})
    print(f"{'config':30s} " + " ".join(f"{d[:10]:>10s}" for d in dss))
    for cfg in cfgs:
        x = {r["dataset"]: r["dQ"] for r in per_ds if r["config"] == cfg}
        print(f"{cfg:30s} " + " ".join(f"{fmt(x.get(d)):>10s}" for d in dss))


if __name__ == "__main__":
    main()
