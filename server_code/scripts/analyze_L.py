"""Depth sweep (L) analysis, CPU only:  PYTHONPATH=src envs/main/bin/python scripts/analyze_L.py
Reads results/sweeps_20261026/L/L<pct>:<base>/{A,S}, same 300 parents x 5 datasets as E1's subset.
Quality: A = whole-summary AUROC macro over datasets (complete parents + AggreFact); S = sentence-level AUROC
(eligible targets) macro over datasets, and summary-level AUROC of the sentence scores aggregated by mean.
Cost: relative backbone FLOPs = kept / total layers (weights and attention both scale with depth; heads negligible);
latency = mean measured s per summary on this subset (batches that errored dropped); failure rate = unscored share.
Sanity: L100 must reproduce E1's scores on the same ids.
Writes results/sweeps_20261026/analysis/L_*.csv."""
import collections, csv, json, os, re
import numpy as np
from sklearn.metrics import roc_auc_score
from svb.common import TRACKS, summary_only_sentences

ROOT = "results/sweeps_20261026/L"; E1 = "results/e1_20261021"; OUT = "results/sweeps_20261026/analysis"
GOLD = {"Supported": 1, "Unsupported": 0}
rj = lambda p: [json.loads(l) for l in open(p)]
parents = {g["id"]: g for g in rj(TRACKS / "indexes/summary_gold_and_strata.jsonl")}
targets = {g["id"]: g for g in rj(TRACKS / "indexes/sentence_gold_and_strata.jsonl")}
byp = collections.defaultdict(list)
for t in targets.values(): byp[t["parent_id"]].append(t)
complete = {p for p, ts in byp.items() if all(t["status"] in ("eligible", "non_factual") for t in ts)}
skip = {t["id"] for t in targets.values() if t["status"] == "non_factual"}
skip |= {r["id"] for r in summary_only_sentences() if not re.search(r"\w", r["summary"])}

def auroc(y, s):
    p = [(a, b) for a, b in zip(y, s) if a in (0, 1) and b is not None]
    return roc_auc_score(*zip(*p)) if len({a for a, _ in p}) == 2 else None

def per_summary_seconds(d):
    sec = {}
    for c in rj(os.path.join(d, "cost.jsonl")):
        if c.get("batch_status") == "error" or not c["attempted_count"]: continue
        for i in c["sample_ids"]: sec[i] = c["batch_elapsed_s"] / c["attempted_count"]
    return sec

def evaluate(cfg):
    out = {}
    dA, dS = f"{ROOT}/{cfg}/A", f"{ROOT}/{cfg}/S"
    if not (os.path.exists(dA + "/meta.json") and os.path.exists(dS + "/meta.json")): return None
    A = {r["id"]: r for r in rj(dA + "/scores.jsonl")}; S = rj(dS + "/scores.jsonl")
    secA, secS = per_summary_seconds(dA), per_summary_seconds(dS)
    pids = [p for p in A if p in parents and (parents[p]["dataset"] == "AggreFact" or p in complete)]
    dss = sorted({parents[p]["dataset"] for p in pids})
    perA = {ds: auroc([GOLD.get(parents[p]["gold"]) for p in pids if parents[p]["dataset"] == ds],
                      [A[p]["score"] for p in pids if parents[p]["dataset"] == ds]) for ds in dss}
    elig = [r for r in S if r["id"] in targets and targets[r["id"]]["status"] == "eligible"]
    perS = {ds: auroc([GOLD[targets[r["id"]]["gold"]] for r in elig if r["dataset"] == ds], [r["score"] for r in elig if r["dataset"] == ds])
            for ds in sorted({r["dataset"] for r in elig})}
    grp = collections.defaultdict(list)
    for r in S:
        if r["id"] not in skip: grp[r["parent_id"]].append(r)
    agg = {p: (None if any(x["score"] is None for x in rs) else float(np.mean([x["score"] for x in rs]))) for p, rs in grp.items()}
    perM = {ds: auroc([GOLD.get(parents[p]["gold"]) for p in pids if parents[p]["dataset"] == ds and p in agg],
                      [agg[p] for p in pids if parents[p]["dataset"] == ds and p in agg]) for ds in dss}
    mean = lambda d: float(np.mean([v for v in d.values() if v is not None])) if any(v is not None for v in d.values()) else None
    lk = next(iter(A.values()))["aux"].get("layers_kept", {})
    frac = float(np.mean([k / n for k, n in lk.values()])) if lk else None
    sentsec = collections.defaultdict(float)
    for r in S:
        if r["id"] in secS: sentsec[r["parent_id"]] += secS[r["id"]]
    return dict(A=mean(perA), S_sent=mean(perS), S_mean=mean(perM), perA=perA, frac=frac,
                sec_A=float(np.mean([secA[p] for p in pids if p in secA])), sec_S=float(np.mean([sentsec[p] for p in pids if p in sentsec])),
                fail_A=float(np.mean([A[p]["score"] is None for p in pids])), fail_S=float(np.mean([r["score"] is None for r in S])), n=len(pids))

def e1_check(base):
    f = f"{ROOT}/L100:{base}/A/scores.jsonl"
    if not (os.path.exists(f) and os.path.exists(f"{E1}/{base}/A/scores.jsonl")): return None
    e1 = {r["id"]: r["score"] for r in rj(f"{E1}/{base}/A/scores.jsonl")}
    d = [abs(r["score"] - e1[r["id"]]) for r in rj(f) if r["score"] is not None and e1.get(r["id"]) is not None]
    return (max(d), float(np.mean(d))) if d else None

def main():
    os.makedirs(OUT, exist_ok=True)
    bases = ["summac-conv-vitc", "alignscore-large", "factcg-official", "minicheck-ft5", "hhem-2.1-open", "llm-qwen3.5-9b-direct", "judge-qwen3.5-9b-whole"]
    rows, ds_rows = [], []
    print(f"{'verifier':24s} {'L%':>4s} {'layers':>6s} {'A-AUROC':>8s} {'retain':>7s} {'sentAUC':>8s} {'S-mean':>7s} {'s/summ A':>9s} {'speedup':>8s} {'s/summ S':>9s} {'fail A':>7s} {'fail S':>7s}")
    for b in bases:
        ref = None
        for pct in (100, 88, 75, 62, 50):
            e = evaluate(f"L{pct}:{b}")
            if not e: continue
            if pct == 100: ref = e
            ret = e["A"] / ref["A"] if ref and e["A"] and ref["A"] else None
            spd = ref["sec_A"] / e["sec_A"] if ref else None
            rows.append(dict(verifier=b, pct=pct, rel_flops=e["frac"], auroc_A=e["A"], retain=ret, auroc_sent=e["S_sent"], auroc_S_mean=e["S_mean"],
                             sec_per_summary_A=e["sec_A"], speedup_A=spd, sec_per_summary_S=e["sec_S"], fail_A=e["fail_A"], fail_S=e["fail_S"], n=e["n"]))
            for ds, v in e["perA"].items(): ds_rows.append(dict(verifier=b, pct=pct, dataset=ds, auroc_A=v))
            f = lambda v, p=3: "-" if v is None else f"{v:.{p}f}"
            print(f"{b:24s} {pct:4d} {f(e['frac'],2):>6s} {f(e['A']):>8s} {f(ret,2):>7s} {f(e['S_sent']):>8s} {f(e['S_mean']):>7s} {f(e['sec_A'],3):>9s} {f(spd,2):>8s} {f(e['sec_S'],3):>9s} {f(e['fail_A'],3):>7s} {f(e['fail_S'],3):>7s}")
        chk = e1_check(b)
        if chk: print(f"   sanity: L100 vs E1 scores on same ids: max|diff|={chk[0]:.2e} mean|diff|={chk[1]:.2e}")
    for name, rs in [("L_main", rows), ("L_per_dataset", ds_rows)]:
        with open(f"{OUT}/{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rs[0])); w.writeheader(); w.writerows(rs)
    print("\nper-dataset whole-summary AUROC by depth:")
    dss = sorted({r["dataset"] for r in ds_rows})
    print(f"{'verifier':24s} {'L%':>4s} " + " ".join(f"{d[:10]:>10s}" for d in dss))
    for b in bases:
        for pct in (100, 88, 75, 62, 50):
            x = {r["dataset"]: r["auroc_A"] for r in ds_rows if r["verifier"] == b and r["pct"] == pct}
            if x: print(f"{b:24s} {pct:4d} " + " ".join(f"{x[d]:10.3f}" if x.get(d) is not None else f"{'-':>10s}" for d in dss))
main()
