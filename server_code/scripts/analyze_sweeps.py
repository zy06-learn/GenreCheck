"""L / T / F sweep analysis with AUROC, BAcc and cost (CPU only).

  PYTHONPATH=src envs/main/bin/python scripts/analyze_sweeps.py

L: results/sweeps_20261026/L/L<pct>:<base>, 5 datasets x 300 parents. T: .../T/T<size>:<base>, 3 datasets x 100 parents
(Haiku T was run on 5 x 300; it is cut to the same parents as the local T runs). F: top-F evidence windows by BM25
(aux unit_bm25), max over the F windows, derived offline from each T run's per-window scores.
Quality is summary level as in analyze_e1.py / analyze_bacc.py (complete parents + AggreFact, macro over datasets):
whole = track A; min / mean = track S scores aggregated per summary. BAcc "cv" = per-dataset threshold fitted on the
other half (folds by source document), "nat" = natural cut-off (0.5, or 0 for the log-odds Qwen judge).
Cost: measured seconds per summary (batch time / items), Haiku USD per 1K summaries, tokens read (T/F),
weights-only TFLOPs = 2 * N * tokens read (attention excluded).
Writes results/sweeps_20261026/analysis/{L_bacc,T_bacc,F_bacc,T_native}.csv.
"""
import collections
import csv
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_bacc import GOLD, complete, no_fact, parents, read_jsonl, three  # noqa: E402

ROOT, E1 = "results/sweeps_20261026", "results/e1_20261021"
OUT = f"{ROOT}/analysis"
N_PARAMS = {"summac": 1208e6, "alignscore": 302e6, "factcg": 302e6, "minicheck": 308.3e6, "hhem": 84.9e6, "qwen": 6918.5e6}
NATIVE = {"summac-zs-vitc-doc": "summac-conv-vitc", "alignscore-large-nli": "alignscore-large"}  # T base -> E1 config
FS = [1, 2, 4, 8, 16, None]


def nparams(base):
    return next((v for k, v in N_PARAMS.items() if k in base), None)


def ok_pid(p):
    return p in parents and (parents[p]["dataset"] == "AggreFact" or p in complete)


def sec_by_item(d):
    out = {}
    for c in read_jsonl(os.path.join(d, "cost.jsonl")):
        if c.get("batch_status") == "error" or not c["attempted_count"]:
            continue
        for i in c["sample_ids"]:
            out[i] = c["batch_elapsed_s"] / c["attempted_count"]
    return out


def load(d):
    return read_jsonl(os.path.join(d, "scores.jsonl"))


def metrics(sc, pids, nat):
    """sc {pid: score or None}; macro over datasets of AUROC / BAcc (nat, cv)."""
    per, res = {}, collections.defaultdict(list)
    for ds in sorted({parents[p]["dataset"] for p in pids}):
        x = [(GOLD.get(parents[p]["gold"]), sc[p], parents[p]["source_group_id"]) for p in pids
             if parents[p]["dataset"] == ds and sc.get(p) is not None]
        x = [v for v in x if v[0] in (0, 1)]
        if len({v[0] for v in x}) < 2:
            continue
        y, s, g = zip(*x)
        b = three(list(y), list(s), list(g), nat)
        per[ds] = roc_auc_score(y, s)
        res["auroc"].append(per[ds])
        res["bacc_nat"].append(b[0])
        res["bacc_cv"].append(b[1])
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["n_ds"], out["fail"] = len(per), float(np.mean([sc.get(p) is None for p in pids]))
    out["per_ds"] = per
    return out


def agg_S(rows):
    grp = collections.defaultdict(list)
    for r in rows:
        if r["id"] not in no_fact:
            grp[r["parent_id"]].append(r["score"])
    mn = {p: (min(v) if None not in v else None) for p, v in grp.items()}
    me = {p: (sum(v) / len(v) if None not in v else None) for p, v in grp.items()}
    return mn, me


def evaluate(dirA, dirS, pids, nat, pid_filter=True):
    """Quality + cost of one config on the parent ids pids (None = every usable A parent)."""
    A, S = load(dirA), load(dirS)
    if pids is None:
        pids = [r["id"] for r in A if ok_pid(r["id"])]
    pidset = set(pids)
    mn, me = agg_S(S)
    both = [p for p in pids if p in mn]
    out = dict(n=len(pids))
    for name, sc, ps in [("A", {r["id"]: r["score"] for r in A}, pids), ("min", mn, both), ("mean", me, both)]:
        m = metrics(sc, ps, nat)
        out.update({f"{name}_{k}": v for k, v in m.items() if k != "per_ds"})
        out[f"{name}_per_ds"] = m["per_ds"]
    secA, secS = sec_by_item(dirA), sec_by_item(dirS)
    sA = [secA[p] for p in pids if p in secA]
    ss = collections.defaultdict(float)
    for r in S:
        if r["parent_id"] in pidset and r["id"] not in no_fact and r["id"] in secS:
            ss[r["parent_id"]] += secS[r["id"]]
    out["sec_A"] = float(np.mean(sA)) if sA else None
    out["sec_S"] = float(np.mean([ss[p] for p in pids if p in ss])) if ss else None
    out["usd_A"] = 1000 * float(np.mean([r["aux"].get("usd", 0.0) for r in A if r["id"] in pidset]))
    us = collections.defaultdict(float)
    for r in S:
        if r["parent_id"] in pidset and r["id"] not in no_fact:
            us[r["parent_id"]] += r["aux"].get("usd", 0.0)
    out["usd_S"] = 1000 * float(np.mean([us[p] for p in pids if p in us])) if us else None
    return out, A, S


def tokens_read(rows, pidset, F=None):
    """Per parent: sum over its rows of the tokens fed to the model (top-F windows + claim for each)."""
    tot = collections.defaultdict(float)
    for r in rows:
        if r["parent_id"] not in pidset or r["id"] in no_fact:
            continue
        a = r["aux"]
        if "unit_tokens" not in a:
            continue
        idx = sorted(range(len(a["unit_tokens"])), key=lambda i: -a["unit_bm25"][i])[:F or None]
        tot[r["parent_id"]] += sum(a["unit_tokens"][i] + a.get("claim_tokens", 0) for i in idx)
    return tot


def f_scores(rows, F):
    """Row score = max over the F windows with the highest BM25; None if any selected window failed."""
    out = []
    for r in rows:
        a = r["aux"]
        idx = sorted(range(len(a["unit_scores"])), key=lambda i: -a["unit_bm25"][i])[:F or None]
        v = [a["unit_scores"][i] for i in idx]
        out.append({**r, "score": (max(v) if v and None not in v else None)})
    return out


def fmt(v, p=3):
    return "-" if v is None else f"{v:.{p}f}"


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r if not k.endswith("per_ds")))
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows([{k: v for k, v in r.items() if not k.endswith("per_ds")} for r in rows])


def run_L():
    bases = ["summac-conv-vitc", "alignscore-large", "factcg-official", "minicheck-ft5", "hhem-2.1-open",
             "llm-qwen3.5-9b-direct", "judge-qwen3.5-9b-whole"]
    rows = []
    print("\n== L (depth) ==")
    print(f"{'verifier':24s} {'L%':>4s} {'layers':>8s} | {'A:AUC':>6s} {'BAcc':>6s} {'nat':>6s} | {'S-mean:AUC':>10s} {'BAcc':>6s} | {'S-min BAcc':>10s} | {'s/sum A':>7s} {'s/sum S':>7s} {'mass':>6s}")
    for b in bases:
        for pct in (100, 88, 75, 62, 50):
            d = f"{ROOT}/L/L{pct}:{b}"
            if not (os.path.exists(f"{d}/A/meta.json") and os.path.exists(f"{d}/S/meta.json")):
                continue
            nat = 0.0 if "direct" in b else 0.5
            e, A, S = evaluate(f"{d}/A", f"{d}/S", None, nat)
            lk = A[0]["aux"].get("layers_kept", {})
            kept = "/".join(f"{k}" for k, n in lk.values())
            tot = "/".join(f"{n}" for k, n in lk.values())
            mass = [r["aux"].get("label_mass") for r in A if r["aux"].get("label_mass") is not None]
            row = dict(verifier=b, pct=pct, layers=f"{kept} of {tot}", rel_layers=float(np.mean([k / n for k, n in lk.values()])),
                       label_mass=float(np.mean(mass)) if mass else None, **{k: v for k, v in e.items()})
            rows.append(row)
            print(f"{b:24s} {pct:4d} {kept + '/' + tot:>8s} | {fmt(e['A_auroc']):>6s} {fmt(e['A_bacc_cv']):>6s} {fmt(e['A_bacc_nat']):>6s} | "
                  f"{fmt(e['mean_auroc']):>10s} {fmt(e['mean_bacc_cv']):>6s} | {fmt(e['min_bacc_cv']):>10s} | {fmt(e['sec_A'],2):>7s} {fmt(e['sec_S'],2):>7s} {fmt(row['label_mass'],4):>6s}")
    write("L_bacc", rows)
    return rows


def run_T(sub="T", suffix=""):
    """sub = T (RAGTruth/UniSumEval/TofuEval) or T_long (AggreFact/DiverseSumm). T_long holds local backbones only;
    its Haiku runs are the 5 x 300 ones in T/, cut to the T_long parents. Outputs T<suffix>_bacc / F<suffix>_bacc."""
    tdir = f"{ROOT}/{sub}"
    done = lambda d, c: os.path.exists(f"{d}/{c}/A/meta.json") and os.path.exists(f"{d}/{c}/S/meta.json")
    cfgs = sorted(c for c in os.listdir(tdir) if done(tdir, c))
    hdir = f"{ROOT}/T"
    if sub != "T":
        cfgs += sorted(c for c in os.listdir(hdir) if "haiku" in c and done(hdir, c))
    where = lambda c: hdir if "haiku" in c else tdir
    local = [c for c in cfgs if "haiku" not in c]
    tp = [r["id"] for r in load(f"{tdir}/T128:minicheck-ft5/A") if ok_pid(r["id"])]
    for c in cfgs:  # every run covers the same parents
        assert {r["id"] for r in load(f"{where(c)}/{c}/A")} >= set(tp), c
    pidset = set(tp)
    print(f"\n== T (window size), {len(tp)} parents, datasets {sorted({parents[p]['dataset'] for p in tp})} ==")
    print(f"{'base':26s} {'T':>6s} | {'A:AUC':>6s} {'BAcc':>6s} | {'S-mean:AUC':>10s} {'BAcc':>6s} | {'S-min BAcc':>10s} | {'s/sum A':>7s} {'s/sum S':>7s} {'tokA':>7s} {'tokS':>8s} {'TF_A':>6s} {'TF_S':>7s} {'$k A':>6s} {'$k S':>6s}")
    rows, fr = [], []
    bases = sorted({c.split(":", 1)[1] for c in cfgs})
    for b in bases:
        nat = 0.5
        ref = NATIVE.get(b, b.replace("-whole", "") if b.startswith("judge-qwen") else b)
        refs = {"judge-qwen3.5-9b-whole": "judge-qwen3.5-9b-whole", "judge-claude-haiku-5.5-whole": "judge-claude-haiku-5.5-whole"}
        ref = refs.get(b, ref)
        if os.path.exists(f"{E1}/{ref}/A/scores.jsonl"):
            e, _, _ = evaluate(f"{E1}/{ref}/A", f"{E1}/{ref}/S", tp, nat)
            rows.append(dict(base=b, T="native(E1:" + ref + ")", **e))
            print(f"{b:26s} {'native':>6s} | {fmt(e['A_auroc']):>6s} {fmt(e['A_bacc_cv']):>6s} | {fmt(e['mean_auroc']):>10s} {fmt(e['mean_bacc_cv']):>6s} | {fmt(e['min_bacc_cv']):>10s} | {fmt(e['sec_A'],2):>7s} {fmt(e['sec_S'],2):>7s} {'':>7s} {'':>8s} {'':>6s} {'':>7s} {fmt(e['usd_A'],2):>6s} {fmt(e['usd_S'],2):>6s}")
        for c in sorted((c for c in cfgs if c.endswith(":" + b)), key=lambda c: int(c.split(":")[0][1:])):
            t = int(c.split(":")[0][1:])
            e, A, S = evaluate(f"{where(c)}/{c}/A", f"{where(c)}/{c}/S", tp, nat)
            tA, tS = tokens_read(A, pidset), tokens_read(S, pidset)
            ta, ts = float(np.mean([tA[p] for p in tp])), float(np.mean([tS[p] for p in tp if p in tS]))
            n = nparams(b)
            tfa, tfs = (2 * n * ta / 1e12, 2 * n * ts / 1e12) if n else (None, None)
            rows.append(dict(base=b, T=t, tok_A=ta, tok_S=ts, tflops_A=tfa, tflops_S=tfs, **e))
            print(f"{b:26s} {t:6d} | {fmt(e['A_auroc']):>6s} {fmt(e['A_bacc_cv']):>6s} | {fmt(e['mean_auroc']):>10s} {fmt(e['mean_bacc_cv']):>6s} | {fmt(e['min_bacc_cv']):>10s} | "
                  f"{fmt(e['sec_A'],2):>7s} {fmt(e['sec_S'],2):>7s} {ta:7.0f} {ts:8.0f} {fmt(tfa,2):>6s} {fmt(tfs,1):>7s} {fmt(e['usd_A'],2):>6s} {fmt(e['usd_S'],2):>6s}")
            # F: top-F windows by BM25, derived offline
            for F in FS:
                fa = {r["id"]: r["score"] for r in f_scores(A, F)}
                mn, me = agg_S(f_scores(S, F))
                both = [p for p in tp if p in mn]
                ma, mm, mi = metrics(fa, tp, nat), metrics(me, both, nat), metrics(mn, both, nat)
                tfA, tfS = tokens_read(A, pidset, F), tokens_read(S, pidset, F)
                fr.append(dict(base=b, T=t, F=F or "all", n_windows_A=float(np.mean([len(r["aux"]["unit_scores"]) for r in A if r["id"] in pidset])),
                               A_auroc=ma["auroc"], A_bacc_cv=ma["bacc_cv"], mean_auroc=mm["auroc"], mean_bacc_cv=mm["bacc_cv"], min_bacc_cv=mi["bacc_cv"],
                               tok_A=float(np.mean([tfA[p] for p in tp])), tok_S=float(np.mean([tfS[p] for p in tp if p in tfS]))))
    write(f"T{suffix}_bacc", rows)
    write(f"F{suffix}_bacc", fr)
    return rows, fr


if __name__ == "__main__":
    run_L()
    run_T()
    if os.path.exists(f"{ROOT}/.T_LONG_DONE"):
        run_T("T_long", "_long")
