"""Ladder pilot analysis: per verifier x level quality (AUROC, BAcc) and cost (seconds, forward examples, tokens,
padded tokens, analytic FLOPs), rank changes between levels, and the Lm1 (evidence-only) reference.

FLOPs per watched module = 2 * matmul_params * padded_tokens + 4 * layers * d_attn * padded_sq_tokens
(+ lm_head and attention over the KV cache for generated tokens). Padded counts are what the GPU computes.
Constants are per-token matmul parameters (embeddings excluded); see VERIFIER_METHODS_COMPARISON_ZH.md section 3.
"""
import json
import math
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/ladder_20261103"
DATA = ROOT / "data/ladder_20261103"
LEVELS = ["Lm1", "L0", "L0+1", "L0+2", "L0+4", "L1", "L2", "L3", "L4", "L5", "ORIG"]
# Compared set (2026-11-06): HHEM, InFusE and the two generative verifiers (HalluGuard, FaithLens) are dropped.
CONFIGS = ["summac-conv-vitc", "alignscore-large", "minicheck-ft5", "factcg-official", "wecheck",
           "llm-qwen3.5-9b-direct"]
SHORT = {"summac-conv-vitc": "SummaC", "infuse": "InFusE", "alignscore-large": "AlignScore",
         "minicheck-ft5": "MiniCheck", "factcg-official": "FactCG", "wecheck": "WeCheck", "hhem-2.1-open": "HHEM",
         "llm-qwen3.5-9b-direct": "Qwen3.5-9B", "halluguard-4b": "HalluGuard", "faithlens-8b": "FaithLens"}
# module -> (matmul params per token, layers with quadratic attention, attention width, lm_head params per generated token)
MODULE = {"summac_nli": (1.208e9, 24, 2048, 0), "infuse_nli": (1.208e9, 24, 2048, 0),
          "alignscore": (0.302e9, 24, 1024, 0), "minicheck.enc": (0.358e9, 24, 1024, 0),
          "minicheck.dec": (0.409e9, 0, 0, 0), "factcg": (0.302e9, 24, 1024, 0), "wecheck": (0.302e9, 24, 1024, 0),
          "hhem": (0.085e9, 12, 768, 0)}
LLM = {"halluguard-4b": (3.63e9, 36, 4096, 0.389e9), "faithlens-8b": (6.98e9, 32, 4096, 0.525e9),
       "llm-qwen3.5-9b-direct": (7.9e9, 8, 4096, 1.017e9)}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    r_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        r_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (r_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bacc(rows, thr):
    tp = sum(1 for r in rows if r["faithful"] and r["score"] > thr)
    tn = sum(1 for r in rows if not r["faithful"] and r["score"] <= thr)
    p = sum(1 for r in rows if r["faithful"])
    n = len(rows) - p
    return 0.5 * (tp / max(1, p) + tn / max(1, n))


def best_thr(rows):
    vals = sorted({r["score"] for r in rows})
    cands = [(a + b) / 2 for a, b in zip(vals, vals[1:])] or vals
    return max(cands, key=lambda t: bacc(rows, t))


def flops(config, per_model, gen_aux):
    total = 0.0
    for name, s in (per_model or {}).items():
        if config in LLM:
            mm, layers, d, head = LLM[config]
        else:
            mm, layers, d, head = MODULE[name]
        total += 2 * mm * s["padded_tokens"] + 4 * layers * d * s.get("padded_sq_tokens", 0)
    if config in LLM:
        mm, layers, d, head = LLM[config]
        for prompt, gen in gen_aux:  # attention over the cache and lm_head for each generated token
            total += 4 * layers * d * gen * (prompt + gen / 2) + 2 * head * gen
    return total


def load(config, split):
    d = RES / config / split
    if not (d / "scores.jsonl").exists():
        return None, None
    return read_jsonl(d / "scores.jsonl"), read_jsonl(d / "cost.jsonl")


def main():
    pass
    table = defaultdict(dict)  # (config, level) -> metrics
    for c in CONFIGS:
        thr = None
        for split in ["ladder", "ladder_lm1"]:
            scores, costs = load(c, split)
            if scores is None:
                continue
            by_id = {s["id"]: s for s in scores}
            for rec in costs:
                level = rec["batch_id"].split("#")[0]
                if "@" in rec["batch_id"] and (c, level) in table:  # retry of failed items; keep the full batch
                    continue
                ids = rec["sample_ids"]
                rows = [by_id[i] for i in ids if i in by_id and by_id[i]["score"] is not None]
                gen_aux = []
                for i in ids:
                    a = by_id.get(i, {}).get("aux", {}) or {}
                    if "gen_tokens" in a:
                        n_prompts = a.get("n_chunks", 1) * a.get("n_sentences", 1)
                        gen_aux.append((a["prompt_tokens"] / max(1, n_prompts), a["gen_tokens"]))
                pm = (rec.get("metadata") or {}).get("per_model") or {}
                n_items = len(ids)
                if level == "Lm1":  # aggregate sentence items to summaries: min score, summed cost
                    par = defaultdict(list)
                    for r in rows:
                        par[r["parent_id"]].append(r)
                    rows = [dict(parent_id=k, score=min(x["score"] for x in v), faithful=all(x["faithful"] for x in v))
                            for k, v in par.items()]
                    n_items = len(par)
                m = dict(n=len(rows), s_per_item=rec["batch_elapsed_s"] / max(1, n_items),
                         examples=sum(s["examples"] for k, s in pm.items() if not k.endswith(".dec")) / max(1, n_items),
                         tokens=sum(s["tokens"] for k, s in pm.items() if not k.endswith(".dec")) / max(1, n_items),
                         padded=sum(s["padded_tokens"] for k, s in pm.items() if not k.endswith(".dec")) / max(1, n_items),
                         tflops=flops(c, pm, gen_aux) / 1e12 / max(1, n_items),
                         auroc=auroc([r["score"] for r in rows if r["faithful"]],
                                     [r["score"] for r in rows if not r["faithful"]]),
                         rows=rows)
                table[(c, level)] = m
        orig = table.get((c, "ORIG"))
        if orig:
            thr = best_thr(orig["rows"])
            for lv in LEVELS:
                if (c, lv) in table:
                    table[(c, lv)]["bacc"] = bacc(table[(c, lv)]["rows"], thr)
        # Cost of discrimination (Cost-of-Pass, Erol et al. ICLR 2026, adapted to binary detection): cost per unit of
        # AUROC above chance. Undefined at or below chance.
        for lv in LEVELS:
            t = table.get((c, lv))
            if t and t["auroc"] > 0.5:
                t["cod_ms"] = 1000 * t["s_per_item"] / (t["auroc"] - 0.5)
                t["cod_tflops"] = t["tflops"] / (t["auroc"] - 0.5)

    out = []
    def fmt(v, f):
        return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f.format(v)
    for metric, f, title in [("s_per_item", "{:.3f}", "Seconds per summary (measured, GB10)"),
                             ("tflops", "{:.2f}", "TFLOPs per summary (analytic, from padded shapes)"),
                             ("examples", "{:.1f}", "Forward sequences per summary (pairs / prompts)"),
                             ("padded", "{:.0f}", "Padded input tokens per summary"),
                             ("auroc", "{:.3f}", "AUROC (summary level)"),
                             ("bacc", "{:.3f}", "BAcc (threshold tuned on ORIG)"),
                             ("cod_ms", "{:.0f}", "CoD: ms per summary / (AUROC - 0.5), lower is better"),
                             ("cod_tflops", "{:.1f}", "CoD: TFLOPs per summary / (AUROC - 0.5), lower is better")]:
        out.append(f"\n### {title}\n")
        out.append("| verifier | " + " | ".join(LEVELS) + " |")
        out.append("|---|" + "---:|" * len(LEVELS))
        for c in CONFIGS:
            out.append(f"| {SHORT[c]} | " + " | ".join(fmt(table.get((c, lv), {}).get(metric), f) for lv in LEVELS) + " |")

    out.append("\n### Rank by measured seconds per summary (1 = fastest)\n")
    out.append("| level | ranking |")
    out.append("|---|---|")
    ranks = {}
    for lv in LEVELS:
        avail = [(table[(c, lv)]["s_per_item"], SHORT[c]) for c in CONFIGS if (c, lv) in table]
        if avail:
            order = [n for _, n in sorted(avail)]
            ranks[lv] = order
            out.append(f"| {lv} | " + " < ".join(order) + " |")
    out.append("\n### Pareto front per level (measured seconds vs AUROC; no other verifier is both faster and better)\n")
    out.append("| level | front |")
    out.append("|---|---|")
    for lv in LEVELS:
        pts = [(table[(c, lv)]["s_per_item"], table[(c, lv)]["auroc"], SHORT[c]) for c in CONFIGS if (c, lv) in table]
        front = [n for s_, a, n in pts if not any(s2 <= s_ and a2 >= a and (s2 < s_ or a2 > a) for s2, a2, _ in pts)]
        if pts:
            out.append(f"| {lv} | " + ", ".join(front) + " |")
    out.append("\n### Curve summary over L0..L5\n")
    out.append("Cost elasticity = least-squares slope of log(seconds) on log(median source tokens of the level); "
               "retention = AUROC(L5) / AUROC(L0); CoD growth = CoD(L5) / CoD(L0).\n")
    out.append("| verifier | cost elasticity | AUROC retention | CoD growth |")
    out.append("|---|---:|---:|---:|")
    lad = ["L0", "L1", "L2", "L3", "L4", "L5"]
    med = {}
    for r in read_jsonl(DATA / "ladder.jsonl"):
        med.setdefault(r["level"], []).append(r["ref_tokens"]["sources"])
    xs = [math.log(sorted(med[lv])[len(med[lv]) // 2]) for lv in lad]
    for c in CONFIGS:
        if not all((c, lv) in table for lv in lad):
            continue
        ys = [math.log(table[(c, lv)]["s_per_item"]) for lv in lad]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        t0, t5 = table[(c, "L0")], table[(c, "L5")]
        growth = t5["cod_ms"] / t0["cod_ms"] if "cod_ms" in t0 and "cod_ms" in t5 else float("nan")
        out.append(f"| {SHORT[c]} | {slope:.2f} | {t5['auroc'] / t0['auroc']:.3f} | {fmt(growth, '{:.1f}')}× |")
    out.append("\n### Kendall tau of the speed ranking between levels (common verifiers)\n")
    def tau(a, b):
        common = [x for x in a if x in b]
        pa, pb = {x: i for i, x in enumerate(common)}, {x: b.index(x) for x in common}
        conc = disc = 0
        for x, y in combinations(common, 2):
            s = (pa[x] - pa[y]) * (pb[x] - pb[y])
            conc += s > 0
            disc += s < 0
        return (conc - disc) / max(1, conc + disc)
    for a, b in [("L0", "L5"), ("L0", "ORIG"), ("Lm1", "L5"), ("ORIG", "L5"), ("L0", "L3")]:
        if a in ranks and b in ranks:
            out.append(f"- {a} vs {b}: tau = {tau(ranks[a], ranks[b]):.2f}")
    out.append("\n### AUROC with parent-level bootstrap 95% CI (1,000 resamples), and paired change L0 -> L5 / ORIG\n")
    out.append("| verifier | L0 | L5 | ORIG | L5 − L0 | ORIG − L0 |")
    out.append("|---|---|---|---|---|---|")
    rng = random.Random(0)
    parents = sorted({r["parent_id"] for (c, lv), m in table.items() if lv == "L0" for r in m["rows"]})
    boots = [[rng.choice(parents) for _ in parents] for _ in range(1000)]

    def by_parent(c, lv):
        return {r["parent_id"]: r for r in table.get((c, lv), {}).get("rows", [])}

    def boot_auc(rows, sample):
        pos = [rows[p]["score"] for p in sample if p in rows and rows[p]["faithful"]]
        neg = [rows[p]["score"] for p in sample if p in rows and not rows[p]["faithful"]]
        return auroc(pos, neg)

    def ci(vals):
        vals = sorted(v for v in vals if not math.isnan(v))
        return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (float("nan"),) * 2

    for c in CONFIGS:
        rl = {lv: by_parent(c, lv) for lv in ["L0", "L5", "ORIG"]}
        if not all(rl.values()):
            continue
        cells = []
        for lv in ["L0", "L5", "ORIG"]:
            point = boot_auc(rl[lv], parents)
            lo, hi = ci([boot_auc(rl[lv], s) for s in boots])
            cells.append(f"{point:.3f} [{lo:.3f}, {hi:.3f}]")
        for lv in ["L5", "ORIG"]:
            common = [p for p in parents if p in rl[lv] and p in rl["L0"]]
            point = boot_auc(rl[lv], common) - boot_auc(rl["L0"], common)
            diffs = []
            for s in boots:
                s = [p for p in s if p in rl[lv] and p in rl["L0"]]
                diffs.append(boot_auc(rl[lv], s) - boot_auc(rl["L0"], s))
            lo, hi = ci(diffs)
            cells.append(f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        out.append(f"| {SHORT[c]} | " + " | ".join(cells) + " |")
    text = "\n".join(out)
    (RES / "summary_tables.md").write_text(text)
    json.dump({f"{c}|{lv}": {k: v for k, v in m.items() if k != "rows"} for (c, lv), m in table.items()},
              open(RES / "summary_metrics.json", "w"), indent=1)
    print(text)


if __name__ == "__main__":
    main()
