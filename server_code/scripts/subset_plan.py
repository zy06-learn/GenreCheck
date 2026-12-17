"""Candidate common evaluation subsets and their estimated cost per method (pilot per-bin seconds/item).
Unit = parent summary: a chosen parent brings its A item and all its B targets (keeps A/B pairing and B->min).
Strata = dataset x D_bin (cl100k bins of the index); cap = max parents per stratum; AggreFact (A only) likewise."""
import collections, glob, hashlib, json, sys
from svb.common import load_track, TRACKS
A = {r["id"]: r for r in load_track("A")}
B = load_track("B")
kids = collections.defaultdict(list)
for r in B:
    kids[r["id"].rsplit("::sentence:", 1)[0]].append(r)
gold = {json.loads(l)["id"]: json.loads(l) for l in open(TRACKS / "indexes/summary_gold_and_strata.jsonl")}
rate = collections.defaultdict(dict)  # (cfg, track) -> bin -> s/item
for d in glob.glob("results/pilot_20261014/*/*"):
    cfg, t = d.split("/")[-2:]
    per = collections.defaultdict(lambda: [0.0, 0])
    try:
        for l in open(d + "/cost.jsonl"):
            c = json.loads(l); b = c["batch_id"].split("#")[0]
            per[b][0] += c["batch_elapsed_s"]; per[b][1] += c["attempted_count"]
    except FileNotFoundError:
        continue
    rate[(cfg, t)] = {b: v[0] / v[1] for b, v in per.items() if v[1]}
key = lambda x: hashlib.sha1(x.encode()).hexdigest()
for cap in map(int, sys.argv[1:]):
    strata = collections.defaultdict(list)
    for pid, a in A.items():
        g = gold[pid]
        strata[(a["dataset"], g["D_bin"])].append(pid)
    chosen = [p for s in strata.values() for p in sorted(s, key=key)[:cap]]
    a_items = [A[p] for p in chosen]
    b_items = [r for p in chosen for r in kids.get(p, [])]
    main_b = [r for r in b_items if r["dataset"] in ("RAGTruth-Summary", "UniSumEval", "TofuEval", "DiverseSumm-LongFormFact")]
    print(f"\ncap={cap}: A={len(a_items)} (U={sum(r['faithful']==0 for r in a_items)}), B={len(b_items)} "
          f"(main4 {len(main_b)}, U={sum(r['faithful']==0 for r in main_b)})")
    print("  per dataset A/B:", dict(collections.Counter(r["dataset"] for r in a_items)), dict(collections.Counter(r["dataset"] for r in b_items)))
    tot = collections.defaultdict(float)
    for (cfg, t), rb in rate.items():
        items = a_items if t == "A" else b_items
        fallback = max(rb.values())
        tot[cfg] += sum(rb.get(r["src_bin"], fallback) for r in items)
    print("  est hours:", {k: round(v / 3600, 1) for k, v in sorted(tot.items())}, "sum", round(sum(tot.values()) / 3600, 1))
