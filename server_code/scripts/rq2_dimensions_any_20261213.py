"""RQ2 dimension table (2026-12-04), CPU only, read-only on all inputs.

Per target of the 2026-11-16 core set, from the source tracing (Claude Haiku 5.5, v5.1) and the source text:
  L1a  source share     = tokens of the source set / tokens of the source units          (cl100k units of the tracing)
  L2a  places           = blocks if each fact uses one place: a fact with a full unit uses one full unit, a fact with
                          only part units uses all of them; the combination with fewest blocks, then fewest tokens
                          (the tracing's own rule); adjacent units in one document are one block
  L2b  span ratio       = tokens strictly between the end of the first place and the start of the last place, in the
                          order the verifier reads (documents in release order), / source tokens; 0 for one place
  I1   coverage         = share of target word tokens inside extractive fragments shared with the text
                          (Grusky et al. 2018, greedy longest match), against the whole source (main) and against the
                          source-set units (secondary)
Untraced targets (no located fact) get no L1a/L2; non-checkable targets are flagged, never dropped here.

Usage (project root): python3 scripts/rq2_dimensions_any_20261213.py OUT_DIR TRACING_RUN_DIR   (copy of rq2_dimensions_20261204 with the tracing run as argument; targets without annotation skipped)    (OUT_DIR must not exist)
"""
import csv, itertools, json, re, sqlite3, sys
from pathlib import Path

DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path(sys.argv[2])
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)
MAX_COMB = 4096
WORD = re.compile(r"\w+", re.UNICODE)


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def coverage(target, text):
    """Grusky et al. (2018) greedy extractive fragments: share of target words covered."""
    a, s = words(target), words(text)
    if not a:
        return None
    pos = {}
    for j, w in enumerate(s):
        pos.setdefault(w, []).append(j)
    i, covered = 0, 0
    while i < len(a):
        best = 0
        for j in pos.get(a[i], ()):
            k = 0
            while i + k < len(a) and j + k < len(s) and a[i + k] == s[j + k]:
                k += 1
            best = max(best, k)
        if best:
            covered += best
            i += best
        else:
            i += 1
    return covered / len(a)


def blocks(ids, by_id):
    o = sorted((by_id[i]["doc"], by_id[i]["order"]) for i in ids)
    return sum(k == 0 or d != o[k - 1][0] or r != o[k - 1][1] + 1 for k, (d, r) in enumerate(o))


def places(facts, by_id):
    """chosen unit ids (one place per fact) or None"""
    opts = []
    for f in facts:
        us = [u for u in f.get("units", []) if u["id"] in by_id]
        if not us:
            continue
        full = sorted({u["id"] for u in us if u.get("coverage") == "full"})
        opts.append([[i] for i in full] if full else [sorted({u["id"] for u in us})])
    if not opts:
        return None
    if len(list(itertools.islice(itertools.product(*opts), MAX_COMB + 1))) > MAX_COMB:
        opts = [o[:1] for o in opts]
    best = None
    for comb in itertools.product(*opts):
        ids = sorted({i for g in comb for i in g})
        key = (blocks(ids, by_id), sum(by_id[i]["tokens"] for i in ids), ids)
        best = key if best is None or key < best else best
    return best[2]


def span_tokens(ids, units):
    """tokens strictly between the end of the first block and the start of the last block, in reading order"""
    seq = sorted(units, key=lambda u: (u["doc"], u["order"]))
    idx = {u["id"]: k for k, u in enumerate(seq)}
    ks = sorted(idx[i] for i in ids)
    first_end = ks[0]
    while first_end + 1 < len(seq) and first_end + 1 in ks and seq[first_end + 1]["doc"] == seq[first_end]["doc"]:
        first_end += 1
    last_start = ks[-1]
    while last_start - 1 >= 0 and last_start - 1 in ks and seq[last_start - 1]["doc"] == seq[last_start]["doc"]:
        last_start -= 1
    if last_start <= first_end:
        return 0
    return sum(u["tokens"] for u in seq[first_end + 1:last_start])


plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))
noncheck = {json.loads(l)["sample_id"] for l in open(TR / "noncheckable_targets.jsonl")} if (TR / "noncheckable_targets.jsonl").exists() else set()
ann = {}
for sid, res in run.execute("select sample_id, result from annotations"):
    ann[sid] = json.loads(res)
units_cache = {}

cols = ["id", "dataset", "genre", "task", "source_cluster_id", "src_bin", "src_tokens", "faithful", "noncheckable",
        "trace_status", "n_facts", "n_located", "unit_tokens", "source_set_tokens", "L1a_share", "L2a_places",
        "L2a_places_tracing", "L2b_span_tokens", "L2b_span_ratio", "places_multi_doc", "I1_cov_doc", "I1_cov_src"]
stats = {"targets": 0, "traced": 0, "places_agree": 0, "places_compared": 0, "missing_annotation": 0}
with open(OUT / "dimensions.csv", "w", newline="", encoding="utf-8") as fo:
    w = csv.DictWriter(fo, fieldnames=cols)
    w.writeheader()
    for line in open(DATA, encoding="utf-8"):
        x = json.loads(line)
        sid = x["id"]
        if sid not in ann:
            continue
        stats["targets"] += 1
        row = {"id": sid, "dataset": x["dataset"], "genre": x["genre"], "task": x["task"],
               "source_cluster_id": x["source_cluster_id"], "src_bin": x["level"].split("|", 1)[1],
               "src_tokens": x["ref_tokens"]["sources"], "faithful": int(bool(x["faithful"])),
               "noncheckable": int(sid in noncheck)}
        row["I1_cov_doc"] = coverage(x["summary"], "\n\n".join(x["sources"]))
        a = ann.get(sid)
        if a is None or sid not in src_of:
            stats["missing_annotation"] += 1
            w.writerow(row)
            continue
        if src_of[sid] not in units_cache:
            units_cache.clear()
            units_cache[src_of[sid]] = json.loads(plan.execute("select units_json from sources where source_id=?",
                                                               (src_of[sid],)).fetchone()[0])
        units = units_cache[src_of[sid]]
        by_id = {u["id"]: u for u in units}
        tot = sum(u["tokens"] for u in units)
        sset = [i for i in a.get("source_set", []) if i in by_id]
        row.update(trace_status=a.get("status"), n_facts=a.get("n_facts"), n_located=a.get("n_located"),
                   unit_tokens=tot, L2a_places_tracing=a.get("blocks_one_place_per_fact"))
        if sset:
            stats["traced"] += 1
            st = sum(by_id[i]["tokens"] for i in sset)
            row.update(source_set_tokens=st, L1a_share=st / tot if tot else None,
                       I1_cov_src=coverage(x["summary"], " ".join(by_id[i]["text"] for i in
                                                                 sorted(sset, key=lambda i: (by_id[i]["doc"], by_id[i]["order"])))))
            ids = places(a.get("facts", []), by_id)
            if ids:
                p = blocks(ids, by_id)
                sp = span_tokens(ids, units)
                row.update(L2a_places=p, L2b_span_tokens=sp, L2b_span_ratio=sp / tot if tot else None,
                           places_multi_doc=int(len({by_id[i]["doc"] for i in ids}) > 1))
                if a.get("blocks_one_place_per_fact") is not None:
                    stats["places_compared"] += 1
                    stats["places_agree"] += int(p == a["blocks_one_place_per_fact"])
        w.writerow(row)
(OUT / "meta.json").write_text(json.dumps({"inputs": [str(DATA), str(TR)], "tokenizer": "tiktoken cl100k_base units of the tracing",
                                           "stats": stats}, indent=1))
print(json.dumps(stats))
