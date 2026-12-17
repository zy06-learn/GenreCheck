"""Export the round-1 verifier input for the 2026-11-16 core set (`svb.run --input`).

Input: the unified tables (`results/next_stage_20261116T000656/data_r2`) and the core id list
(`results/source_tracing_v51_20261116_full_ids.txt`: main genres, RAGTruth official test split only, 43,161 targets).
Round 1 follows the proposal: each verifier gets the source documents and the target sentence only; the
question or topic is kept in `query` for the later RQ2 input condition, not prepended to the target.
Non-checkable targets are not removed here; they are filtered at analysis time from the tracing exclusion list.
Also writes a genre-stratified InFusE subset (<= 1,000 targets per genre, <= 20 per source cluster), as in round 1
of 2026-11-14. Every row is one target; `level` = "<genre>|<source-length bin>" is one timed batch.

Run on the server from the project root:
    PYTHONPATH=src envs/main/bin/python scripts/export_natural_v2_20261116.py
"""
import hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken
from svb.common import ROOT, SRC_BINS, bin_of, join_sources

DATA = ROOT / "results/next_stage_20261116T000656/data_r2"
IDS = ROOT / "results/source_tracing_v51_20261116_full_ids.txt"
OUTDIR = ROOT / "data/benchmark_v2"
OUT = OUTDIR / "natural_20261116.jsonl"
SUBSET = OUTDIR / "natural_20261116_infuse_subset.jsonl"
MANIFEST = OUTDIR / "natural_20261116.manifest.json"
SEED, PER_GENRE, PER_CLUSTER = 20261116, 1000, 20
GENRE = {"news": "news", "research_papers": "papers", "government_reports": "reports", "web_passages": "web",
         "meetings": "meetings", "interviews": "interviews", "dialogue": "dialogue", "narrative": "narrative"}
GENRE_ORDER = ["news", "papers", "reports", "web", "meetings", "interviews", "dialogue", "narrative"]

OUTDIR.mkdir(exist_ok=True)
for p in (OUT, SUBSET, MANIFEST):
    if p.exists():
        sys.exit(f"refusing to overwrite {p}")


def records(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


core = {line.strip() for line in IDS.read_text().splitlines() if line.strip()}
sources = {s["source_id"]: s for s in records(DATA / "sources.jsonl")}
outputs = {o["parent_id"]: o for o in records(DATA / "outputs.jsonl")}
enc = tiktoken.get_encoding("cl100k_base")
ntok = lambda s: len(enc.encode(s, disallowed_special=()))
src_tok, rows = {}, []
for t in records(DATA / "targets.jsonl"):
    if t["sample_id"] not in core:
        continue
    docs = [d["text"] for d in sources[t["source_id"]]["documents"]]
    if t["source_id"] not in src_tok:
        src_tok[t["source_id"]] = ntok(join_sources(docs))
    context = t["context"]
    rows.append(dict(
        id=t["sample_id"], parent_id=t["parent_id"], dataset=t["dataset"], subset=t.get("sub_source"),
        fine_genre=t["genre"], genre=GENRE[t["genre"]], task=t["setting"]["task"],
        source_forms=t["setting"]["source_forms"], original_split=t.get("original_split"),
        source_cluster_id=t["source_cluster_id"], source_id=t["source_id"],
        generator=outputs.get(t["parent_id"], {}).get("generator"),
        query=context["text"] if context["type"] != "none" else None, query_type=context["type"],
        sources=docs, summary=t["target"], faithful=(t["label"] == 0), split="natural",
        ref_tokens={"sources": src_tok[t["source_id"]], "summary": ntok(t["target"])},
    ))
if len(rows) != len(core):
    sys.exit(f"expected {len(core)} core targets, found {len(rows)}")
if len({r["id"] for r in rows}) != len(rows):
    sys.exit("duplicate ids")
for r in rows:
    r["level"] = f'{r["genre"]}|{bin_of(r["ref_tokens"]["sources"], SRC_BINS)}'

bin_rank = {name: i for i, (_, name) in enumerate(SRC_BINS)}
rows.sort(key=lambda r: (GENRE_ORDER.index(r["genre"]), bin_rank.get(r["level"].split("|")[1], 99),
                         r["ref_tokens"]["sources"], r["id"]))

rng = random.Random(SEED)
by_genre = defaultdict(list)
for r in rows:
    by_genre[r["genre"]].append(r)
subset_ids = set()
for g in GENRE_ORDER:
    pool = by_genre[g][:]
    rng.shuffle(pool)
    per_cluster = Counter()
    for r in pool:
        if per_cluster[r["source_cluster_id"]] >= PER_CLUSTER:
            continue
        subset_ids.add(r["id"])
        per_cluster[r["source_cluster_id"]] += 1
        if sum(per_cluster.values()) >= PER_GENRE:
            break

h_out, h_sub = hashlib.sha256(), hashlib.sha256()
with open(OUT, "x", encoding="utf-8") as f, open(SUBSET, "x", encoding="utf-8") as fs:
    for r in rows:
        line = json.dumps(r, ensure_ascii=False) + "\n"
        f.write(line); h_out.update(line.encode())
        if r["id"] in subset_ids:
            fs.write(line); h_sub.update(line.encode())


def summary(rs):
    c = defaultdict(lambda: [0, 0, 0])
    for r in rs:
        c[r["genre"]][0] += 1; c[r["genre"]][1] += (not r["faithful"]); c[r["genre"]][2] += r["ref_tokens"]["sources"]
    return {g: {"targets": v[0], "unsupported": v[1], "source_tokens": v[2]} for g, v in c.items()}


manifest = {"targets": len(rows), "infuse_subset": len(subset_ids), "seed": SEED, "per_genre_cap": PER_GENRE,
            "per_cluster_cap": PER_CLUSTER, "tokenizer": "cl100k_base", "input_variant": "source_and_target_only",
            "by_genre": summary(rows), "infuse_by_genre": summary([r for r in rows if r["id"] in subset_ids]),
            "levels": dict(Counter(r["level"] for r in rows)),
            "sha256": {OUT.name: h_out.hexdigest(), SUBSET.name: h_sub.hexdigest(),
                       "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "ids": hashlib.sha256(IDS.read_bytes()).hexdigest(),
                       "data.complete.json": hashlib.sha256((DATA / "data.complete.json").read_bytes()).hexdigest()}}
MANIFEST.write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: manifest[k] for k in ("targets", "infuse_subset", "by_genre")}, indent=1))
