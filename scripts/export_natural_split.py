"""Export the 82,096-target natural split for the verifier harness (`svb.run --input`).

Core: the `deduplicated_binary_targets` view of the relational benchmark (78,307 targets).
Supplement: `data/genre_expansion_20261114/ready_v4` (ready_v3 with Circumstantial-Inference apostrophes fixed) (3,789 targets).
Every row is one target sentence; `level` = "<coarse genre>|<source-length bin>" is one timed batch.
Also writes a genre-stratified InFusE subset (<= 1,000 targets per genre, <= 20 per source cluster).

Run on the server from the project root:
    PYTHONPATH=src envs/main/bin/python scripts/export_natural_split.py
"""
import hashlib, json, random, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken
from svb.common import ROOT, SRC_BINS, bin_of, join_sources

DB = ROOT / "data/verifier_efficiency_relational_20261113/benchmark.sqlite"
SUP = ROOT / "data/genre_expansion_20261114/ready_v4"
OUT = ROOT / "data/benchmark_v1/natural_20261114.jsonl"
SUBSET = ROOT / "data/benchmark_v1/natural_20261114_infuse_subset.jsonl"
MANIFEST = ROOT / "data/benchmark_v1/natural_20261114.manifest.json"
SEED, PER_GENRE, PER_CLUSTER = 20261114, 1000, 20
COARSE = {"news": "news", "biomedical_research": "papers", "research_papers": "papers",
          "government_reports": "reports", "municipal_meetings": "meetings",
          "broadcast_interviews": "interviews", "everyday_dialogue": "dialogue",
          "reservation_dialogue": "dialogue", "web_passages": "qa"}
GENRE_ORDER = ["news", "papers", "reports", "meetings", "interviews", "dialogue", "qa"]

for p in (OUT, SUBSET, MANIFEST):
    if p.exists():
        sys.exit(f"refusing to overwrite {p}")

enc = tiktoken.get_encoding("cl100k_base")
ntok = lambda s: len(enc.encode(s, disallowed_special=()))
src_tok_cache = {}
rows = []

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
q = """SELECT d.sample_id, d.binary_label, s.parent_id, s.release_id, s.genre, s.task, s.original_split,
              s.source_cluster_id, s.question, s.documents_json, s.target_text, p.source_id, p.generator,
              p.dataset_id
       FROM deduplicated_binary_targets d JOIN sentence_inputs s USING (sample_id)
       JOIN parent_output p ON p.parent_id = s.parent_id"""
for (sid, lab, pid, rel, genre, task, split, cluster, question, docs_json, text, source_id, gen,
     dataset_id) in con.execute(q):
    docs = [d["text"] for d in sorted(json.loads(docs_json), key=lambda d: d["document_order"])]
    rows.append(dict(id=sid, parent_id=pid, dataset=rel, subset=dataset_id, fine_genre=genre,
                     genre=COARSE[genre], task=task, original_split=split, source_cluster_id=cluster,
                     source_id=source_id, generator=gen, query=question, sources=docs,
                     summary=text, faithful=(lab == 0)))

sources = {}
for line in open(SUP / "sources.jsonl"):
    d = json.loads(line)
    sources[d["source_id"]] = d["documents"]
gens = {}
for line in open(SUP / "outputs.jsonl"):
    d = json.loads(line)
    gens[d["parent_id"]] = d.get("generator")
for line in open(SUP / "targets.jsonl"):
    d = json.loads(line)
    rows.append(dict(id=d["sample_id"], parent_id=d["parent_id"], dataset=d["dataset"],
                     subset=f'{d["dataset"]}/{d["subset"]}', fine_genre=d["genre"], genre=COARSE[d["genre"]],
                     task="summary", original_split=None, source_cluster_id=d["source_cluster_id"],
                     source_id=d["source_id"], generator=gens.get(d["parent_id"]), query=None,
                     sources=sources[d["source_id"]], summary=d["text"], faithful=(d["label"] == 0)))

ids = Counter(r["id"] for r in rows)
dups = [k for k, v in ids.items() if v > 1]
if dups:
    sys.exit(f"duplicate ids: {dups[:5]}")

for r in rows:
    if r["source_id"] not in src_tok_cache:
        src_tok_cache[r["source_id"]] = ntok(join_sources(r["sources"]))
    r["ref_tokens"] = {"sources": src_tok_cache[r["source_id"]], "summary": ntok(r["summary"])}
    r["split"] = "natural"
    r["level"] = f'{r["genre"]}|{bin_of(r["ref_tokens"]["sources"], SRC_BINS)}'

bin_rank = {name: i for i, (_, name) in enumerate(SRC_BINS)}
def key(r):
    g, b = r["level"].split("|")
    return (GENRE_ORDER.index(g), bin_rank.get(b, 99), b, r["ref_tokens"]["sources"], r["id"])
rows.sort(key=key)

rng = random.Random(SEED)
by_genre = defaultdict(list)
for r in rows:
    by_genre[r["genre"]].append(r)
subset_ids = set()
for g, rs in by_genre.items():
    pool = rs[:]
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
with open(OUT, "w") as f, open(SUBSET, "w") as fs:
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

manifest = {"targets": len(rows), "infuse_subset": len(subset_ids), "seed": SEED,
            "per_genre_cap": PER_GENRE, "per_cluster_cap": PER_CLUSTER, "tokenizer": "cl100k_base",
            "by_genre": summary(rows), "infuse_by_genre": summary([r for r in rows if r["id"] in subset_ids]),
            "levels": dict(Counter(r["level"] for r in rows)),
            "sha256": {OUT.name: h_out.hexdigest(), SUBSET.name: h_sub.hexdigest(),
                       "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "benchmark.sqlite": hashlib.sha256(DB.read_bytes()).hexdigest()}}
MANIFEST.write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: manifest[k] for k in ("targets", "infuse_subset", "by_genre", "infuse_by_genre")}, indent=1))
