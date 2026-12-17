"""E1 (RQ2, L1 source share), v2 (2026-12-06, user rule): same construction as the 2026-12-04 builder, but the base
sample is drawn from the whole analysis set with a per-genre size equal to the number of base items E2 keeps in that
genre (all eligible items when fewer exist), so the controlled experiments have the same scale. Within each label,
base items that E2 also keeps come first (shared items), then the 2026-12-04 seeded order (its 150 per genre come
first, so earlier work is reused). Labels as balanced as the genre allows (negatives first up to half). Position
subset (4K): one third of the eligible base items; position items of the 2026-12-04 build are kept first.
Usage (project root): python3 scripts/rq2_build_e1_v2_20261206.py OUT_DIR TARGETS_JSON PREFER_IDS OLD_E1_ITEMS [EXCLUDE_JSONL]
  TARGETS_JSON {genre: base items}; PREFER_IDS one base id per line (E2 kept); OLD_E1_ITEMS the 2026-12-04 E1 items.

v1 description: E1 (RQ2, L1 source share): pad sources with same-genre real text to fixed total lengths (2026-12-04).

Design (user decisions 2026-12-04; FLenQA / Du et al. 2025 / NoLiMa / RULER conventions):
- base items: analysis set (non-checkable excluded), stratified by genre x label, seeded; short sources
  (<= 900 tokens; papers and reports <= 3,600 because they have almost no short sources)
- levels 1K, 2K, 4K, 8K tokens (cl100k on the joined sources, as ref_tokens); an item gets a level only if its
  source is <= 90% of it; the unpadded item is kept as level "orig" so every item is paired with itself
- filler: whole source documents of OTHER items of the same genre, never generated; documents of the same dataset are
  used first (keeps the transcript/markup format), then the rest of the genre; a filler document is excluded
  if it shares the source cluster or source id, or contains any named entity (spaCy en_core_web_sm) or any number
  of the target or of its traced source units
- filler documents are appended in a seeded random order after the original documents, each as its own document
  (blank line between, as in the verifier input); the last one is cut at a source-unit boundary; nested: the filler
  of a shorter level is a prefix of the filler of a longer level
- position subset (4K only): original block at start (main), middle (half the filler before), end (filler before)
- outputs keep the natural-set schema so svb.run reads them unchanged; provenance in the "e1" field

Usage (project root): python3 scripts/rq2_build_e1_20261204.py OUT_DIR [N_PER_GENRE] [N_POSITION_PER_GENRE] [EXCLUDE_JSONL]
EXCLUDE_JSONL: filler documents flagged by the LLM check, one {"base_id", "source_id", "doc"} per line; they are
skipped for that base item and the next eligible document is used instead.
"""
import json, random, re, sqlite3, sys
from collections import defaultdict
from pathlib import Path

import spacy
import tiktoken

DATA = Path("data/benchmark_v2/natural_20261116.jsonl")
TR = Path("results/source_tracing_v51_20261116_full")
OUT = Path(sys.argv[1])
TARGETS = json.loads(Path(sys.argv[2]).read_text())
PREFER = {l.strip() for l in open(sys.argv[3]) if l.strip()}
OLD_POS = set()
for _l in open(sys.argv[4], encoding="utf-8"):
    _e = json.loads(_l)["e1"]
    if _e["position"] != "start":
        OLD_POS.add(_e["base_id"])
EXCLUDE = set()
if len(sys.argv) > 5:
    for _l in open(sys.argv[5]):
        _e = json.loads(_l)
        EXCLUDE.add((_e["base_id"], _e["source_id"], int(_e["doc"])))
SEED = 20261204
LEVELS = [1024, 2048, 4096, 8192]
TOL = 0.02
MAX_SRC = {"papers": 3600, "reports": 3600}
DEFAULT_MAX_SRC = 900
ENT_TYPES = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW"}
OUT.mkdir(parents=True, exist_ok=False)
enc = tiktoken.get_encoding("cl100k_base")
tok = lambda s: len(enc.encode_ordinary(s))
nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
rng = random.Random(SEED)

items = [json.loads(l) for l in open(DATA, encoding="utf-8")]
noncheck = {json.loads(l)["sample_id"] for l in open(TR / "noncheckable_targets.jsonl")}
plan, run = sqlite3.connect(TR / "plan.sqlite"), sqlite3.connect(TR / "run.sqlite")
src_of = dict(plan.execute("select sample_id, source_id from items"))


def units_of(source_id):
    r = plan.execute("select units_json from sources where source_id=?", (source_id,)).fetchone()
    return json.loads(r[0]) if r else []


def source_set_text(sid):
    r = run.execute("select result from annotations where sample_id=?", (sid,)).fetchone()
    if not r or sid not in src_of:
        return ""
    a = json.loads(r[0])
    by_id = {u["id"]: u for u in units_of(src_of[sid])}
    return " ".join(by_id[i]["text"] for i in a.get("source_set", []) if i in by_id)


def blockers(x):
    """entity strings and numbers a filler document must not contain"""
    text = x["summary"] + "\n" + source_set_text(x["id"])
    ents = {e.text.strip() for e in nlp(text).ents if e.label_ in ENT_TYPES and len(e.text.strip()) >= 2
            and re.search(r"[A-Z0-9]", e.text)}
    nums = set(re.findall(r"\d+(?:[.,]\d+)?", x["summary"]))
    pats = [re.compile(r"(?<!\w)" + re.escape(s) + r"(?!\w)", re.I) for s in ents]
    pats += [re.compile(r"(?<![\d.,])" + re.escape(n) + r"(?![\d])") for n in nums]
    return pats, sorted(ents), sorted(nums)


# filler pool: one entry per distinct source document of each genre
pool = defaultdict(dict)  # genre -> (source_id, doc index) -> record
for x in items:
    for k, doc in enumerate(x["sources"]):
        key = (x["source_id"], k)
        if key not in pool[x["genre"]]:
            pool[x["genre"]][key] = {"source_id": x["source_id"], "doc": k, "cluster": x["source_cluster_id"],
                                     "dataset": x["dataset"], "text": doc}
pool = {g: list(v.values()) for g, v in pool.items()}

# base sample
by_cell = defaultdict(list)
for x in items:
    if x["id"] in noncheck:
        continue
    if x["ref_tokens"]["sources"] <= MAX_SRC.get(x["genre"], DEFAULT_MAX_SRC):
        by_cell[(x["genre"], bool(x["faithful"]))].append(x)
base = []
for g in sorted({k[0] for k in by_cell}):
    neg, pos = by_cell[(g, False)], by_cell[(g, True)]
    rng.shuffle(neg); rng.shuffle(pos)  # same draws as the 2026-12-04 build
    neg = [x for x in neg if x["id"] in PREFER] + [x for x in neg if x["id"] not in PREFER]
    pos = [x for x in pos if x["id"] in PREFER] + [x for x in pos if x["id"] not in PREFER]
    n = min(TARGETS.get(g, 0), len(neg) + len(pos))
    k_neg = min(len(neg), n // 2)
    k_pos = min(len(pos), n - k_neg)
    k_neg = n - k_pos
    base += neg[:k_neg] + pos[:k_pos]


def filler_docs(x, pats, need):
    """seeded random same-genre documents passing the exclusions, until `need` tokens are reached"""
    cand = [d for d in pool[x["genre"]] if d["cluster"] != x["source_cluster_id"] and d["source_id"] != x["source_id"]
            and (x["id"], d["source_id"], d["doc"]) not in EXCLUDE]
    r = random.Random(f"{SEED}/{x['id']}")
    r.shuffle(cand)
    cand.sort(key=lambda d: d["dataset"] != x["dataset"])  # stable: same dataset first, seeded order within
    out, total, rejected = [], 0, 0
    for d in cand:
        if any(p.search(d["text"]) for p in pats):
            rejected += 1
            continue
        out.append(d)
        total += tok(d["text"]) + 2
        if total >= need:
            break
    return out, rejected


def cut_points(d):
    """character offsets at which a filler document may be cut (ends of source units)"""
    us = units_of(d["source_id"])
    ends = sorted(u["end"] for u in us if u["doc"] == d["doc"])
    return ends or [len(d["text"])]


def assemble(orig, fill, position):
    if position == "start":
        return orig + fill
    if position == "end":
        return fill + orig
    lens = [tok(f) for f in fill]
    h = min(range(len(fill) + 1), key=lambda k: abs(sum(lens[:k]) - sum(lens) / 2))
    return fill[:h] + orig + fill[h:]


def fit(x, fdocs, level):
    """prefix of the filler sequence whose total (joined with the original) is closest to `level` tokens"""
    orig, chosen = list(x["sources"]), []
    for d in fdocs:
        full = chosen + [d["text"]]
        if tok("\n\n".join(orig + full)) <= level:
            chosen = full
            continue
        best = None
        for e in cut_points(d):
            part = d["text"][:e].rstrip()
            if not part:
                continue
            n = tok("\n\n".join(orig + chosen + [part]))
            if best is None or abs(n - level) < abs(best[0] - level):
                best = (n, part)
            if n > level:
                break
        if best and abs(best[0] - level) <= abs(tok("\n\n".join(orig + chosen)) - level):
            chosen.append(best[1])
        break
    return chosen


def bin_of(n):
    for b, name in [(512, "<=512"), (1024, "512-1K"), (2048, "1-2K"), (4096, "2-4K"), (8192, "4-8K")]:
        if n <= b:
            return name
    return ">8K"


out, checks = [], []
pos_ids = set()
for g in sorted({x["genre"] for x in base}):
    gi = [x for x in base if x["genre"] == g and x["ref_tokens"]["sources"] <= 0.9 * 4096]
    want = round(len(gi) / 3)
    kept = [x["id"] for x in gi if x["id"] in OLD_POS][:want]
    rest = [x for x in gi if x["id"] not in OLD_POS]
    pos_ids |= set(kept) | {x["id"] for x in random.Random(f"{SEED}/pos/{g}").sample(rest, min(want - len(kept), len(rest)))}

for x in base:
    pats, ents, nums = blockers(x)
    levels = [L for L in LEVELS if x["ref_tokens"]["sources"] <= 0.9 * L]
    fdocs, rejected = filler_docs(x, pats, max(levels) - x["ref_tokens"]["sources"] + 64) if levels else ([], 0)
    variants = [("orig", "start", [])]
    for L in levels:
        fill = fit(x, fdocs, L)
        variants.append((L, "start", fill))
        if L == 4096 and x["id"] in pos_ids:
            variants += [(L, "middle", fill), (L, "end", fill)]
    for L, position, fill in variants:
        srcs = assemble(list(x["sources"]), fill, position)
        n = tok("\n\n".join(srcs))
        y = dict(x)
        y.update(id=f"{x['id']}#e1-{L}-{position}", sources=srcs,
                 ref_tokens={**x["ref_tokens"], "sources": n}, level=f"{x['genre']}|{bin_of(n)}",
                 e1={"base_id": x["id"], "level": L, "position": position, "filler_docs": len(fill),
                     "filler_tokens": n - x["ref_tokens"]["sources"], "blocked_entities": ents,
                     "filler_keys": [[d["source_id"], d["doc"]] for d in fdocs[:len(fill)]],
                     "blocked_numbers": nums, "rejected_filler_docs": rejected})
        out.append(y)
        joined = "\n\n".join(srcs)
        checks.append({"id": y["id"], "genre": x["genre"], "level": L, "position": position, "tokens": n,
                       "within_tol": L == "orig" or abs(n - L) <= TOL * L,
                       "original_verbatim": "\n\n".join(x["sources"]) in joined,
                       "filler_has_blocked": any(p.search(f) for p in pats for f in fill),
                       "filler_docs": len(fill),
                       "filler_other_dataset": sum(1 for d in fdocs[:len(fill)] if d["dataset"] != x["dataset"])})

with open(OUT / "e1_items.jsonl", "w", encoding="utf-8") as f:
    for y in out:
        f.write(json.dumps(y, ensure_ascii=False) + "\n")
with open(OUT / "e1_checks.jsonl", "w", encoding="utf-8") as f:
    for c in checks:
        f.write(json.dumps(c) + "\n")
summ = {"base_items": len(base), "variants": len(out),
        "base_by_genre_label": {f"{g}|{int(l)}": sum(1 for x in base if x["genre"] == g and bool(x["faithful"]) == l)
                                for g in sorted({x["genre"] for x in base}) for l in (True, False)},
        "out_of_tolerance": sum(1 for c in checks if not c["within_tol"]),
        "original_not_verbatim": sum(1 for c in checks if not c["original_verbatim"]),
        "filler_with_blocked": sum(1 for c in checks if c["filler_has_blocked"]),
        "variants_using_other_dataset_filler": sum(1 for c in checks if c["filler_other_dataset"]),
        "variants_by_level": {str(L): sum(1 for c in checks if c["level"] == L) for L in ["orig"] + LEVELS},
        "seed": SEED, "levels": LEVELS, "tolerance": TOL, "excluded_filler_docs": len(EXCLUDE),
        "targets": TARGETS, "shared_with_e2": sum(1 for x in base if x["id"] in PREFER),
        "position_items": len(pos_ids)}
(OUT / "e1_summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
