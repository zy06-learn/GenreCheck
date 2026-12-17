"""Redundancy ladder inputs.

Levels per parent (summary always complete, sentences verified as in each verifier's native pipeline):
  L0          D_min (decontextualised evidence union, source order)
  L0+1/2/4    D_min plus 1 / 2 / 4 redundant sentences
  L1..L6      total sentences = |D_min| * 2^k (rho = 50% .. 1.6%)
  ORIG        the untouched original source
  Lm1         (separate file) each summary sentence alone against its own E_j: the Cost* reference
Redundant sentences: first the source's own non-evidence sentences (fixed sha1 order, nested across levels, put
back at their original positions), then whole external documents of the same dataset (lowest content-word overlap
with the summary, other source groups), appended after a blank line. External sentences that a Haiku scan flags
as supporting or contradicting any summary sentence are removed before the levels are cut.
"""
import argparse
import hashlib
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT, Haiku, parse_json, read_jsonl, segment_source, write_jsonl  # noqa: E402

TRACKS = ROOT / "data/annotation_tracks_v1_20261011"
STOP = set("a an the of to in on at for by with from and or but is are was were be been it its this that these those "
           "as he she they we you i his her their our your them him us not no do does did has have had will would can "
           "could may might should also than then there which who what when where while about into over after".split())
SCAN = """Claim: {claim}

Sentences:
{sents}

Which of these sentences, taken alone, support, contradict or give any information about the specific facts in the claim? Answer with JSON only: {{"related": [<sentence numbers>]}} (an empty list if none)."""


def words(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 2}


def blocks(text, sents):
    """Block id per sentence: a newline between two sentences starts a new block."""
    out, b = [], 0
    for k, (s, e, _) in enumerate(sents):
        if k and "\n" in text[sents[k - 1][1]:s]:
            b += 1
        out.append(b)
    return out


def join(parts):
    """parts: [(block_key, text)] in order -> one string; same block joined by space, new block by newline."""
    out, prev = "", None
    for key, t in parts:
        out += ("" if prev is None else (" " if key == prev else "\n")) + t
        prev = key
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=6, help="highest k in |D_min| * 2^k")
    ap.add_argument("--max-usd", type=float, default=1.0)
    args = ap.parse_args()
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    ntok = lambda t: len(enc.encode(t, disallowed_special=()))

    sample = {r["parent_id"]: r for r in read_jsonl(DATA / "sample.jsonl")}
    dmin = read_jsonl(DATA / "dmin.jsonl")
    used_groups = {r["source_group_id"] for r in sample.values()}

    # external document pool per dataset: one document per source group, not used by any sampled parent
    groups = {}
    with open(TRACKS / "indexes/summary_gold_and_strata.jsonl") as f:
        for line in f:
            if '"RAGTruth-Summary"' in line or '"UniSumEval"' in line or '"TofuEval"' in line:
                import json
                g = json.loads(line)
                groups[g["parent_id"]] = (g["dataset"], g["source_group_id"])
    pool, seen = {}, set()
    with open(TRACKS / "inputs/summary.jsonl") as f:
        import json
        for line in f:
            r = json.loads(line)
            ds_g = groups.get(r["parent_id"])
            if not ds_g or ds_g[1] in used_groups or ds_g[1] in seen:
                continue
            seen.add(ds_g[1])
            text = "\n\n".join(r["sources"])
            pool.setdefault(ds_g[0], []).append(dict(group=ds_g[1], text=text, words=words(text)))

    haiku = Haiku(args.max_usd)
    plans = []
    for e in dmin:
        r = sample[e["parent_id"]]
        source = "\n\n".join(r["sources"])
        sents = [(s["start"], s["end"], s["text"]) for s in e["source_sents"]]
        blk = blocks(source, sents)
        D = e["dmin"]
        rng = random.Random(int(hashlib.sha1(e["parent_id"].encode()).hexdigest()[:8], 16))
        rest = [i for i in range(len(sents)) if i not in set(D)]
        rng.shuffle(rest)
        need = len(D) * (2 ** args.levels - 1)
        n_ext = max(0, need - len(rest))
        summ_words = words(r["summary"])
        ext_docs = sorted(pool[r["dataset"]], key=lambda d: (len(d["words"] & summ_words) / max(1, len(summ_words)),
                                                            hashlib.sha1((e["parent_id"] + d["group"]).encode()).hexdigest()))
        ext = []  # (doc index, block, text)
        for di, d in enumerate(ext_docs):
            if len(ext) >= n_ext + 40:  # slack for sentences removed by the scan
                break
            ss = segment_source(d["text"])
            for (s, t_, txt), b in zip(ss, blocks(d["text"], ss)):
                ext.append((di, b, txt))
        plans.append(dict(e=e, r=r, sents=sents, blk=blk, rest=rest, n_ext=n_ext, ext=ext))

    # safety scan: per summary sentence, the 5 external sentences with most content-word overlap
    prompts, keys = [], []
    for p_i, p in enumerate(plans):
        cand = p["ext"][:p["n_ext"] + 40]
        if not cand:
            continue
        for t in p["r"]["targets"]:
            tw = words(t["text"])
            top = sorted(range(len(cand)), key=lambda k: -len(words(cand[k][2]) & tw))[:5]
            top = [k for k in top if words(cand[k][2]) & tw]
            if not top:
                continue
            prompts.append(SCAN.format(claim=t["text"], sents="\n".join(f"[{n + 1}] {cand[k][2]}" for n, k in enumerate(top))))
            keys.append((p_i, top))
    res = haiku.many(prompts, max_tokens=60)
    flagged = {}
    for (p_i, top), o in zip(keys, res):
        parsed = parse_json(o.get("text") or "") or {}
        for n in parsed.get("related", []) or []:
            try:
                flagged.setdefault(p_i, set()).add(top[int(n) - 1])
            except (ValueError, IndexError, TypeError):
                continue

    rows, lm1, meta = [], [], []
    for p_i, p in enumerate(plans):
        e, r = p["e"], p["r"]
        D, dtext = e["dmin"], e["dmin_text"]
        ext = [x for k, x in enumerate(p["ext"]) if k not in flagged.get(p_i, set())]
        if len(ext) < p["n_ext"]:
            print("not enough external sentences for", e["parent_id"])
            continue
        add_order = [("src", i) for i in p["rest"]] + [("ext", k) for k in range(p["n_ext"])]
        levels = [("L0", 0), ("L0+1", 1), ("L0+2", 2), ("L0+4", 4)] + \
                 [(f"L{k}", len(D) * (2 ** k - 1)) for k in range(1, args.levels + 1)]
        for name, n_add in levels:
            added = add_order[:n_add]
            src_ids = sorted(set(D) | {i for kind, i in added if kind == "src"})
            ext_ids = sorted(k for kind, k in added if kind == "ext")
            parts = [((0, p["blk"][i]), dtext.get(str(i), p["sents"][i][2])) for i in src_ids]
            text = join(parts)
            if ext_ids:
                ext_parts = [((ext[k][0], ext[k][1]), ext[k][2]) for k in ext_ids]
                chunks, cur, prev_doc = [], [], None
                for key, t in ext_parts:
                    if prev_doc is not None and key[0] != prev_doc:
                        chunks.append(join(cur))
                        cur = []
                    cur.append((key, t))
                    prev_doc = key[0]
                chunks.append(join(cur))
                text = "\n\n".join([text] + chunks)
            rows.append(dict(id=f"{e['parent_id']}::{name}", parent_id=e["parent_id"], dataset=r["dataset"],
                             split=r["split"], sources=[text], summary=r["summary"], faithful=r["gold"] == "Supported",
                             ref_tokens=dict(sources=ntok(text), summary=ntok(r["summary"])), level=name))
            meta.append(dict(id=rows[-1]["id"], parent_id=e["parent_id"], level=name, n_dmin=len(D),
                             n_src_sents=len(src_ids) + len(ext_ids), n_ext=len(ext_ids),
                             rho=len(D) / (len(src_ids) + len(ext_ids)),
                             evidence_texts=[dtext[str(i)] for i in D]))
        orig = "\n\n".join(r["sources"])
        rows.append(dict(id=f"{e['parent_id']}::ORIG", parent_id=e["parent_id"], dataset=r["dataset"], split=r["split"],
                         sources=r["sources"], summary=r["summary"], faithful=r["gold"] == "Supported",
                         ref_tokens=dict(sources=ntok(orig), summary=ntok(r["summary"])), level="ORIG"))
        meta.append(dict(id=rows[-1]["id"], parent_id=e["parent_id"], level="ORIG", n_dmin=len(D),
                         n_src_sents=len(p["sents"]), n_ext=0, rho=len(D) / len(p["sents"]),
                         evidence_texts=[p["sents"][i][2] for i in D]))
        for j, (t, ev) in enumerate(zip(r["targets"], e["evidence"])):
            ids = ev["evidence"] or D
            text = join([((0, p["blk"][i]), dtext.get(str(i), p["sents"][i][2])) for i in ids])
            lm1.append(dict(id=f"{e['parent_id']}::Lm1::{j}", parent_id=e["parent_id"], dataset=r["dataset"],
                            split=r["split"], sources=[text], summary=t["text"], faithful=t["gold"] == "Supported",
                            ref_tokens=dict(sources=ntok(text), summary=ntok(t["text"])), level="Lm1", sentence=j))

    order = ["L0", "L0+1", "L0+2", "L0+4"] + [f"L{k}" for k in range(1, args.levels + 1)] + ["ORIG"]
    rows.sort(key=lambda x: order.index(x["level"]))
    write_jsonl(DATA / "ladder.jsonl", rows)
    write_jsonl(DATA / "ladder_lm1.jsonl", lm1)
    write_jsonl(DATA / "ladder_meta.jsonl", meta)
    print(f"parents {len(plans)}; items {len(rows)} + Lm1 {len(lm1)}; external sentences flagged "
          f"{sum(len(v) for v in flagged.values())}; spent ${haiku.spent:.3f}")
    for name in order:
        toks = sorted(x["ref_tokens"]["sources"] for x in rows if x["level"] == name)
        if toks:
            print(f"  {name:6s} n={len(toks):3d} source tokens median {toks[len(toks) // 2]:6d} max {toks[-1]:6d}")


if __name__ == "__main__":
    main()
