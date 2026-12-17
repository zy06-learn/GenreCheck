"""Export the 2026-11-22 grounded-QA supplement in the round-1 verifier input format (`svb.run --input`).

Adds three QA datasets to the 43,161-target core set (proposal: task scope = summarization + grounded QA):
  HAGRID (dev + train)         -> genre "encyclopedia"   cited answers over MIRACL Wikipedia passages
  ALCE human eval, ASQA part   -> genre "encyclopedia"   cited answers over Wikipedia (GTR retrieval)
  ALCE human eval, ELI5 part   -> genre "web"            cited answers over Sphere / web (BM25 retrieval)
  MEMERAG English (original)   -> genre "encyclopedia"   answers over 5 retrieved MIRACL Wikipedia passages

Row schema follows scripts/export_natural_v2_20261116.py. Mapping rules:
  * HAGRID / ALCE labels were given against the passages a sentence cites, so `sources` = the cited passages of
    that sentence (in citation order). Sentences without a citation, or without a label, are dropped.
  * MEMERAG: `sources` = the 5 passages; Supported -> faithful, Not Supported -> unfaithful,
    "Challenging to determine" dropped.
  * Citation markers like "[1]" or "[1, 2]" are stripped from the target (kept in `target_raw`).
  * Exact duplicates (same query, target and sources) are merged; duplicates with conflicting labels are dropped.
  * The question goes to `query` (query_type "question"), not into the target, as for the core set.

Usage (raw files as released, see RAW_FILES):
    python scripts/export_supp_qa_20261122.py RAW_DIR OUT_DIR
"""
import hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

SRC_BINS = [(512, "<=512"), (1024, "512-1K"), (2048, "1-2K"), (4096, "2-4K"), (8192, "4-8K"), (float("inf"), ">8K")]
RAW_FILES = {
    "hagrid": ["hagrid/dev.jsonl", "hagrid/train.jsonl"],                     # huggingface.co/datasets/miracl/hagrid
    "alce": ["alce/human_eval_citations_completed.json"],                    # github.com/princeton-nlp/ALCE human_eval/
    "memerag": ["memerag/memerag_en.jsonl"],                                 # github.com/amazon-science/MEMERAG
}
CITE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
enc = tiktoken.get_encoding("cl100k_base")
ntok = lambda s: len(enc.encode(s, disallowed_special=()))
bin_of = lambda x: next(name for edge, name in SRC_BINS if x <= edge)
sha = lambda *xs: hashlib.sha1("\x1f".join(xs).encode()).hexdigest()[:16]


def clean(t):
    return re.sub(r"\s+([.,;:!?])", r"\1", CITE.sub("", t)).strip()


def row(dataset, subset, genre, qid, parent, query, target_raw, sources, faithful, generator):
    target = clean(target_raw)
    return dict(dataset=dataset, subset=subset, fine_genre=genre, genre=genre, task="qa",
                source_forms=["passages"], original_split=subset, source_cluster_id=f"{dataset}:{qid}",
                parent_id=parent, generator=generator, query=query, query_type="question",
                sources=sources, summary=target, target_raw=target_raw, faithful=faithful, split="natural")


def hagrid(raw):
    for path in RAW_FILES["hagrid"]:
        split = Path(path).stem
        for line in open(raw / path, encoding="utf-8"):
            x = json.loads(line)
            quotes = {q["idx"]: q["text"] for q in x["quotes"]}
            for a_i, a in enumerate(x["answers"]):
                for s in a.get("sentences") or []:
                    if s.get("attributable") is None:
                        continue
                    idx = [int(n) for m in re.findall(r"\[([\d,\s]+)\]", s["text"]) for n in m.split(",") if n.strip()]
                    idx = [i for i in dict.fromkeys(idx) if i in quotes]
                    if not idx:
                        continue
                    yield row("hagrid", split, "encyclopedia", x["query_id"], f"hagrid:{split}:{x['query_id']}:{a_i}",
                              x["query"], s["text"], [quotes[i] for i in idx], s["attributable"] == 1,
                              "gpt-3.5-turbo-0301")


def alce(raw):
    data = json.load(open(raw / RAW_FILES["alce"][0], encoding="utf-8"))
    for part, files in data.items():
        genre = "encyclopedia" if part == "asqa" else "web"
        for fname, items in files.items():
            generator = "vicuna-13b" if "vicuna" in fname else "gpt-3.5-turbo"
            for qid, it in items.items():
                for s_i, s in enumerate(it.get("sentences", [])):
                    if not s.get("citations") or s.get("sentence_recall_score") not in (0, 1):
                        continue
                    srcs = [f'{c["title"]}\n{c["text"]}' for c in s["citations"]]
                    yield row("alce", part, genre, qid, f"alce:{fname}:{qid}", it["question"], s["text"], srcs,
                              s["sentence_recall_score"] == 1, generator)


def memerag(raw):
    for line in open(raw / RAW_FILES["memerag"][0], encoding="utf-8"):
        x = json.loads(line)
        srcs = [c["text"] for c in x["context"]]
        for s in x["answer"]:
            lab = s.get("factuality")
            if lab not in ("Supported", "Not Supported"):
                continue
            yield row("memerag", "en", "encyclopedia", str(x["query_id"]), f"memerag:en:{x['query_id']}",
                      x["query"], s["sentence"], srcs, lab == "Supported", None)


def main(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    target_file, manifest_file = out / "supp_qa_20261122.jsonl", out / "supp_qa_20261122.manifest.json"
    for p in (target_file, manifest_file):
        if p.exists():
            sys.exit(f"refusing to overwrite {p}")
    groups, dropped = defaultdict(list), Counter()
    for r in [*hagrid(raw), *alce(raw), *memerag(raw)]:
        if not r["summary"]:
            dropped["empty_target"] += 1
            continue
        groups[(r["dataset"], r["query"], r["summary"], tuple(r["sources"]))].append(r)
    rows = []
    for key, rs in groups.items():
        if len({r["faithful"] for r in rs}) > 1:
            dropped["conflicting_duplicate"] += len(rs)
            continue
        dropped["merged_duplicate"] += len(rs) - 1
        r = dict(rs[0])
        r["id"] = f'{r["dataset"]}:{sha(*map(str, key[1:3]), *key[3])}'
        src_text = "\n\n".join(r["sources"])
        r["ref_tokens"] = {"sources": ntok(src_text), "summary": ntok(r["summary"])}
        r["level"] = f'{r["genre"]}|{bin_of(r["ref_tokens"]["sources"])}'
        rows.append(r)
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    rows.sort(key=lambda r: (r["genre"], r["ref_tokens"]["sources"], r["id"]))
    with open(target_file, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = Counter((r["dataset"], r["subset"] if r["dataset"] != "hagrid" else "dev+train", r["genre"], r["faithful"])
                 for r in rows)
    manifest = {
        "targets": len(rows),
        "unfaithful": sum(not r["faithful"] for r in rows),
        "by_dataset": {f"{d}|{s}|{g}": {"supported": by[(d, s, g, True)], "unsupported": by[(d, s, g, False)]}
                       for d, s, g in sorted({k[:3] for k in by})},
        "by_genre": dict(Counter(r["genre"] for r in rows)),
        "levels": dict(Counter(r["level"] for r in rows)),
        "source_tokens_max": max(r["ref_tokens"]["sources"] for r in rows),
        "dropped": dict(dropped),
    }
    manifest_file.write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
