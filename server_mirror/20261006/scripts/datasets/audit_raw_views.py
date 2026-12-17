"""Descriptive audit of the raw views (data/datasets_raw_20261008/*.jsonl); no labels are converted.

Per dataset: records, documents, completeness (source text present, empty summaries, exact duplicates),
generators, subsets, splits, documents per record, cl100k token lengths of source (sources joined by a blank
line) and summary, and the value distribution of every low-cardinality leaf field inside `annotation`
(paths with list indices collapsed to []), which shows each release's own label vocabulary.
Output: data/datasets_raw_20261008/AUDIT.json (copied to docs/ for the inventory report).
"""
import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

RAW = Path(os.environ.get("RAW_OUT", "~/projects/summary-verification-benchmark/data/datasets_raw_20261008"))
ENC = tiktoken.get_encoding("cl100k_base")


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))] if v else None


def leaves(x, path, out):
    if isinstance(x, dict):
        for k, v in x.items():
            leaves(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(x, list):
        for v in x:
            leaves(v, f"{path}[]", out)
    elif isinstance(x, (str, int, float, bool)) or x is None:
        if isinstance(x, str) and len(x) > 60:
            return  # free text (explanations, notes), not a label
        out[path][x if not isinstance(x, float) else round(x, 3)] += 1


def summarize(stats):
    return {"n": len(stats), "median": statistics.median(stats), "p10": pct(stats, 0.1), "p90": pct(stats, 0.9),
            "max": max(stats)} if stats else None


def audit(path):
    rows = [json.loads(l) for l in open(path)]
    src_tok, sum_tok, ndocs = [], [], []
    dup, pairs, docs = Counter(), set(), set()
    leaf = defaultdict(Counter)
    for r in rows:
        text = "\n\n".join(r["sources"]) if r["sources"] else None
        if text:
            src_tok.append(len(ENC.encode_ordinary(text)))
            ndocs.append(len(r["sources"]))
        summ = r["summary"] or ""
        sum_tok.append(len(ENC.encode_ordinary(summ)) if summ else 0)
        key = hashlib.sha1(((text or "") + "\x00" + summ).encode()).hexdigest()
        dup[key] += 1
        docs.add(r["doc_id"] or (hashlib.sha1(text.encode()).hexdigest() if text else None))
        leaves(r["annotation"], "", leaf)
    labels = {p: dict(c.most_common(12)) for p, c in leaf.items() if 1 < len(c) <= 30 or (len(c) == 1 and sum(c.values()) > 1)}
    return {
        "records": len(rows),
        "documents": len(docs - {None}),
        "with_source": sum(r["sources"] is not None for r in rows),
        "source_status": dict(Counter(r["source_status"] for r in rows)),
        "empty_summaries": sum(not (r["summary"] or "").strip() for r in rows),
        "duplicate_source_summary_records": sum(c - 1 for c in dup.values() if c > 1),
        "generators": len({r["generator"] for r in rows} - {None}),
        "generator_counts": dict(Counter(r["generator"] for r in rows).most_common(15)),
        "subsets": dict(Counter(r["subset"] for r in rows).most_common(15)),
        "splits": dict(Counter(r["split"] for r in rows)),
        "with_query": sum(bool(r["query"]) for r in rows),
        "docs_per_record": dict(Counter(ndocs).most_common(8)),
        "source_tokens": summarize(src_tok),
        "summary_tokens": summarize([t for t in sum_tok if t]),
        "annotation_fields": labels,
    }


def main():
    out = {}
    for p in sorted(RAW.glob("*.jsonl")):
        out[p.stem] = a = audit(p)
        s, m = a["source_tokens"] or {}, a["summary_tokens"] or {}
        print(f"{p.stem:26} rec {a['records']:6} docs {a['documents']:6} src {a['with_source']:6} dup {a['duplicate_source_summary_records']:4} "
              f"empty {a['empty_summaries']:3} gen {a['generators']:3} | src med {s.get('median')} p90 {s.get('p90')} max {s.get('max')} | sum med {m.get('median')}")
    (RAW / "AUDIT.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
