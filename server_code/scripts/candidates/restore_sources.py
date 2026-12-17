"""Restore source documents that candidate releases reference only by ID (2026-10-08).

Koh22 (EMNLP 2022): GovReport documents by report id (launch/gov_report, plain_text) and arXiv papers by
article id (Cohan et al. arxiv-dataset.zip, article_text sentences joined by spaces).

LCFO: the release gives, for every source, the character bounds of its paragraphs (the Wikipedia subset, which
ships its text, satisfies len(text) == last bound and single "\n" separators). A candidate document from a public
corpus is accepted only if, after mapping its paragraph separators to "\n", every paragraph has exactly the
recorded length. Matching is by this length signature, so it does not depend on what the LCFO item ids index.

Output: <CAND_RAW>/restored/{koh22,lcfo}.json plus restore_report.json (what matched, what did not).
"""
import ast
import bz2
import io
import json
import os
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

PROJECT = Path(os.environ.get("SVB_ROOT", "~/projects/summary-verification-benchmark"))
RAW = Path(os.environ.get("CAND_RAW", PROJECT / "data/candidates_20261007"))
SURVEY = PROJECT / "data/survey_sources_20261006"
OUT = RAW / "restored"
OUT.mkdir(exist_ok=True)
report = {}


def load_rows(path):
    text = Path(path).read_text()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    return [x for s in rows for x in s] if rows and isinstance(rows[0], list) else rows


def govreport_docs():
    docs = {}
    for p in sorted((RAW / "hf_parquet/launch__gov_report/plain_text").rglob("*.parquet")):
        for r in pq.read_table(p, columns=["id", "document"]).to_pylist():
            docs[r["id"]] = r["document"]
    return docs


# ------------------------------------------------------------------ Koh22
koh = load_rows(RAW / "repos/huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization/"
                     "robust_long_abstractive_human_annotation_dataset.jsonl")
want = defaultdict(set)
for r in koh:
    want[r["dataset"]].add(r["dataset_id"])
gov = govreport_docs()
restored = {}
for did in want["GovReport"]:
    rid = did[3:]  # "ID_GAO-19-329" -> "GAO-19-329"
    for key in (f"GAO_{rid}", f"CRS_{rid}"):
        if key in gov:
            restored[f"GovReport:{did}"] = gov[key]
arxiv_zip = RAW / "direct/cohan_arxiv/arxiv-dataset.zip"
if arxiv_zip.exists():
    targets = {did[3:]: did for did in want["arXiv"]}
    id_re = re.compile(r'"article_id":\s*"([^"]+)"')
    with zipfile.ZipFile(arxiv_zip) as z:
        for name in ("arxiv-dataset/test.txt", "arxiv-dataset/val.txt", "arxiv-dataset/train.txt"):
            for raw in z.open(name):  # 14 GB train file: parse JSON only for wanted ids
                m = id_re.search(raw[:200].decode("utf-8", "replace"))
                if m and m.group(1) in targets:
                    r = json.loads(raw)
                    restored[f"arXiv:{targets[r['article_id']]}"] = " ".join(r["article_text"])
            if all(f"arXiv:{d}" in restored for d in targets.values()):
                break
report["koh22"] = {"wanted": {k: len(v) for k, v in want.items()}, "restored": len(restored),
                   "missing": sorted(f"{k}:{d}" for k, v in want.items() for d in v if f"{k}:{d}" not in restored),
                   "arxiv_zip_present": arxiv_zip.exists()}
(OUT / "koh22.json").write_text(json.dumps(restored))

# ------------------------------------------------------------------ LCFO
src = pq.read_table(next(RAW.glob("hf/facebook__LCFO/*/data/source_data.parquet"))).to_pylist()
targets = {}
for r in src:
    if r["source_text"]:
        continue
    b = r["src_paragraph_bounds"]
    b = ast.literal_eval(b) if isinstance(b, str) else b
    targets[(r["subset"], r["item_id"])] = [(s, e) for s, e in b]


def fit(text, bounds):
    """Return text re-split at the recorded bounds if it has the same length and separators sit on whitespace."""
    if text is None or len(text) != bounds[-1][1]:
        return None
    chars = list(text)
    for (s1, e1), (s2, _) in zip(bounds, bounds[1:]):
        gap = text[e1:s2]
        if not gap.isspace() and gap != "":
            return None
        chars[e1:s2] = "\n" * (s2 - e1)  # LCFO separators are "\n"
    return "".join(chars)


by_len = defaultdict(list)
for key, bounds in targets.items():
    by_len[bounds[-1][1]].append(key)


def candidates():
    """(corpus name, text) for every public document that may be an LCFO source."""
    for doc in gov.values():
        yield "govreport", doc
    for split in ("train", "dev", "test"):
        p = RAW / f"repos/nyu-mll__SQuALITY/data/v1-3/txt/{split}.jsonl"
        if p.exists():
            for line in p.open():
                yield "squality", json.loads(line)["document"]
    xlsum = SURVEY / "GEM__xlsum/data/english_XLSum_v2.0.tar.bz2"
    if xlsum.exists():
        with tarfile.open(xlsum, "r:bz2") as tar:
            for m in tar.getmembers():
                if m.name.endswith(".jsonl"):
                    for line in io.TextIOWrapper(tar.extractfile(m), encoding="utf-8"):
                        yield "xlsum", json.loads(line)["text"]


lcfo = {}
seen_corpora = defaultdict(int)
for corpus, text in candidates():
    seen_corpora[corpus] += 1
    for variant in {text, text.strip()}:
        for key in by_len.get(len(variant), []):
            if key in lcfo:
                continue
            fitted = fit(variant, targets[key])
            if fitted is not None:
                lcfo[key] = fitted
report["lcfo"] = {"targets": len(targets), "restored": len(lcfo), "corpora_scanned": dict(seen_corpora),
                  "restored_by_subset": {s: sum(k[0] == s for k in lcfo) for s in sorted({k[0] for k in targets})},
                  "targets_by_subset": {s: sum(k[0] == s for k in targets) for s in sorted({k[0] for k in targets})}}
(OUT / "lcfo.json").write_text(json.dumps({f"{s}:{i}": t for (s, i), t in lcfo.items()}))
(OUT / "restore_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
