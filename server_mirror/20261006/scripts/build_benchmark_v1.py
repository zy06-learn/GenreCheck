"""Build benchmark_v1: summary-level binary faithfulness data with a frozen dev/test split.

Rules (decided 2026-10-06):
- One gold per summary: faithful iff no annotated unit is unsupported by the given source(s).
  RAGTruth: any hallucination span (all four types, implicit_true included) -> unfaithful.
  UniSumEval: any sentence label 1 -> unfaithful; failed generations without gold excluded.
  DiverseSumm-LongFormFact: any sentence label 0 -> unfaithful (release `faithfulness` mean ignored).
  ScreenEval: any sentence agg_label false (3-annotator majority) -> unfaithful.
  DiverSumm: native summary-level majority label (1 faithful, 0 unfaithful).
- Scope: reference content tokens <= 32,768 (tiktoken 0.12.0 cl100k_base, encode_ordinary,
  compact JSON {sources, query, summary}; same serialization as the dataset survey).
- Split by source group (normalized text hash of all sources), stratified by dataset x subset x
  length stratum of the group's longest input; 20% of groups to dev by a seeded hash order
  (subset is part of the stratum because subsets differ strongly in unfaithful rate).
  RAGTruth keeps its official test; its dev is drawn from the official train with the same
  dev:test group ratio (1:4) per stratum. Sources overlapping across datasets stay on one side.
No model is run; labels are read, never edited.
"""
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("~/projects/summary-verification-benchmark")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "data/tokenizer_cache"))
import tiktoken  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "data/benchmark_v1"
SEED, DEV_FRACTION, MAX_TOKENS = "svb-benchmark-v1-20261006", 0.20, 32768
BINS = [(2048, "<=2K"), (8192, "2-8K"), (32768, "8-32K")]
# Containment overlaps found by the dataset survey (RAGTruth response index, UniSumEval record index).
RAGTRUTH_UNISUMEVAL_OVERLAPS = [(642, 1), (2802, 3)]
ENC = tiktoken.get_encoding("cl100k_base")
csv.field_size_limit(sys.maxsize)


def tok(text):
    return len(ENC.encode_ordinary(text))


def sha(text, n=None):
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return h[:n] if n else h


def norm_hash(sources):
    return sha(re.sub(r"[^\w]", "", "\n\n".join(sources).lower()), 16)


def length_bin(n):
    return next(name for bound, name in BINS if n <= bound) if n <= MAX_TOKENS else ">32K"


def record(dataset, subset, record_id, sources, summary, faithful, rule, raw, units, generator, split=None):
    payload = json.dumps({"sources": sources, "query": None, "summary": summary}, ensure_ascii=False, separators=(",", ":"))
    content = tok(payload)
    return {"id": f"{dataset}:{record_id}", "dataset": dataset, "subset": subset, "record_id": str(record_id),
            "sources": sources, "query": None, "summary": summary, "faithful": bool(faithful),
            "label_rule": rule, "raw_label": raw, "unit_labels": units, "generator": generator,
            "source_group": norm_hash(sources),
            "ref_tokens": {"content": content, "sources": tok("\n\n".join(sources)), "summary": tok(summary),
                           "members": [tok(s) for s in sources]},
            "length_bin": length_bin(content), "split": split}


def load():
    rows = []
    for i, r in enumerate(map(json.loads, open(DATA / "repos/DISL-Lab__UniSumEval-v1.0/data/unisumeval_faithfulness.jsonl"))):
        if r["summary_success_state"] != "success" or r["fact_verification_label"] is None:
            continue
        units = [{"text": s, "unfaithful": lab == 1, "error_type": et}
                 for s, lab, et in zip(r["sentences"], r["fact_verification_label"], r["fact_verification_error_type"])]
        rows.append(record("UniSumEval", r["source"], i, [r["input_context"]], r["summary"],
                           not any(v == 1 for v in r["fact_verification_label"]), "any_sentence_label_1",
                           r["fact_verification_label"], units, r["model"]))
    src = {r["source_id"]: r for r in map(json.loads, open(DATA / "repos/ParticleMedia__RAGTruth/dataset/source_info.jsonl"))}
    for i, r in enumerate(map(json.loads, open(DATA / "repos/ParticleMedia__RAGTruth/dataset/response.jsonl"))):
        s = src[r["source_id"]]
        if s["task_type"].lower() != "summary":
            continue
        spans = [{k: l[k] for k in ("start", "end", "text", "label_type", "implicit_true")} for l in r["labels"]]
        rec = record("RAGTruth-Summary", s["source"], i, [s["source_info"]], r["response"], not r["labels"],
                     "any_hallucination_span", spans, spans, r["model"], split="test" if r["split"] == "test" else None)
        rec.update(official_split=r["split"], quality=r["quality"], ragtruth_source_id=r["source_id"])
        rows.append(rec)
    for i, r in enumerate(csv.DictReader(open(DATA / "repos/HJZnlp__Infuse/DiverSumm.csv", encoding="utf-8-sig"))):
        docs = [d.strip() for d in r["doc"].split("|||||") if d.strip()] if r["origin"] == "multinews" else [r["doc"]]
        rows.append(record("DiverSumm", r["origin"], i, docs, r["summary"], r["label"] == "1",
                           "native_summary_majority_label", r["label"], None, r["model_name"]))
    for i, r in enumerate(map(json.loads, open(DATA / "repos/meetdavidwan__longformfact/data/metric_benchmark/diversesumm.jsonl"))):
        units = [{"text": s, "unfaithful": lab == 0} for s, lab in zip(r["summary_sentence"], r["faithfulness_sentence"])]
        rows.append(record("DiverseSumm-LongFormFact", r.get("dataset_name") or "news", i, list(r["documents"]), r["summary"],
                           all(v == 1 for v in r["faithfulness_sentence"]), "any_sentence_label_0",
                           r["faithfulness_sentence"], units, r["model"]))
    se = json.load(open(DATA / "files/screeneval/screen_eval.json"))
    groups = defaultdict(list)
    for k in sorted(se["convo_id"], key=int):
        groups[(se["convo_id"][k], se["summary_id"][k])].append(k)
    for (convo, model), keys in groups.items():
        summary = re.sub(r"</?mark>|<\\mark>", "", se["annotated_summary"][keys[0]]).strip()
        units = [{"text": se["inferred_summary"][k], "unfaithful": not se["agg_label"][k], "agreement": se["agreement"][k]} for k in keys]
        assert all(u["text"].strip()[:40] in summary for u in units), (convo, model)
        rows.append(record("ScreenEval", "tv_transcripts", f"{convo}:{model}", [se["original_convo"][keys[0]]], summary,
                           all(se["agg_label"][k] for k in keys), "any_sentence_majority_inconsistent",
                           [se["agg_label"][k] for k in keys], units, model))
    return rows


def order(group):
    return sha(SEED + group)


def main():
    rows = load()
    excluded = Counter(r["dataset"] for r in rows if r["length_bin"] == ">32K")
    rows = [r for r in rows if r["length_bin"] != ">32K"]
    by_group = defaultdict(list)
    for r in rows:
        by_group[(r["dataset"], r["source_group"])].append(r)
    assert all(len({x["subset"] for x in rs}) == 1 for rs in by_group.values())
    stratum = {g: (rs[0]["subset"], next(name for bound, name in BINS if max(x["ref_tokens"]["content"] for x in rs) <= bound))
               for g, rs in by_group.items()}
    # Overlapping sources: keep both datasets on the same side of the split.
    rid = {(r["dataset"], r["record_id"]): r for r in rows}
    pinned_test, banned_dev = set(), set()
    for rag_i, uni_i in RAGTRUTH_UNISUMEVAL_OVERLAPS:
        rag, uni = rid[("RAGTruth-Summary", str(rag_i))], rid[("UniSumEval", str(uni_i))]
        if rag["official_split"] == "test":
            pinned_test.add(("UniSumEval", uni["source_group"]))
        else:
            banned_dev.add(("RAGTruth-Summary", rag["source_group"]))
    # RAGTruth: official test fixed; dev from train, dev:test = 1:4 groups per stratum.
    rag_test = Counter(stratum[g] for g in by_group if g[0] == "RAGTruth-Summary" and by_group[g][0]["split"] == "test")
    pool = defaultdict(list)
    for g, rs in by_group.items():
        if g[0] == "RAGTruth-Summary" and rs[0]["official_split"] == "train" and g not in banned_dev \
                and all(x["quality"] == "good" for x in rs):
            pool[stratum[g]].append(g)
    assert not {g for g in by_group if g[0] == "RAGTruth-Summary" and {x["official_split"] for x in by_group[g]} == {"train", "test"}}
    for st, n_test in rag_test.items():
        for g in sorted(pool[st], key=lambda g: order(g[1]))[:round(n_test * DEV_FRACTION / (1 - DEV_FRACTION))]:
            for x in by_group[g]:
                x["split"] = "dev"
    # Other datasets: 20% of source groups per stratum to dev.
    strata = defaultdict(list)
    for g in by_group:
        if g[0] != "RAGTruth-Summary":
            strata[(g[0], stratum[g])].append(g)
    for key, groups in strata.items():
        free = sorted((g for g in groups if g not in pinned_test), key=lambda g: order(g[1]))
        dev = set(free[:round(len(groups) * DEV_FRACTION)])
        for g in groups:
            for x in by_group[g]:
                x["split"] = "dev" if g in dev else "test"
    final = [r for r in rows if r["split"] in ("dev", "test")]
    # Checks against the dataset audit and leakage rules.
    test_counts = Counter(r["dataset"] for r in final if not (r["dataset"] == "RAGTruth-Summary" and r["split"] == "dev"))
    unf = Counter(r["dataset"] for r in final if not r["faithful"] and not (r["dataset"] == "RAGTruth-Summary" and r["split"] == "dev"))
    expect = {"RAGTruth-Summary": (900, 204), "UniSumEval": (1828, 441), "DiverseSumm-LongFormFact": (377, 88),
              "DiverSumm": (560, 366), "ScreenEval": (153, 82)}
    for ds, (n, k) in expect.items():
        assert (test_counts[ds], unf[ds]) == (n, k), (ds, test_counts[ds], unf[ds])
    sides = defaultdict(set)
    for r in final:
        sides[r["source_group"]].add(r["split"])
    assert all(len(v) == 1 for v in sides.values()), "a source appears in both dev and test"
    assert all(r["sources"] and all(s.strip() for s in r["sources"]) and r["summary"].strip() for r in final)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"rules": __doc__.strip(), "seed": SEED, "dev_fraction": DEV_FRACTION, "max_tokens": MAX_TOKENS,
             "excluded_over_32k": dict(excluded), "pinned_overlap_groups_to_test": len(pinned_test),
             "ragtruth_train_groups_banned_from_dev": len(banned_dev), "cells": []}
    cell = defaultdict(lambda: {"rows": 0, "groups": set(), "unfaithful": 0})
    for r in final:
        for key in ((r["dataset"], r["split"], r["length_bin"]), (r["dataset"], r["split"], "ALL"), ("ALL", r["split"], r["length_bin"]), ("ALL", r["split"], "ALL")):
            c = cell[key]
            c["rows"] += 1
            c["groups"].add(r["source_group"])
            c["unfaithful"] += not r["faithful"]
    for (ds, sp, bn), c in sorted(cell.items()):
        stats["cells"].append({"dataset": ds, "split": sp, "length_bin": bn, "rows": c["rows"], "source_groups": len(c["groups"]),
                               "unfaithful": c["unfaithful"], "unfaithful_rate": round(c["unfaithful"] / c["rows"], 4)})
    files = {}
    for sp in ("dev", "test"):
        path = OUT / f"{sp}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in sorted((r for r in final if r["split"] == sp), key=lambda r: (r["dataset"], r["id"])):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[path.name] = sha(path.read_text(encoding="utf-8"))
    inputs = ["repos/DISL-Lab__UniSumEval-v1.0/data/unisumeval_faithfulness.jsonl", "repos/ParticleMedia__RAGTruth/dataset/response.jsonl",
              "repos/ParticleMedia__RAGTruth/dataset/source_info.jsonl", "repos/HJZnlp__Infuse/DiverSumm.csv",
              "repos/meetdavidwan__longformfact/data/metric_benchmark/diversesumm.jsonl", "files/screeneval/screen_eval.json"]
    manifest = {"outputs_sha256": files, "script_sha256": sha(Path(__file__).read_text()),
                "inputs_sha256": {p: hashlib.sha256((DATA / p).read_bytes()).hexdigest() for p in inputs},
                "tokenizer": {"tiktoken": tiktoken.__version__, "encoding": "cl100k_base"}}
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n")
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for c in stats["cells"]:
        if c["length_bin"] == "ALL" or c["dataset"] == "ALL":
            print(c)


if __name__ == "__main__":
    main()
