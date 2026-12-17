"""Audit isolated candidate releases; never write the frozen benchmark."""
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

PROJECT = Path(__file__).resolve().parents[1]
SURVEY = PROJECT / "docs/dataset_survey_20261006"
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(SURVEY / "sources/tokenizer_cache"))
ENC = tiktoken.get_encoding("cl100k_base")
csv.field_size_limit(sys.maxsize)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def norm(text):
    return " ".join(text.split())


def token_count(text):
    return len(ENC.encode_ordinary(text))


def length_bin(n, limits, names):
    return names[sum(n > x for x in limits)]


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def tofu_sources(root):
    ids = json.loads((root / "raw/tofu/document_ids_dev_test_split.json").read_text())
    want = {s: set(ids["dev"][s]) | set(ids["test"][s]) for s in ("mediasum", "meetingbank")}
    cache = SURVEY / "sources/data"
    out, seen = {}, Counter()
    for line in (cache / "nbroad__mediasum/test.json").open():
        if line.strip():
            r = json.loads(line)
            if r["id"] in want["mediasum"]:
                assert len(r["speaker"]) == len(r["utt"]), "Speaker/utterance mismatch"
                key = ("mediasum", r["id"])
                out[key] = "\n".join(f"{s}: {u}" for s, u in zip(r["speaker"], r["utt"])).strip()
                seen[key] += 1
    for r in csv.DictReader((cache / "lytang__MeetingBank-transcript/test.csv").open()):
        if r["meeting_id"] in want["meetingbank"]:
            key = ("meetingbank", r["meeting_id"])
            out[key] = r["source"]
            seen[key] += 1
    assert max(seen.values()) == 1
    assert len(out) == sum(len(x) for x in want.values()) == 100
    return out, ids


def collect(root):
    records, problems, extra = [], [], {}
    source_file = root / "story_sources.json"
    story_sources = json.loads(source_file.read_text()) if source_file.exists() else {}
    review_file = root / "story_source_review.json"
    reviews = json.loads(review_file.read_text()) if review_file.exists() else {}
    for split, filename in (("dev", "val"), ("test", "test")):
        for index, line in enumerate((root / f"raw/story/data/{filename}.jsonl").read_text().splitlines()):
            if not line.strip():
                continue
            r = json.loads(line)
            assert type(r["factual"]) is int and r["factual"] in (0, 1)
            key = r["source"] + ":" + str(r["text_id"])
            restored = story_sources.get(key, {})
            review = reviews.get(key, {})
            text = restored.get("text") if review.get("usable_for_descriptive_body_tokens") else None
            records.append(dict(dataset="Story-SumEval", subset=r["source"], split=split,
                                record_id=f"story:{split}:{index}", original_id=r["id"],
                                source_group=key, generator=r["system_id"], faithful=r["factual"],
                                summary=r["summary"], source=text, query="", error_types=[],
                                annotation_units=None, labels_complete=True,
                                source_status=review.get("review_status", restored.get("status", "unresolved"))))
    sources, ids = tofu_sources(root)
    for subset in ("mediasum", "meetingbank"):
        for split in ("dev", "test"):
            groups = defaultdict(list)
            path = root / f"raw/tofu/factual_consistency/{subset}_factual_eval_{split}.csv"
            rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
            types = Counter()
            for r in rows:
                groups[(r["doc_id"], r["topic"], r["model_name"])].append(r)
                if r["sent_label"].strip().lower() == "no":
                    types.update(t.strip() for t in r["type"].split(",") if t.strip())
            extra[f"{subset}:{split}"] = dict(sentence_rows=len(rows), summary_groups=len(groups),
                                               labels=dict(Counter(r["sent_label"] for r in rows)),
                                               error_types=dict(types))
            for index, ((doc_id, topic, model), group) in enumerate(groups.items()):
                group.sort(key=lambda r: int(r["sent_idx"]))
                positions = [int(r["sent_idx"]) for r in group]
                labels = [r["sent_label"].strip().lower() for r in group]
                known = set(labels) <= {"yes", "no"}
                contiguous = positions == list(range(1, len(group) + 1))
                valid_doc = doc_id in ids[split][subset]
                complete = known and contiguous and valid_doc and all(r["summ_sent"].strip() for r in group)
                rec_id = f"tofu:{subset}:{split}:{index}"
                if not complete:
                    problems.append(dict(record_id=rec_id, indices=positions, labels=labels,
                                         doc_in_official_split=valid_doc))
                records.append(dict(dataset="TofuEval", subset=subset, split=split,
                                    record_id=rec_id, original_id="", source_group=f"{subset}:{doc_id}",
                                    generator=model, faithful=int("no" not in labels) if complete else None,
                                    summary=" ".join(r["summ_sent"] for r in group),
                                    source=sources.get((subset, doc_id)), query=topic,
                                    error_types=sorted({t.strip() for r in group if r["sent_label"].lower() == "no"
                                                        for t in r["type"].split(",") if t.strip()}),
                                    annotation_units=len(group), labels_complete=bool(complete),
                                    source_status="restored_cached_author_id_route"))
    return records, problems, extra


def describe(values):
    values = sorted(v for v in values if v is not None)
    return dict(n=len(values), min=values[0], max=values[-1],
                mean=round(sum(values)/len(values), 2),
                p50=values[(len(values)-1)//2], p90=values[(9*len(values)+9)//10-1]) if values else None


def main():
    root = Path(sys.argv[1])
    records, problems, extra = collect(root)
    rows, payload, triage = [], [], []
    for r in records:
        source = r["source"]
        s_tokens = token_count(source) if source is not None else None
        y_tokens = token_count(r["summary"])
        item = {k: v for k, v in r.items() if k not in ("source", "summary", "query", "error_types")}
        item.update(source_tokens=s_tokens, summary_tokens=y_tokens, query_tokens=token_count(r["query"]),
                    source_sha256=sha(norm(source)) if source is not None else "",
                    summary_sha256=sha(norm(r["summary"])),
                    source_bin=length_bin(s_tokens,(512,1024,2048,4096,8192),
                                          ("<=512","512-1K","1-2K","2-4K","4-8K",">8K")) if s_tokens is not None else "unknown",
                    summary_bin=length_bin(y_tokens,(64,128,256),("<=64","64-128","128-256",">256")),
                    error_types=";".join(r["error_types"]))
        rows.append(item)
        payload.append(r)
        if y_tokens <= 6 or re.search(r"copyright|encore presentation|cnn\s*\d", r["summary"], re.I):
            triage.append(dict(record_id=r["record_id"],dataset=r["dataset"],split=r["split"],
                               source_group=r["source_group"],faithful=r["faithful"],
                               summary=r["summary"],reason="short_or_boilerplate_candidate_not_auto_exclusion"))
    totals, cells, duplicates, conflicts = [], [], [], []
    for dataset in ("Story-SumEval", "TofuEval"):
        all_rows = [r for r in rows if r["dataset"] == dataset]
        for split in ("dev", "test", "ALL"):
            selected = [r for r in all_rows if split == "ALL" or r["split"] == split]
            totals.append(dict(dataset=dataset, split=split, rows=len(selected),
                               labels=dict(Counter(str(r["faithful"]) for r in selected)),
                               source_groups=len({r["source_group"] for r in selected}),
                               unique_sources_restored=len({r["source_sha256"] for r in selected if r["source_sha256"]}),
                               source_tokens=describe([r["source_tokens"] for r in selected]),
                               summary_tokens=describe([r["summary_tokens"] for r in selected]),
                               summary_le6=sum(r["summary_tokens"] <= 6 for r in selected),
                               source_gt16k=sum(r["source_tokens"] is not None and r["source_tokens"] > 16384 for r in selected)))
            for axes in (("source_bin",),("summary_bin",),("source_bin","summary_bin")):
                groups = defaultdict(list)
                for r in selected:
                    groups[tuple(r[x] for x in axes)].append(r)
                for dims, values in groups.items():
                    f = sum(r["faithful"] == 1 for r in values)
                    u = sum(r["faithful"] == 0 for r in values)
                    n_groups = len({r["source_group"] for r in values})
                    cells.append(dict(dataset=dataset, split=split, axes="+".join(axes),
                                      source_bin=dict(zip(axes,dims)).get("source_bin","ALL"),
                                      summary_bin=dict(zip(axes,dims)).get("summary_bin","ALL"),
                                      rows=len(values),faithful=f,unfaithful=u,source_groups=n_groups,
                                      provisional_count_eligible=f>=20 and u>=20 and n_groups>=10 and "unknown" not in dims))
        groups = defaultdict(list)
        for r in all_rows:
            groups[(r["source_group"], r["summary_sha256"])].append(r)
        for key, values in groups.items():
            if len(values) > 1:
                duplicate = dict(dataset=dataset,source_group=key[0],summary_sha256=key[1],
                                 record_ids=[r["record_id"] for r in values],
                                 labels=[r["faithful"] for r in values],splits=[r["split"] for r in values])
                duplicates.append(duplicate)
                if len({r["faithful"] for r in values}) > 1:
                    conflicts.append(duplicate)
    split_overlap = {}
    for dataset in ("Story-SumEval", "TofuEval"):
        dev = {r["source_group"] for r in rows if r["dataset"] == dataset and r["split"] == "dev"}
        test = {r["source_group"] for r in rows if r["dataset"] == dataset and r["split"] == "test"}
        shared = dev & test
        split_overlap[dataset] = dict(groups=sorted(shared),
                                     affected_dev=sum(r["dataset"] == dataset and r["split"] == "dev" and r["source_group"] in shared for r in rows),
                                     affected_test=sum(r["dataset"] == dataset and r["split"] == "test" and r["source_group"] in shared for r in rows))
    write_csv(root / "samples.csv", rows)
    write_csv(root / "coverage.csv", cells)
    write_csv(root / "triage.csv", triage)
    with (root / "audit_payload.jsonl").open("w") as f:
        for r in payload:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    report = dict(tokenizer="cl100k_base", tiktoken_version=importlib.metadata.version("tiktoken"),
                  totals=totals, raw_tofu=extra, annotation_problems=problems,
                  split_source_overlap=split_overlap, duplicate_source_summary=duplicates,
                  conflicting_source_summary_labels=conflicts)
    (root / "audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ("raw_tofu","duplicate_source_summary","conflicting_source_summary_labels")},ensure_ascii=False))


if __name__ == "__main__":
    main()
