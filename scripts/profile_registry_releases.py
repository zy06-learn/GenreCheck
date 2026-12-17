"""Validate downloads and profile native release rows, retaining annotation units."""
import collections
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(sys.argv[1])
PROJECT = ROOT.parent.parent
csv.field_size_limit(10 ** 9)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def text(v):
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return " ".join(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) for x in v)
    return ""


def load_rows(p):
    # FineSumFact publishes JSONL with a .json extension.
    with p.open() as f:
        first = f.readline()
        if first.lstrip().startswith("["):
            f.seek(0)
            yield from json.load(f)
        else:
            yield json.loads(first)
            for line in f:
                if line.strip():
                    yield json.loads(line)


def profile(name, rows, path, doc_key=None, summary_key=None, label_keys=()):
    fields = set()
    labels = {k: collections.Counter() for k in label_keys}
    docs, summaries, pairs, ids = set(), set(), set(), set()
    n = complete = 0
    samples = []
    for r in rows:
        n += 1
        fields.update(r)
        summary_value = ([x["sentence"] for x in r["summary_sentences"]]
                         if summary_key == "summary_sentences[*].sentence" else r.get(summary_key))
        d, s = text(r.get(doc_key)), text(summary_value)
        complete += bool(d.strip() and s.strip())
        dh = hashlib.sha256(d.encode()).hexdigest() if d.strip() else None
        sh = hashlib.sha256(s.encode()).hexdigest() if s.strip() else None
        if dh:
            docs.add(dh)
        if sh:
            summaries.add(sh)
        if dh and sh:
            pairs.add((dh, sh))
        if r.get("ID"):
            ids.add(r["ID"])
        for k, counter in labels.items():
            v = r.get(k)
            if isinstance(v, list):
                counter.update(str(x) for x in v)
            else:
                counter[str(v)] += 1
        if len(samples) < 2:
            samples.append(r)
    return dict(dataset=name, path=str(path), raw_rows=n, fields=sorted(fields),
                document_field=doc_key, summary_field=summary_key, label_fields=list(label_keys),
                nonempty_source_summary_rows=complete if doc_key and summary_key else None,
                exact_source_texts=len(docs) if doc_key else None,
                exact_summary_texts=len(summaries) if summary_key else None,
                exact_doc_summary_pairs=len(pairs) if doc_key and summary_key else None,
                unique_ID_values=len(ids) if ids else None,
                label_distributions={k: dict(v) for k, v in labels.items()}, native_samples=samples)


def main():
    manifest = json.loads((ROOT / "acquisition_manifest.json").read_text())
    checks = []
    profiles = []
    for item in manifest["files"]:
        if item["status"] == "failed":
            continue
        p = Path(item["path"])
        valid = p.stat().st_size == item["bytes"] and sha(p) == item["sha256"]
        assert valid, str(p)
        checks.append(dict(path=str(p), sha256=item["sha256"], valid=valid))
        if p.suffix == ".parquet":
            rows = pq.read_table(p).to_pylist()
            if "SummaCoz" in str(p):
                keys = ("article", "summary", ("label", "dataset"))
            else:
                keys = ("context", "summary", ("label", "dataset_name", "benchmark_origin"))
            profiles.append(profile(item["dataset"], rows, p, *keys))
        elif p.name == "TreatFact.csv":
            with p.open(newline="") as f:
                profiles.append(profile("TreatFact", csv.DictReader(f), p, "Abstract", "Summary",
                    ("What is the overall factuality score", "reviewer")))
        elif "microsoft__DeFacto" in str(p) and p.suffix == ".jsonl":
            with p.open() as f:
                profiles.append(profile("DeFacto", (json.loads(l) for l in f if l.strip()), p,
                                        "article", "candidate", ("has_error",)))
        elif p.name.startswith("mturk_"):
            with p.open() as f:
                rows = [json.loads(l) for l in f if l.strip()]
            profiles.append(profile("QAGS", rows, p, "article", "summary_sentences[*].sentence", ()))
        elif p.name == "human_annotations_sentence.json":
            profiles.append(profile("FRANK-native", json.loads(p.read_text()), p, "article", "summary", ()))
        elif p.name == "machine_label_train.json":
            rows = load_rows(p)
            profiles.append(profile("FineSumFact-Machine", rows, p, "document", "model_summary", ("source", "pred_general_factuality_labels")))
        elif p.name == "summary-correctness-v1.0.zip":
            with zipfile.ZipFile(p) as z:
                assert z.testzip() is None
                profiles.append(dict(dataset="CoGenSumm-native-archive", path=str(p), archive_members=z.namelist()))
    agg = PROJECT / "data/candidates_20261007/repos/Liyan06__AggreFact/data/aggre_fact_final.csv"
    with agg.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for name in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == name]
        profiles.append(profile("AggreFact-component:" + name, subset, agg, "doc", "summary", ("label", "origin", "cut")))
    hf_cache = Path("~/.cache/huggingface/hub/datasets--lytang--LLM-AggreFact/snapshots")
    for p in hf_cache.glob("*/data/*.parquet"):
        rows = pq.read_table(p).to_pylist()
        profiles.append(profile("LLM-AggreFact-cached", rows, p, "doc", "claim", ("label", "dataset")))
    human_dir = PROJECT / "data/candidates_20261007/repos/DISL-Lab__FineSumFact/dataset"
    for p in human_dir.glob("human_label_*.json"):
        profiles.append(profile("FineSumFact-Human", load_rows(p), p, "doc", "model_summary", ("source", "label")))
    result = dict(profiles=profiles, note="Raw rows may be multiple reviews of one summary or explanation expansions. No new binary label mapping has been applied.")
    (ROOT / "native_release_profiles.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    before = json.loads((ROOT / "benchmark_v1_before.sha256.json").read_text())
    after = {p: sha(Path(p)) for p in before}
    assert before == after, "benchmark_v1 changed"
    (ROOT / "VALIDATION.json").write_text(json.dumps(dict(download_files_rehashed=len(checks),
        all_download_hashes_valid=True, benchmark_v1_unchanged=True, protected_files=len(before),
        download_failures=[r for r in manifest["files"] if r["status"] == "failed"],
        native_profile_entries=len(profiles), checks=checks), indent=2))
    print(json.dumps([{k: p.get(k) for k in ["dataset", "raw_rows", "nonempty_source_summary_rows", "exact_source_texts", "exact_summary_texts", "exact_doc_summary_pairs", "unique_ID_values", "fields", "label_distributions"]} for p in profiles], indent=2))


if __name__ == "__main__":
    main()
