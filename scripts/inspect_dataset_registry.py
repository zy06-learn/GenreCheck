"""Read existing remote assets and compute inventory facts without changing datasets."""
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path("~/projects/summary-verification-benchmark")
OUT = Path(sys.argv[1])


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def files_under(root):
    rows = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [n for n in dirs if n not in {".git", "__pycache__", ".cache", "reproduce", "envs", "results"}]
        for name in files:
            p = Path(d) / name
            try:
                st = p.stat()
                pointer = False
                if st.st_size < 200 and p.suffix in {".json", ".jsonl", ".csv", ".parquet"}:
                    pointer = p.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1")
                rows.append(dict(path=str(p), bytes=st.st_size, lfs_pointer=pointer))
            except OSError as e:
                rows.append(dict(path=str(p), error=str(e)))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    roots = [PROJECT / "data/survey_sources_20261006", PROJECT / "data/candidates_20261007",
             PROJECT / "data/files", PROJECT / "data/repos",
             PROJECT / "docs/dataset_candidate_audit_20261006_v1/raw",
             Path("~/.cache/huggingface/hub/datasets--lytang--LLM-AggreFact/snapshots")]
    inventory = [r for p in roots for r in files_under(p)]
    (OUT / "existing_file_inventory.json").write_text(json.dumps(dict(checked_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        roots=[str(p) for p in roots], files=inventory, excluded=".git, __pycache__, .cache, reproduce, envs, results; no full-host scan; /mnt/stu/<user> permission denied"), indent=2))
    protected = {str(p): sha(p) for p in (PROJECT / "data/benchmark_v1").glob("*") if p.is_file()}
    (OUT / "benchmark_v1_before.sha256.json").write_text(json.dumps(protected, indent=2))
    counts = collections.defaultdict(collections.Counter)
    groups = collections.defaultdict(set)
    summaries = collections.defaultdict(set)
    samples = collections.defaultdict(list)
    pool = PROJECT / "data/candidate_pool_20261008/converted.jsonl"
    with pool.open() as f:
        for line in f:
            r = json.loads(line)
            ds = r["dataset"]
            source = r.get("source") or ""
            summary = r.get("summary") or ""
            if not isinstance(source, str) or not isinstance(summary, str):
                raise TypeError(f"unexpected source/summary in {ds}")
            c = counts[ds]
            c["candidate_rows"] += 1
            c["nonempty_source_summary_rows"] += bool(source.strip() and summary.strip())
            c["missing_source_rows"] += not bool(source.strip())
            c["existing_view_faithful"] += r.get("faithful") is True
            c["existing_view_unfaithful"] += r.get("faithful") is False
            c["existing_view_undecided"] += r.get("faithful") is None
            if source.strip():
                groups[ds].add(hashlib.sha256(source.encode()).hexdigest())
            if summary.strip():
                summaries[ds].add(hashlib.sha256(summary.encode()).hexdigest())
            # Pick contrasting existing-view labels, preserving native metadata and the conversion rule.
            selected = samples[ds]
            if len(selected) < 3 and (not selected or all(s.get("faithful") != r.get("faithful") for s in selected)):
                selected.append(r)
    profiles = {ds: dict(c, exact_nonempty_source_texts=len(groups[ds]), exact_summary_texts=len(summaries[ds])) for ds, c in counts.items()}
    (OUT / "existing_pool_profile.json").write_text(json.dumps(dict(input=str(pool),
        label_warning="faithful values and rules are pre-existing exploratory conversions, not validated new gold; rows may be paired expansions or repeated ratings; counts are not globally deduplicated",
        profiles=profiles), indent=2))
    (OUT / "reading_samples_existing.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2))
    for p in [PROJECT / "data/candidate_pool_20261008/stats.json", PROJECT / "data/candidates_20261007/restored/restore_report.json",
              PROJECT / "data/candidates_20261007/MANIFEST.json", PROJECT / "data/candidates_20261007/MANIFEST_round2.json"]:
        (OUT / ("existing_" + p.name)).write_bytes(p.read_bytes())
    print(json.dumps(dict(datasets=len(profiles), inventory_files=len(inventory), lfs_pointers=[r["path"] for r in inventory if r.get("lfs_pointer")], profiles=profiles), indent=2))


if __name__ == "__main__":
    main()
