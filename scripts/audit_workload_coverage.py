"""Read-only coverage audit of frozen benchmark JSONL; no model dependencies."""
import argparse
import csv
import hashlib
import json
import platform
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SOURCE_BINS = ("<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K")
SUMMARY_BINS = ("<=64", "64-128", "128-256", ">256")


def length_bin(value, limits, names):
    return names[next((i for i, limit in enumerate(limits) if value <= limit), len(limits))]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cell(rows, **dimensions):
    positive = sum(row["faithful"] for row in rows)
    groups = len({row["source_group"] for row in rows})
    reasons = []
    if positive < 20:
        reasons.append("faithful<20")
    if len(rows) - positive < 20:
        reasons.append("unfaithful<20")
    if groups < 10:
        reasons.append("source_groups<10")
    if dimensions.get("dataset") == "ALL":
        reasons.append("pooled_datasets_not_quality_comparable")
    return dict(dimensions, rows=len(rows), faithful=positive,
                unfaithful=len(rows)-positive, source_groups=groups,
                faithful_groups=len({r["source_group"] for r in rows if r["faithful"]}),
                unfaithful_groups=len({r["source_group"] for r in rows if not r["faithful"]}),
                generators=len({r["generator"] for r in rows if r["generator"]}),
                quality_eligible=not reasons, reason=";".join(reasons))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Fail if an output exists; preserve earlier audits and the frozen data.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.data_dir / "MANIFEST.json").read_text())
    expected_stats = json.loads((args.data_dir / "stats.json").read_text())
    file_hashes = {f"{s}.jsonl": digest(args.data_dir / f"{s}.jsonl") for s in ("dev", "test")}
    assert file_hashes == manifest["outputs_sha256"], "Frozen manifest mismatch"
    rows = []
    ids = {s: set() for s in ("dev", "test")}
    source_groups = {s: set() for s in ids}
    document_occurrences = defaultdict(list)
    units_schema = Counter()
    for split in ids:
        with (args.data_dir / f"{split}.jsonl").open() as handle:
            for line in handle:
                raw = json.loads(line)
                assert raw["split"] == split
                assert type(raw["faithful"]) is bool
                assert raw["id"] not in ids[split], "Duplicate ID"
                assert raw["sources"] and all(isinstance(s, str) and s.strip() for s in raw["sources"])
                assert isinstance(raw["summary"], str) and raw["summary"].strip()
                tokens = raw["ref_tokens"]
                assert all(type(tokens[k]) is int and tokens[k] >= 0 for k in ("sources", "summary", "content"))
                assert tokens["content"] <= expected_stats["max_tokens"]
                assert len(tokens["members"]) == len(raw["sources"])
                units = raw.get("unit_labels")
                row = dict(id=raw["id"], split=split, dataset=raw["dataset"],
                           subset=raw.get("subset") or "", generator=raw.get("generator") or "",
                           source_group=raw["source_group"], faithful=raw["faithful"],
                           source_tokens=tokens["sources"], summary_tokens=tokens["summary"],
                           serialized_content_tokens=tokens["content"],
                           source_bin=length_bin(tokens["sources"], (512,1024,2048,4096,8192), SOURCE_BINS),
                           summary_bin=length_bin(tokens["summary"], (64,128,256), SUMMARY_BINS),
                           source_count=len(raw["sources"]),
                           annotation_unit_count=len(units) if isinstance(units, (list, dict)) else None,
                           annotation_unit_schema=type(units).__name__)
                # Annotation counts describe gold availability, never input claims.
                rows.append(row)
                units_schema[(split, row["dataset"], row["annotation_unit_schema"])] += 1
                ids[split].add(row["id"])
                source_groups[split].add(row["source_group"])
                for source in set(raw["sources"]):
                    normalized = " ".join(source.split())
                    source_hash = hashlib.sha256(normalized.encode()).hexdigest()
                    document_occurrences[source_hash].append((split, row["dataset"], row["source_group"]))
    assert not ids["dev"] & ids["test"], "IDs cross data boundary"
    assert not source_groups["dev"] & source_groups["test"], "Source groups cross data boundary"
    datasets = sorted({row["dataset"] for row in rows})
    joint, source_only, summary_only, totals = [], [], [], []
    subsets, generators = [], []
    for split in ids:
        split_rows = [r for r in rows if r["split"] == split]
        for dataset in datasets + ["ALL"]:
            pool = [r for r in split_rows if dataset == "ALL" or r["dataset"] == dataset]
            totals.append(cell(pool, split=split, dataset=dataset))
            for source in SOURCE_BINS:
                selected = [r for r in pool if r["source_bin"] == source]
                source_only.append(cell(selected, split=split, dataset=dataset, source_bin=source))
                for summary in SUMMARY_BINS:
                    joint.append(cell([r for r in selected if r["summary_bin"] == summary],
                                      split=split, dataset=dataset, source_bin=source, summary_bin=summary))
            for summary in SUMMARY_BINS:
                summary_only.append(cell([r for r in pool if r["summary_bin"] == summary],
                                         split=split, dataset=dataset, summary_bin=summary))
            if dataset != "ALL":
                for column, destination in (("subset", subsets), ("generator", generators)):
                    grouped = defaultdict(list)
                    for row in pool:
                        grouped[(row[column], row["source_bin"], row["summary_bin"])].append(row)
                    for (value, source, summary), selected in sorted(grouped.items()):
                        destination.append(cell(selected, **dict(split=split, dataset=dataset,
                            source_bin=source, summary_bin=summary, **{column:value})))
        for previous in expected_stats["cells"]:
            if previous["split"] == split and previous["length_bin"] == "ALL":
                actual = next(c for c in totals if c["split"] == split and c["dataset"] == previous["dataset"])
                for key in ("rows", "source_groups", "unfaithful"):
                    assert actual[key] == previous[key], (split, previous["dataset"], key)
    members_overlap = [dict(document_sha256=h,
                           occurrences=[dict(split=s,dataset=d,source_group=g) for s,d,g in sorted(set(occs))])
                       for h,occs in document_occurrences.items() if len({s for s,_,_ in occs}) > 1]
    distributions = []
    for split in ids:
        for dataset in datasets + ["ALL"]:
            selected = [r for r in rows if r["split"] == split and (dataset == "ALL" or r["dataset"] == dataset)]
            entry = dict(split=split, dataset=dataset, missing_generator=sum(not r["generator"] for r in selected),
                         source_counts=dict(Counter(r["source_count"] for r in selected)))
            for key in ("source_tokens", "summary_tokens"):
                values = [r[key] for r in selected]
                entry[key] = dict(min=min(values), median=statistics.median(values),
                    p90=statistics.quantiles(values, n=10, method="inclusive")[8], max=max(values))
            distributions.append(entry)
    for name, output in (("samples",rows),("coverage_joint",joint),("coverage_source",source_only),
                         ("coverage_summary",summary_only),("dataset_totals",totals),
                         ("coverage_by_subset",subsets),("coverage_by_generator",generators)):
        write_csv(args.output_dir / f"{name}.csv", output)
    summary = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        data_dir=str(args.data_dir.resolve()), python=platform.python_version(),
        audit_script_sha256=digest(Path(__file__)), inputs_sha256=file_hashes,
        manifest_sha256=digest(args.data_dir/"MANIFEST.json"),
        reference_tokenizer=manifest["tokenizer"], totals=totals,
        distributions=distributions, id_overlap=0, source_group_overlap=0,
        exact_normalized_member_document_overlap_count=len(members_overlap),
        eligible_joint_cells={s:sum(c["quality_eligible"] for c in joint if c["split"]==s and c["dataset"]!="ALL") for s in ids},
        unit_schemas=[dict(split=s,dataset=d,schema=u,rows=n) for (s,d,u),n in sorted(units_schema.items())],
        limits=["Reference token counts were read from frozen metadata, not retokenized.",
                "Exact member-document comparison collapses whitespace; near-duplicates were not audited.",
                "Eligibility gates do not guarantee narrow confidence intervals.",
                "Annotation-unit counts are not verifier claim or input sentence counts."])
    (args.output_dir/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    (args.output_dir/"member_overlap.json").write_text(json.dumps(members_overlap,indent=2)+"\n")
    outputs = {p.name:digest(p) for p in args.output_dir.iterdir() if p.is_file()}
    (args.output_dir/"DONE.json").write_text(json.dumps(dict(status="audit_complete",outputs_sha256=outputs),indent=2)+"\n")
    print(json.dumps({"output_dir":str(args.output_dir),"rows":len(rows),
        "eligible_joint_cells":summary["eligible_joint_cells"],
        "member_document_overlap":len(members_overlap)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
