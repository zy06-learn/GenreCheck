"""Independent integrity checks for the candidate audit artifacts."""
import csv
import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    project = Path(__file__).resolve().parents[1]
    checks = []
    for r in json.loads((root / "downloads.json").read_text()):
        path = root / r["path"]
        assert path.stat().st_size == r["bytes"] and digest(path) == r["sha256"]
    checks.append("10 pinned downloaded files match hashes and sizes")
    raw_story = [json.loads(line) for split in ("val", "test")
                 for line in (root / f"raw/story/data/{split}.jsonl").read_text().splitlines() if line.strip()]
    assert len(raw_story) == 319 and Counter(r["factual"] for r in raw_story) == {0:260,1:59}
    assert len({(r["source"],str(r["text_id"])) for r in raw_story}) == 18
    unique = {(r["source"], str(r["text_id"]), " ".join(r["summary"].split())) for r in raw_story}
    assert len(unique) == 295
    checks.append("Story raw labels, 18 source IDs and 295 unique source+summary pairs independently verified")
    raw_groups = defaultdict(list)
    for path in (root / "raw/tofu/factual_consistency").glob("*.csv"):
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            raw_groups[(path.name,r["doc_id"],r["topic"],r["model_name"])].append(r)
    assert len(raw_groups) == 1777 and sum(map(len,raw_groups.values())) == 4947
    invalid = [g for g in raw_groups.values() if sorted(int(r["sent_idx"]) for r in g) != list(range(1,len(g)+1))]
    assert len(invalid) == 5
    assert not any("_test.csv" in key[0] and group in invalid for key,group in raw_groups.items())
    checks.append("Tofu 1777 groups / 4947 sentence rows; all 5 index problems in dev")
    rows = list(csv.DictReader((root / "samples.csv").open()))
    assert len(rows) == 319+1777
    valid_test = [r for r in rows if r["dataset"]=="TofuEval" and r["split"]=="test"]
    assert len(valid_test)==534 and Counter(r["faithful"] for r in valid_test)=={"1":320,"0":214}
    assert all(r["labels_complete"]=="True" and r["source_tokens"] for r in valid_test)
    review=json.loads((root/"story_source_review.json").read_text())
    assert sum(r["usable_for_descriptive_body_tokens"] for r in review.values())==5
    assert sum(r["annotation_pdf_version_verified"] for r in review.values())==0
    assert not review["wikisource:Thumbelina"]["usable_for_descriptive_body_tokens"]
    assert not review["wikisource:A London Life, The Patagonia, The Liar, Mrs. Temperly"]["usable_for_descriptive_body_tokens"]
    checks.append("Snapshot directory pages excluded; 5 body candidates; zero annotation-PDF version confirmations")
    overlap=json.loads((root/"cross_benchmark_overlap_v2.json").read_text())
    assert overlap["frozen_hashes_before"]==overlap["frozen_hashes_after"]
    assert overlap["frozen_rows"]=={"dev":815,"test":3225}
    assert overlap["candidate_source_groups"]==105
    checks.append("Remote v1 hash equality and 4040 row boundary preserved; 105 candidate sources checked")
    inputs={str(p.relative_to(project)):digest(p) for p in (root/"raw").rglob("*") if p.is_file()}
    for path in ("nbroad__mediasum/test.json","lytang__MeetingBank-transcript/test.csv"):
        p=project/"docs/dataset_survey_20261006/sources/data"/path
        inputs[str(p.relative_to(project))]=digest(p)
    scripts={p.name:digest(p) for p in (project/"scripts").glob("*dataset_candidate*.py")}
    for name in ("restore_story_audit_sources.py","audit_candidate_overlap.py"):
        scripts[name]=digest(project/"scripts"/name)
    results=dict(status="PASS_WITH_RECORDED_DATA_LIMITATIONS",date=datetime.now(timezone.utc).isoformat(),
                 checks=checks,python=platform.python_version(),input_sha256=inputs,script_sha256=scripts,
                 limitations=["No verifier runs or GPU timing", "Story restoration partial; original annotation PDFs unverified",
                              "No automatic data repair/admission", "SEAHORSE cached slice only; not fresh full-source audit"])
    (root/"VERIFICATION.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(dict(status=results["status"],checks=len(checks))))


if __name__=="__main__":
    main()
