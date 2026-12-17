"""Audit binary data, freeze study populations, and check the pilot before full tracing."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
import statistics

from source_tracing import v4
from table_plan import indexed, records, require_span

SEED = 20261116
METHODS = ("factcg-official", "minicheck-ft5", "hhem-2.1-open", "alignscore-large",
           "summac-zs-vitc-fullread", "infuse")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_line(f, obj):
    f.write(v4.pilot.encode(obj) + "\n")


def audit(data, output):
    manifest = read_json(data / "data.complete.json")
    if manifest["raw_rows_per_input_limit"] is not None:
        raise ValueError("An incomplete raw dataset cannot be frozen.")
    for name, expected in manifest["files_sha256"].items():
        if v4.batch.file_hash(data / name) != expected:
            raise ValueError(f"Frozen data changed: {name}")
    sources = indexed(data / "sources.jsonl", "source_id")
    outputs = indexed(data / "outputs.jsonl", "parent_id")
    kept = indexed(data / "targets.jsonl", "sample_id")
    units, positions, docs_seen = set(), set(), set()
    totals = Counter()
    for sid, target in kept.items():
        sources_cluster = sources[target["source_id"]]["source_cluster_id"]
        if not sources_cluster or target["source_cluster_id"] != sources_cluster:
            raise ValueError(f"Inconsistent source cluster for {sid}")
        require_span(outputs[target["parent_id"]]["output"], target["target_span"], target["target"])
        if type(target["label"]) is not int or target["label"] not in (0, 1) or not target["label_origin"]:
            raise ValueError(f"Inconsistent label for {sid}")
        if target["context"]["type"] in {"question", "topic"} and not target["context"]["text"]:
            raise ValueError(f"Missing required context for {sid}")
        totals[target["family"], target["dataset"], target["sub_source"], target["label"]] += 1
    for row in records(data / "source_units.jsonl"):
        sid, doc, order = row["source_id"], row["document_order"], row["unit_order"]
        if row["unit_id"] in units or (sid, doc, order) in positions:
            raise ValueError(f"Duplicate source unit {row['unit_id']}")
        units.add(row["unit_id"])
        positions.add((sid, doc, order))
        docs_seen.add((sid, doc))
        require_span(sources[sid]["documents"][doc]["text"], row["char_span"], row["text"])
    docs_expected = {(sid, i) for sid, source in sources.items() for i in range(len(source["documents"]))}
    aliases = indexed(data / "target_aliases.jsonl", "sample_id")
    if docs_seen != docs_expected or aliases.keys() & kept.keys():
        raise ValueError("Missing source-unit coverage or colliding alias IDs")
    for row in aliases.values():
        representative = kept[row["representative_id"]]
        if (row["label"], row["context"], row["source_id"]) != (
            representative["label"], representative["context"], representative["source_id"]
        ):
            raise ValueError(f"Inconsistent alias {row['sample_id']}")
    v4.pilot.write_new(output, {
        "targets": len(kept), "sources": len(sources), "outputs": len(outputs), "source_units": len(units),
        "aliases": len(aliases), "manifest_sha256": v4.batch.file_hash(data / "data.complete.json"),
        "labels_by_family_dataset_source": {"/".join(map(str, k)): n for k, n in sorted(totals.items())},
    })


def write_ids(path, ids):
    with path.open("x", encoding="utf-8") as f:
        for sid in sorted(ids):
            f.write(sid + "\n")


def samples(data, stage):
    source_len = {r["source_id"]: r["source_tokens"] for r in records(data / "sources.jsonl")}
    rows = indexed(data / "targets.jsonl", "sample_id")
    groups = defaultdict(list)
    for sid, row in rows.items():
        setting = row["setting"]
        groups[setting["task"], tuple(setting["source_forms"])].append(row)
    report, ids, smoke = {}, set(), []
    for setting, targets in sorted(groups.items()):
        rng = random.Random(f"{SEED}/{setting}")
        strata = defaultdict(list)
        for row in targets:
            strata[row["label"], source_len[row["source_id"]] > v4.v3.SHORT_SOURCE].append(row)
        for group in strata.values():
            group.sort(key=lambda r: r["sample_id"])
            rng.shuffle(group)
        selected, seen, duplicates = [], set(), []
        while len(selected) < 24 and any(strata.values()):
            for _, group in sorted(strata.items()):
                if group and len(selected) < 24:
                    row = group.pop()
                    cluster = row["source_cluster_id"]
                    if cluster not in seen:
                        selected.append(row)
                        seen.add(cluster)
                    else:
                        duplicates.append(row)
        selected.extend(duplicates[:24 - len(selected)])
        ids.update(row["sample_id"] for row in selected)
        smoke.extend(row["sample_id"] for row in sorted(
            selected, key=lambda r: (source_len[r["source_id"]], r["sample_id"])
        )[:2])
        report[str(setting)] = len(selected)
    screen = {r["sample_id"] for r in records(data / "external_references.jsonl")
              if r["sample_id"] in rows and rows[r["sample_id"]]["label"] == 0 and r["rel_utt"]}
    write_ids(stage / "pilot_ids.txt", ids)
    write_ids(stage / "smoke_ids.txt", smoke)
    write_ids(stage / "screeneval_ids.txt", screen)
    write_ids(stage / "full_source_ids.txt", [sid for sid, r in rows.items() if r["family"] != "auxiliary"])
    v4.pilot.write_new(stage / "samples.json", {
        "seed": SEED, "pilot_by_setting": report, "pilot_targets": len(ids),
        "smoke_targets": len(smoke),
        "screeneval_model_majority_supported": len(screen),
        "full_primary_targets": sum(r["family"] != "auxiliary" for r in rows.values()),
    })


def clone_plan(source, destination):
    manifest = read_json(source / "plan.complete.json")
    db = source / "plan.sqlite"
    if v4.batch.file_hash(db) != manifest["plan_sha256"]:
        raise ValueError("Cannot clone a changed plan")
    destination.mkdir()
    shutil.copyfile(db, destination / "plan.sqlite")
    manifest.update(prompt_mode="shared", cloned_from=str(source))
    v4.pilot.write_new(destination / "plan.complete.json", manifest)


def finished_rows(run):
    if not (run / "complete.json").is_file():
        raise ValueError(f"Incomplete annotation run {run}")
    with v4.batch.read_only(run / "run.sqlite") as db:
        return {sid: json.loads(payload)
                for sid, payload in db.execute("SELECT sample_id,result FROM annotations")}


def average(values):
    return statistics.mean(values) if values else None


def screen_quality(data, run):
    annotations = finished_rows(run)
    references = {r["sample_id"]: r["rel_utt"] for r in records(data / "external_references.jsonl")}
    recall, precision, candidate_recall, eligible_recall = [], [], [], []
    with v4.batch.read_only(run / "plan.sqlite") as plan:
        for sid, result in sorted(annotations.items()):
            if sid.startswith("d7/"):
                continue
            source_id = plan.execute("SELECT source_id FROM items WHERE sample_id=?", (sid,)).fetchone()[0]
            units = json.loads(plan.execute("SELECT units_json FROM sources WHERE source_id=?",
                                            (source_id,)).fetchone()[0])
            turns = {u["id"]: u["turn"] for u in units}
            human = set(references[sid])
            if any(not isinstance(turn, int) or turn < 0 for turn in human):
                raise ValueError(f"Invalid ScreenEval index in {sid}")
            candidate = {turns[uid] for uid in result["candidate_ids"]}
            predicted = {turns[uid] for uid in result["source_set"]}
            hits = len(predicted & human)
            candidate_hits = len(candidate & human)
            recall.append(hits / len(human))
            precision.append(hits / len(predicted) if predicted else 0.0)
            candidate_recall.append(candidate_hits / len(human))
            if candidate_hits:
                eligible_recall.append(hits / candidate_hits)
    return {"targets": len(recall), "candidate_recall": average(candidate_recall),
            "precision": average(precision), "recall": average(recall),
            "recall_of_retrieved_human_turns": average(eligible_recall)}


def review_pilot(data, setting, shared, screen, report):
    by_setting, baseline = finished_rows(setting), finished_rows(shared)
    if by_setting.keys() != baseline.keys():
        raise ValueError("The pilot arms do not have identical targets.")
    grouped = defaultdict(Counter)
    for sid, traced in by_setting.items():
        prior = baseline[sid]
        if traced["candidate_ids"] != prior["candidate_ids"]:
            raise ValueError(f"Unmatched pilot candidates for {sid}")
        key = str(traced["setting"])
        grouped[key][f"setting/{traced['status']}"] += 1
        grouped[key][f"shared/{prior['status']}"] += 1
    benchmark = read_json(setting / "d7.report.json")["controls"]
    earlier = [r for r in benchmark if not r["sample_id"].startswith("d7/new/")]
    required = [r for r in benchmark if r["sample_id"].startswith("d7/new/")]
    qc_screen = screen_quality(data, screen)
    checks = {
        "old_d7_at_least_16_of_18": len(earlier) == 18 and sum(r["passed"] for r in earlier) >= 16,
        "new_d7_critical_cases": len(required) == 6 and all(r["passed"] for r in required),
        "screeneval_candidate_recall_at_least_half": (qc_screen["candidate_recall"] or 0) >= 0.5,
        "screeneval_final_recall_at_least_half_of_candidate": (
            (qc_screen["recall_of_retrieved_human_turns"] or 0) >= 0.5
        ),
    }
    v4.pilot.write_new(report, {
        "checks": checks, "passed": all(checks.values()), "screeneval": qc_screen,
        "d7_legacy": {"passed": sum(r["passed"] for r in earlier), "total": len(earlier)},
        "d7_new": {"passed": sum(r["passed"] for r in required), "total": len(required)},
        "d7_misses": [r["sample_id"] for r in benchmark if not r["passed"]], "by_setting": dict(grouped),
    })
    if not all(checks.values()):
        raise ValueError("Pilot requires review; see the paired QC report before proceeding.")


def scoring_input(data, annotation, out):
    import hashlib
    import tiktoken

    sources = indexed(data / "sources.jsonl", "source_id")
    results = finished_rows(annotation)
    encoding = tiktoken.get_encoding("cl100k_base")
    out.mkdir()
    profiles, bins, exclusions = Counter(), (512, 2048, 8192, 32768), Counter()
    rows = []
    for row in records(data / "targets.jsonl"):
        sid = row["sample_id"]
        if row["family"] == "auxiliary":
            exclusions["auxiliary"] += 1
            continue
        result = results[sid]
        if result["status"] == "no_facts":
            exclusions["no_facts"] += 1
            continue
        source = sources[row["source_id"]]
        context, target = row["context"], row["target"]
        summary = target
        if context["type"] == "question":
            summary = f"Question: {context['text']}\nAnswer: {target}"
        elif context["type"] == "topic":
            summary = f"Topic: {context['text']}\nSummary sentence: {target}"
        size = source["source_tokens"]
        bin_id = next((str(n) for n in bins if size <= n), "oversize")
        # Common comparison with the HHEM training data status unresolved.
        scope = ("ragtruth_non_test" if row["dataset"] == "ragtruth" and row["original_split"] != "test"
                 else "common")
        rows.append((scope, {
            "id": sid, "parent_id": row["parent_id"], "source_cluster_id": row["source_cluster_id"],
            "original_split": row["original_split"], "split": "natural", "dataset": row["dataset"],
            "genre": row["genre"], "level": f"{row['genre']}|{bin_id}",
            "task": row["setting"]["task"], "query": context["text"], "native_target": target,
            "summary": summary, "faithful": row["label"] == 0,
            "sources": [d["text"] for d in source["documents"]],
            "analysis_split": ("calibration" if int(hashlib.sha256(
                f"{SEED}/{row['source_cluster_id']}".encode()).hexdigest(), 16) % 10 == 0 else "evaluation"),
            "ref_tokens": {"sources": size, "summary": len(encoding.encode_ordinary(summary))},
        }))
        profiles[scope, row["genre"], row["label"]] += 1
    rows.sort(key=lambda pair: (pair[1]["level"], pair[1]["ref_tokens"]["sources"], pair[1]["id"]))
    with (out / "common.jsonl").open("x", encoding="utf-8") as common, (
        out / "ragtruth_non_test.jsonl"
    ).open("x", encoding="utf-8") as additional:
        for scope, item in rows:
            write_line(common if scope == "common" else additional, item)
    v4.pilot.write_new(out / "inputs.complete.json", {
        "methods": METHODS, "old_score_reuse": False, "input_variant": "native_context_on_hypothesis_side",
        "source_annotation": str(annotation), "data_sha256": v4.batch.file_hash(data / "data.complete.json"),
        "counts": {"/".join(map(str, k)): n for k, n in sorted(profiles.items())},
        "exclusions": dict(exclusions), "common_ragtruth_split": "test",
        "common_hhem_training_provenance": "undisclosed",
        "files_sha256": {p.name: v4.batch.file_hash(p) for p in sorted(out.glob("*.jsonl"))},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "samples", "clone", "pilot-qc", "verifiers"))
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    command = {
        "audit": audit, "samples": samples, "clone": clone_plan,
        "pilot-qc": review_pilot, "verifiers": scoring_input,
    }
    command[args.command](*args.paths)


if __name__ == "__main__":
    main()
