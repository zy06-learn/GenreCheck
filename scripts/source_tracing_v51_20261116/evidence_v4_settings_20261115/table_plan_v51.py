"""Create a frozen v5.1 tracing plan (whole sources as candidates) from target, source, unit and output tables."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from source_tracing_v51 import PROTOCOL, SOURCE_RULES, TASK_RULES, protocol_files, v4

TABLES = ("targets", "sources", "source_units", "outputs")
CONDITIONS = ("base", "with_prefix")


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def indexed(path, key):
    rows = {}
    for row in records(path):
        value = row[key]
        if not isinstance(value, str) or not value or value in rows:
            raise ValueError(f"Missing or duplicate {key} in {path.name}: {value!r}")
        rows[value] = row
    return rows


def require_span(text, span, fragment):
    start, end = span
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
            or not isinstance(fragment, str) or not fragment.strip() or text[start:end] != fragment):
        raise ValueError(f"Invalid or mismatched text span: {span!r}")
    return start, end


def build_source(source, units):
    documents = source["documents"]
    if not documents or any(not doc["text"].strip() for doc in documents):
        raise ValueError(f"Missing text in source {source['source_id']}")
    if len({doc["document_id"] for doc in documents}) != len(documents):
        raise ValueError(f"Duplicate document in source {source['source_id']}")
    by_position = {}
    for unit in units:
        doc, order = unit["document_order"], unit["unit_order"]
        if not 0 <= doc < len(documents) or order < 0 or (doc, order) in by_position:
            raise ValueError(f"Invalid or duplicate unit position: {unit['unit_id']}")
        start, end = require_span(documents[doc]["text"], unit["char_span"], unit["text"])
        by_position[doc, order] = {
            "id": unit["unit_id"], "doc": doc, "order": order, "start": start, "end": end,
            "text": unit["text"], "tokens": unit["tokens"], "turn": unit.get("turn"),
            "speaker": unit.get("speaker"), "paragraph": unit.get("paragraph"),
        }
    if {doc for doc, _ in by_position} != set(range(len(documents))):
        raise ValueError(f"A document has no source units: {source['source_id']}")
    return [by_position[key] for key in sorted(by_position)]


def build_item(target, output, source, condition):
    sid = target["sample_id"]
    if type(target["label"]) is not int or target["label"] not in (0, 1):
        raise ValueError(f"Expected a binary human-label mapping for {sid}")
    if target["source_cluster_id"] != source["source_cluster_id"]:
        raise ValueError(f"Source cluster mismatch for {sid}")
    setting = target["setting"]
    forms, task = setting["source_forms"], setting["task"]
    if (task not in TASK_RULES or not isinstance(forms, list) or not forms
            or any(form not in SOURCE_RULES for form in forms)):
        raise ValueError(f"Unsupported setting for {sid}")
    context = target["context"]
    expected = {"qa": "question", "topic_summary": "topic"}.get(task, "none")
    if context["type"] != expected or (expected != "none" and not (context["text"] or "").strip()):
        raise ValueError(f"Missing or incompatible interpretation context for {sid}")
    if expected == "none" and context.get("text"):
        raise ValueError(f"Unexpected context for {sid}")
    start, _ = require_span(output["output"], target["target_span"], target["target"])
    prefix = None
    if condition == "with_prefix":
        if not output.get("prefix_available") or not output["output"][:start].strip():
            return None
        prefix = output["output"][:start]
    control = target.get("control")
    if (target["dataset"] == "d7") != (control is not None):
        raise ValueError(f"Inconsistent D7 control metadata for {sid}")
    return {
        "sample_id": sid, "release_id": target["dataset"], "genre": target["genre"],
        "scenario": task, "setting": setting, "input_condition": condition,
        "target_text": target["target"], "source_cluster_id": target["source_cluster_id"],
        "context_scope": expected, "label_origin": target["label_origin"],
        "binary_label": target["label"], "original_split": target.get("original_split"),
        "question": context["text"] if expected == "question" else None,
        "topic": context["text"] if expected == "topic" else None, "output_prefix": prefix,
        "control": control, "source_tokens": source["source_tokens"],
    }


def prepare(data_dir, run_dir, condition, candidate_mode, sample_file=None, *, retrieval=None,
            include_d7=False, prompt_mode="setting"):
    paths = {name: data_dir / (name + ".jsonl") for name in TABLES}
    targets = indexed(paths["targets"], "sample_id")
    sources = indexed(paths["sources"], "source_id")
    outputs = indexed(paths["outputs"], "parent_id")
    units = indexed(paths["source_units"], "unit_id")
    selected = set(targets) if sample_file is None else {
        line.strip() for line in sample_file.read_text(encoding="utf-8").splitlines() if line.strip()
    }
    if selected - targets.keys():
        raise ValueError(f"Sample IDs missing from targets: {sorted(selected - targets.keys())[:5]}")

    rows_by_source, units_by_source, included = defaultdict(list), defaultdict(list), {}
    skipped = Counter()
    for sid in sorted(selected):
        target = targets[sid]
        if target.get("exclusion"):
            skipped["data_exclusion"] += 1
            continue
        source_id = target["source_id"]
        row = build_item(target, outputs[target["parent_id"]], sources[source_id], condition)
        if row is None:
            skipped["prefix_unavailable"] += 1
            continue
        rows_by_source[source_id].append(row)
        included[sid] = row
    if not included:
        raise ValueError("No eligible targets for this plan.")
    for unit in units.values():
        if unit["source_id"] in rows_by_source:
            units_by_source[unit["source_id"]].append(unit)

    aliases_path = data_dir / "target_aliases.jsonl"
    aliases = indexed(aliases_path, "sample_id") if aliases_path.exists() else {}
    if aliases.keys() & included.keys():
        raise ValueError("An eligible sample is also listed as an alias.")

    run_dir.mkdir()
    if candidate_mode == "v4" and retrieval is None:
        retrieval = v4.v3.Retrieval()
    incomplete = run_dir / "plan.incomplete.sqlite"
    with closing(sqlite3.connect(incomplete)) as plan, plan:
        plan.executescript(v4.batch.PLAN_SCHEMA)
        for position, (source_id, rows) in enumerate(sorted(rows_by_source.items()), 1):
            stored_units = build_source(sources[source_id], units_by_source[source_id])
            ids = {u["id"] for u in stored_units}
            for row in rows:
                control = row["control"]
                if control is not None and not set(control["expected_ids"]) <= ids:
                    raise ValueError(f"D7 control cites units outside its source: {row['sample_id']}")
            if candidate_mode == "v4":
                retrieval.prepare_rows(stored_units, rows, sources[source_id]["source_tokens"])
                for unit in stored_units:
                    unit.pop("slots", None)
                    unit.pop("words", None)
            else:
                for row in rows:
                    row.update(short_source=True, candidate_order=[u["id"] for u in stored_units])

            plan.execute("INSERT INTO sources VALUES (?,?)", (source_id, v4.pilot.encode(stored_units)))
            for row in rows:
                sid, release = row["sample_id"], row["release_id"]
                plan.execute("INSERT INTO items VALUES (?,?,?,?)", (sid, source_id, release, v4.pilot.encode(row)))
                plan.execute("INSERT INTO target_map VALUES (?,?,?,?,?)",
                             (sid, sid, release, row["binary_label"], row["original_split"]))
            if position % 25 == 0 or position == len(rows_by_source):
                v4.batch.log("prepared_sources", prepared=position, total=len(rows_by_source))
        for sid, alias in sorted(aliases.items()):
            representative = alias["representative_id"]
            if representative not in included:
                continue
            row = included[representative]
            if alias["label"] != row["binary_label"]:
                raise ValueError(f"Label conflict in alias group for {sid}")
            if condition == "with_prefix":
                # A different original output can supply a different prefix.
                continue
            plan.execute("INSERT INTO target_map VALUES (?,?,?,?,?)",
                         (sid, representative, alias["dataset"], alias["label"], alias.get("original_split")))
        d7_count = 0
        if include_d7:
            from d7_controls import prepared_controls

            for sid, stored_units, row in prepared_controls(retrieval):
                plan.execute("INSERT INTO sources VALUES (?,?)", (sid, v4.pilot.encode(stored_units)))
                plan.execute("INSERT INTO items VALUES (?,?,?,?)", (sid, sid, "d7", v4.pilot.encode(row)))
                plan.execute("INSERT INTO target_map VALUES (?,?,?,?,?)",
                             (sid, sid, "d7", row["binary_label"], None))
                d7_count += 1
        if plan.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Invalid tracing plan SQLite file.")

    plan_file = incomplete.with_name("plan.sqlite")
    incomplete.rename(plan_file)
    if aliases_path.exists():
        paths["target_aliases"] = aliases_path
    manifest = {
        "protocol": PROTOCOL, "models": [v4.MODEL], "input_condition": condition,
        "candidate_mode": candidate_mode, "prompt_mode": prompt_mode,
        "unique_targets": len(included) + d7_count, "skipped": dict(skipped),
        "d7_controls": d7_count + sum(row["control"] is not None for row in included.values()),
        "input_sha256": {name: v4.batch.file_hash(path) for name, path in paths.items()},
        "sample_file_sha256": v4.batch.file_hash(sample_file) if sample_file else None,
        "pilot_script_sha256": v4.batch.file_hash(Path(v4.pilot.__file__)),
        "plan_sha256": v4.batch.file_hash(plan_file),
        "retriever_revision": v4.v3.DENSE_REVISION if candidate_mode == "v4" else None,
        "reranker_revision": v4.v3.RERANKER_REVISION if candidate_mode == "v4" else None,
        **{name: v4.batch.file_hash(path) for name, path in protocol_files()},
    }
    v4.pilot.write_new(run_dir / "plan.complete.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--condition", choices=CONDITIONS, default="base")
    parser.add_argument("--candidates", choices=["full"], required=True,
                        help="full: every source unit is a candidate (v5 reads whole sources in windows)")
    parser.add_argument("--sample-file", type=Path)
    parser.add_argument("--d7", action="store_true")
    parser.add_argument("--prompt-mode", choices=("setting", "shared"), default="setting")
    args = parser.parse_args()
    manifest = prepare(args.data_dir, args.run_dir, args.condition, args.candidates, args.sample_file,
                       include_d7=args.d7, prompt_mode=args.prompt_mode)
    print(v4.pilot.encode(manifest))


if __name__ == "__main__":
    main()
