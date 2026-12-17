"""Build a source-tracing v4 plan for ScreenEval, whose summary sentences carry human relevant-utterance
annotations (`rel_utt`), to measure tracing recall and precision against people (2026-11-15).

Units and candidates are made exactly as in the main plan: dialogue lines split by speaker turn and Punkt
sentences (`source_units`), then BM25 + dense retrieval + cross-encoder reranking (`Retrieval.prepare_rows`).
Every summary sentence with at least one relevant utterance is included, whatever its label.
Usage: PYTHONPATH=<v4 code dir> CUDA_VISIBLE_DEVICES= python prepare_screeneval_v4.py ScreenEval.jsonl RUN_DIR
"""
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys

from nltk.tokenize import PunktTokenizer

import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot
import source_tracing_v4 as v4

v3 = v4.v3
raw, run_dir = Path(sys.argv[1]), Path(sys.argv[2])
tokenizer, retrieval = PunktTokenizer("english"), v3.Retrieval()
run_dir.mkdir()
temp = run_dir / "plan.incomplete.sqlite"
labels = Counter()
with sqlite3.connect(temp) as plan:
    plan.executescript(batch.PLAN_SCHEMA)
    for line in raw.open():
        record = json.loads(line)
        sentences = [s for s in record["annotation"]["sentences"] if s["rel_utt"]]
        if not sentences:
            continue
        convo = sentences[0]["convo"]
        if any(s["convo"] != convo for s in sentences):
            raise ValueError(f"Sentences of record {record['record_id']} disagree on the transcript")
        doc = {"text": "\n".join(convo)}
        units = [dict(id=f"u{i+1}", doc=0, order=order, paragraph=paragraph, turn=turn, speaker=speaker,
                      text=text, start=left, end=right)
                 for i, (order, paragraph, turn, speaker, text, left, right) in
                 enumerate(v3.source_units(doc, True, tokenizer))]
        source_id = f"screeneval/{record['record_id']}"
        rows = []
        for k, s in enumerate(sentences):
            label = 0 if str(s["agg_label"]) == "True" else 1
            labels[label] += 1
            rows.append(dict(sample_id=f"{source_id}/{k}", source_id=source_id, release_id="screeneval",
                             genre="screeneval", scenario="tv_transcript_summary", binary_label=label,
                             target_text=s["inferred_summary"], question=None, topic=None, control=None,
                             summary_id=s["summary_id"], gold_votes=dict(Counter(s["rel_utt"])),
                             agreement=s["agreement"]))
        retrieval.prepare_rows(units, rows, len(retrieval.encoding.encode_ordinary(doc["text"])))
        for u in units:
            del u["slots"], u["words"]
        plan.execute("INSERT INTO sources VALUES (?,?)", (source_id, pilot.encode(units)))
        for row in rows:
            plan.execute("INSERT INTO items VALUES (?,?,?,?)",
                         (row["sample_id"], source_id, "screeneval", pilot.encode(row)))
            plan.execute("INSERT INTO target_map VALUES (?,?,?,?,?)",
                         (row["sample_id"], row["sample_id"], "screeneval", row["binary_label"], None))
temp.rename(run_dir / "plan.sqlite")
manifest = {
    "protocol": v4.PROTOCOL, "purpose": "validation against ScreenEval rel_utt", "models": list(v4.MODELS),
    "input_sha256": batch.file_hash(raw), "unique_targets": sum(labels.values()), "labels": labels,
    "preparation_limit": None, "plan_sha256": batch.file_hash(run_dir / "plan.sqlite"),
    "pilot_script_sha256": batch.file_hash(Path(pilot.__file__)),
    "annotation_script_sha256": batch.file_hash(Path(v4.__file__)),
    "prepare_script_sha256": batch.file_hash(Path(v3.__file__)),
    "relational_script_sha256": batch.file_hash(Path(v3.source_units.__code__.co_filename)),
    "input_adapter_sha256": batch.file_hash(Path(v3.read_rows.__code__.co_filename)),
    "validation_prepare_sha256": batch.file_hash(Path(__file__)),
}
pilot.write_new(run_dir / "plan.complete.json", manifest)
print(json.dumps({"run_dir": str(run_dir), "targets": manifest["unique_targets"], "labels": labels}))
