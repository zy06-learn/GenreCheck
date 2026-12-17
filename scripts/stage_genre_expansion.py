#!/usr/bin/env python3
"""Stage supplementary sentence labels next to the frozen benchmark."""
import argparse
from ast import literal_eval
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from nltk.tokenize import PunktTokenizer

from organize_verifier_efficiency_datasets import indexed_spans, native_units


def compact(text):
    return " ".join(text.split())


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def source_key(texts, dialogue):
    def document_key(text):
        if dialogue:
            text = re.sub(r"(?m)^\s*[^:\r\n]{1,40}:\s*", "", text)
        return " ".join(re.findall(r"\w+", text.casefold()))
    return digest([document_key(text) for text in texts])


def labels_for(dataset, row, tokenizer):
    ann = row["annotation"]
    if dataset == "diasumfact":
        for sentence in ann["sentences"]:
            kinds = {a["error_class"] for a in sentence["annotation"]}
            if kinds:
                yield sentence["sentence"], int(bool(kinds - {"No Error"})), "native_sentence"
    elif dataset == "ramprasad24":
        for text, label in zip(ann["sentence_summary"], ann["label_1_is_error"], strict=True):
            yield text, int(label), "native_sentence"
    elif dataset == "koh22":
        reviewers = list(ann["annotators"].values())
        if len(reviewers) != 3:
            return
        clean = all(float(a["factual_score"]) == 1 and not a["sentence_error_list"] for a in reviewers)
        # Ignore grammar-only flags when the author's per-entry lists align. An
        # unaligned list cannot establish which sentence had a factual error.
        votes = Counter(s for a in reviewers
                        if len(a["sentence_error_list"]) == len(a["factual_error_type"])
                        for s in {compact(t) for t, kind in zip(a["sentence_error_list"], a["factual_error_type"])
                                  if kind != "GramE"})
        sentences = tokenizer.tokenize(row["summary"])
        occurrences = Counter(compact(s) for s in sentences)
        for text in sentences:
            if clean:
                yield text, 0, "unanimous_clean_summary"
            elif votes[compact(text)] >= 2 and occurrences[compact(text)] == 1:
                yield text, 1, "majority_error_sentence"
    else:
        for text, supported, _ in native_units(row["dataset"], ann):
            yield text, int(not supported), "native_sentence"


def raw_candidates(root, csv_path, tokenizer, stats):
    inputs = (
        ("DiaSumFact", "diasumfact", "SAMSum", "everyday_dialogue"),
        ("DiaSumFact", "diasumfact", "QMSum", "municipal_meetings"),
        ("Ramprasad24", "ramprasad24", "pubmed", "biomedical_research"),
        ("Koh22-LongSum", "koh22", "arXiv", "research_papers"),
        ("Koh22-LongSum", "koh22", "GovReport", "government_reports"),
        ("MSumBench-en", "msumbench", "booking/multiwoz", "everyday_dialogue"),
        ("UniSumEval", "unisumeval", "MultiWOZ", "everyday_dialogue"),
    )
    for name, dataset, subset, genre in inputs:
        path = root / "data/datasets_raw_20261008" / f"{name}.jsonl"
        with path.open() as stream:
            for line, payload in enumerate(stream, 1):
                row = json.loads(payload)
                if row["subset"] != subset:
                    continue
                if not row["summary"]:
                    stats[dataset, subset, "missing_output"] += 1
                    continue
                generator = row["generator"] or row["record_id"].split("_", maxsplit=1)[-1]
                if any(family in generator.casefold() for family in ("bart", "t5", "condigsum")):
                    stats[dataset, subset, "excluded_generator_outputs"] += 1
                    continue
                labels = list(labels_for(dataset, row, tokenizer))
                spans = indexed_spans(row["summary"], [text for text, _, _ in labels])
                row.update(dataset=dataset, genre=genre, generator=generator, raw_path=str(path), raw_line=line)
                yield row, [(text, label, origin, start, end)
                            for (text, label, origin), (start, end) in zip(labels, spans, strict=True)]
    with csv_path.open(newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if row["model"] not in {"GPT-4", "Alpaca-13B"}:
                continue
            output = row["summary"]
            marks = literal_eval(row["nonfactual_spans"])
            sentences = list(tokenizer.span_tokenize(output))
            if row["factual_error"] == "0" and not marks:
                labels = [(output[a:b], 0, "human_clean_summary", a, b) for a, b in sentences]
            else:
                matching = set()
                kinds = literal_eval(row["linguistic_categories"])
                if len(kinds) != len(marks):
                    stats["circumstantial_inference", row["origin"], "unpaired_span_outputs"] += 1
                else:
                    for mark, kind in zip(marks, kinds):
                        if not isinstance(mark, str) or not mark.strip() or kind in {
                            "Circumstantial Inference", "Nonsensical"
                        }:
                            continue
                        hits = list(re.finditer(re.escape(mark.strip()), output))
                        if len(hits) == 1:
                            matching.update((a, b) for a, b in sentences if a <= hits[0].start() < hits[0].end() <= b)
                labels = [(output[a:b], 1, "located_human_error_span", a, b) for a, b in sorted(matching)]
            yield dict(dataset="circumstantial_inference", subset=row["origin"], genre="everyday_dialogue",
                       record_id=f"{row['origin']}/{row['docid']}/{row['model']}/{line}", doc_id=row["docid"],
                       generator=row["model"], query=None, summary=output, sources=[row["dialogue"]],
                       split=None, raw_path=str(csv_path), raw_line=line), labels


def write_jsonl(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--circumstantial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = PunktTokenizer("english")
    baseline = args.project / "data/verifier_efficiency_relational_20261113/benchmark.sqlite"
    db = sqlite3.connect(baseline.resolve().as_uri()+"?mode=ro", uri=True)
    existing = set()
    for genre, docs in db.execute("""
        SELECT DISTINCT d.genre,c.documents_json FROM parent_output p
        JOIN dataset_metadata d USING(dataset_id) JOIN source_context c USING(source_id)
        WHERE d.genre IN ('everyday_dialogue','municipal_meetings','biomedical_research','government_reports')
    """):
        docs = [doc["text"] for doc in json.loads(docs)]
        key = source_key(docs, genre in {"everyday_dialogue", "municipal_meetings"})
        existing.add((genre, key))
        if genre == "biomedical_research":
            existing.add(("research_papers", key))

    stats, candidates, sources, outputs = Counter(), defaultdict(list), {}, {}
    for row, labels in raw_candidates(args.project, args.circumstantial, tokenizer, stats):
        dataset, subset, genre = (row[k] for k in ("dataset","subset","genre"))
        key = (dataset, subset)
        if not row["sources"] or any(not text.strip() for text in row["sources"]):
            stats[key+("missing_source_outputs",)] += 1
            continue
        if not labels:
            stats[key+("no_usable_labels_outputs",)] += 1
            continue
        normalized = source_key(row["sources"], genre in {"everyday_dialogue", "municipal_meetings"})
        if (genre, normalized) in existing:
            stats[key+("baseline_source_overlap_outputs",)] += 1
            continue
        document_id = digest(row["sources"])
        cluster = f"{genre}/{normalized}"
        parent_id = f"{dataset}/{subset}/{row['record_id']}"
        query = None if row.get("query") in (None, "", "n/a") else row["query"]
        sources[document_id] = dict(source_id=document_id, source_cluster_id=cluster, documents=row["sources"])
        outputs[parent_id] = dict(parent_id=parent_id, source_id=document_id, dataset=dataset, subset=subset,
                                  generator=row["generator"], output=row["summary"], query=query,
                                  raw_id=row["record_id"], raw_path=row["raw_path"], raw_line=row["raw_line"])
        for index, (text, label, origin, start, end) in enumerate(labels):
            if start is None or len(tokenizer.tokenize(text)) != 1 or not re.search(r"\w", text):
                stats[key+("unresolved_sentence",)] += 1
                continue
            if label not in (0,1) or "".join(text.split()) != "".join(row["summary"][start:end].split()):
                raise ValueError(f"Invalid label or text offsets in {parent_id}")
            scope = "reservation_dialogue" if "multiwoz" in subset.casefold() else "same_genre_candidate"
            candidates[cluster, document_id, query, compact(text)].append({
                "sample_id": f"{parent_id}#s{index}", "parent_id": parent_id, "source_id": document_id,
                "source_cluster_id": cluster, "dataset": dataset, "subset": subset, "genre": genre,
                "scope": scope, "label": label, "label_origin": origin, "text": text, "start": start, "end": end,
            })
    chosen, conflicts = [], []
    for rows in candidates.values():
        if len({r["label"] for r in rows}) == 1:
            chosen.append(rows[0])
        else:
            conflicts.append(rows)
    args.output.mkdir()
    selected_parents = {r["parent_id"] for r in chosen}
    selected_sources = {r["source_id"] for r in chosen}
    write_jsonl(args.output/"targets.jsonl", chosen)
    write_jsonl(args.output/"outputs.jsonl", (outputs[p] for p in sorted(selected_parents)))
    write_jsonl(args.output/"sources.jsonl", (sources[p] for p in sorted(selected_sources)))
    write_jsonl(args.output/"label_conflicts.jsonl", conflicts)
    by_release, by_genre, source_counts = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for r in chosen:
        by_release[f"{r['dataset']}/{r['subset']}"].update(targets=1, negative=r["label"])
        name = r["scope"] if r["scope"] == "reservation_dialogue" else r["genre"]
        by_genre[name].update(targets=1, negative=r["label"])
        source_counts[name][r["source_cluster_id"]] += 1
    for name, counts in source_counts.items():
        by_genre[name].update(clusters=len(counts), capped20=sum(min(n,20) for n in counts.values()))
    manifest = dict(targets=len(chosen), label_conflict_groups=len(conflicts), by_release=by_release, by_genre=by_genre,
                    exclusions={"/".join(k):v for k,v in sorted(stats.items())}, source_database=str(baseline))
    (args.output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(manifest,ensure_ascii=False))


if __name__ == "__main__":
    main()
