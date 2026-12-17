"""Freeze the agreed raw releases into the four source-tracing input tables."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import time

from nltk.tokenize import PunktTokenizer
import tiktoken

from raw_adapters import SUBSETS, adapter_outputs, legacy
from source_tracing import v4
from build_relational_verification_data import RELEASES as BASE_RELEASES, SPEAKER, SourceClusters
from organize_verifier_efficiency_datasets import indexed_spans

OUTPUTS = ("sources", "source_units", "outputs", "targets", "exclusions", "target_aliases", "external_references")
FAMILIES = {
    "news": "written_informational", "government_reports": "written_informational",
    "research_papers": "written_informational", "web_passages": "written_informational",
    "meetings": "spoken_interactive", "interviews": "spoken_interactive", "dialogue": "spoken_interactive",
    "narrative": "narrative", "law": "auxiliary", "howto": "auxiliary",
    "manuals": "auxiliary", "structured": "auxiliary",
}
RELEASES = {
    **{k: description[1] for k, description in BASE_RELEASES.items()},
    "storysumm": "https://github.com/melaniesubbiah/storysumm",
    "screeneval": "https://huggingface.co/datasets/blattimer/ScreenEval",
    "delucionqa": "https://github.com/boschresearch/DelucionQA",
    "diasumfact": "https://github.com/731935354/Dia-Sum-Fact",
    "koh22": "https://github.com/huankoh/How-Far-are-We-from-Robust-Long-Abstractive-Summarization",
    "ramprasad24": "https://github.com/DISL-Lab/FineSumFact",
}


def key(value):
    return sha256(v4.pilot.encode(value).encode()).hexdigest()


def emit(stream, row):
    stream.write(v4.pilot.encode(row) + "\n")


def progress(event, **data):
    print(v4.pilot.encode({"event": event, **data}), flush=True)


def source_forms(item, genre, documents):
    if item.task == "qa":
        return ["passages"]
    if genre == "structured":
        return ["fields"]
    if genre == "narrative":
        return ["narrative", "transcript"] if item.dataset == "screeneval" else ["narrative"]
    if genre in {"meetings", "interviews", "dialogue"}:
        return ["transcript"]
    return ["documents" if len(documents) > 1 else "document"]


def document_units(doc, forms, tokenizer):
    text = doc["text"]
    if "fields" in forms:
        for order, match in enumerate(re.finditer(r"[^\n]+", text)):
            yield order, order, None, None, match.group(), *match.span()
        return
    if "native_turn_spans" in doc:
        order = 0
        for turn, (start, end) in enumerate(doc["native_turn_spans"]):
            part = text[start:end]
            speaker = None
            if match := SPEAKER.match(part):
                speaker = match["speaker"].strip()
                part = part[match.end():]
                start += match.end()
            for a, b in tokenizer.span_tokenize(part):
                if part[a:b].strip():
                    yield order, turn, turn, speaker, part[a:b], start + a, start + b
                    order += 1
        return
    yield from legacy.source_units(doc, "transcript" in forms, tokenizer)


def locate_targets(item):
    pending = [unit.text for unit in item.units if not unit.span and isinstance(unit.text, str)]
    if not pending:
        return {}
    if item.dataset == "expertqa":
        result = {}
        for text in set(pending):
            start = item.output.find(text) if text.strip() else -1
            if start >= 0 and item.output.find(text, start + 1) == -1:
                result[text] = (start, start + len(text))
        return result
    positions = iter(indexed_spans(item.output, pending))
    return {i: next(positions) for i, unit in enumerate(item.units)
            if not unit.span and isinstance(unit.text, str)}


def ranking(row):
    return (
        {"test": 0, "val": 1, "dev": 1, "train": 3}.get(row["original_split"], 2),
        row["parent_id"].endswith("/native_target"),
        row["sample_id"],
    )


def write_sources(source_records, selected, clusters, streams, tokenizer, encoding):
    unit_count = 0
    for sid in sorted(selected):
        documents, forms = source_records[sid]
        total = 0
        for doc_order, content in enumerate(documents):
            doc = {"document_id": f"d{doc_order}", **content}
            total += len(encoding.encode_ordinary(doc["text"]))
            count = 0
            for order, paragraph, turn, speaker, text, a, b in document_units(doc, forms, tokenizer):
                if not text.strip() or doc["text"][a:b] != text:
                    raise ValueError(f"Invalid unit span in {sid} document {doc_order}")
                emit(streams["source_units"], {
                    "unit_id": f"{sid}/d{doc_order}/u{order}", "source_id": sid,
                    "document_order": doc_order, "unit_order": order, "paragraph": paragraph,
                    "speaker": speaker, "turn": turn, "char_span": [a, b], "text": text,
                    "tokens": len(encoding.encode_ordinary(text)),
                })
                count += 1
            if not count:
                raise ValueError(f"No units in a non-empty document of {sid}")
            unit_count += count
        emit(streams["sources"], {
            "source_id": sid, "source_cluster_id": key(clusters.root(sid)), "source_tokens": total,
            "documents": [{"document_id": f"d{i}", **doc} for i, doc in enumerate(documents)],
        })
    return unit_count


def build(root, out, limit=None, delucion_context=None):
    start = time.monotonic()
    out.mkdir()
    tokenizer = PunktTokenizer("english")
    encoding = tiktoken.get_encoding("cl100k_base")
    restored = {}
    if delucion_context is not None:
        with delucion_context.open(encoding="utf-8") as f:
            for row in map(json.loads, f):
                restored[row["sample_id"]] = row["context"]
    clusters, source_records = SourceClusters(), {}
    groups = defaultdict(list)
    paths = defaultdict(set)
    counts = defaultdict(Counter)
    n_outputs = 0
    with ExitStack() as stack:
        streams = {name: stack.enter_context((out / f"{name}.jsonl").open("x", encoding="utf-8"))
                   for name in OUTPUTS}
        for item in adapter_outputs(root, tokenizer, limit, restored):
            genre, sub_source = SUBSETS[item.subset]
            family = FAMILIES[genre]
            bucket = counts[f"{item.dataset}/{sub_source}"]
            bucket["raw_outputs"] += 1
            bucket["raw_units"] += len(item.units)
            paths[item.path].add(item.dataset)
            parent_id = f"{item.dataset}/{key([str(item.path), item.line, item.record_id])}"
            raw = {"path": str(item.path), "line_or_record_index": item.line, "record_id": item.record_id}
            parent = {"parent_id": parent_id, "output": item.output,
                      "prefix_available": item.prefix_available, "dataset": item.dataset,
                      "generator": item.generator, "original_split": item.split, "raw": raw}
            emit(streams["outputs"], parent)
            n_outputs += 1
            context = ({"type": "question", "text": item.query} if item.task == "qa" else
                       {"type": "topic", "text": item.query} if item.task == "topic_summary" else
                       {"type": "none", "text": None})
            if item.exclusion and not item.units:
                emit(streams["exclusions"], {**raw, "dataset": item.dataset, "sub_source": sub_source,
                                             "parent_id": parent_id, "reason": item.exclusion})
                bucket["excluded_outputs/" + item.exclusion] += 1
            positions = locate_targets(item)
            own_source = None
            for i, unit in enumerate(item.units):
                target_id = f"{parent_id}/s{i}"
                chosen_docs = item.documents if unit.documents is None else unit.documents
                reason = item.exclusion or unit.exclusion
                if not reason and unit.label is None:
                    reason = "unmapped_native_label"
                if not reason and (not isinstance(unit.text, str) or not unit.text.strip()):
                    reason = "empty_native_target"
                if not reason and not (chosen_docs and all(d["text"].strip() for d in chosen_docs)):
                    reason = "missing_source"
                if not reason and context["type"] != "none" and not context["text"]:
                    reason = "missing_context"
                native_detail = {k: v for k, v in unit.detail.items() if k not in {"rel_utt", "agreement"}}
                target = {
                    "sample_id": target_id, "parent_id": parent_id, "target": unit.text, "raw": raw,
                    "native_label": unit.native_label, "label_origin": unit.origin, "native_detail": native_detail,
                    "label": unit.label, "dataset": item.dataset, "sub_source": sub_source, "genre": genre,
                    "family": family, "generator": item.generator, "original_split": item.split,
                    "context": context, "scope": item.scope, "source_status": item.source_status,
                    "native_unit_index": i, "field": item.field,
                }
                if "rel_utt" in unit.detail:
                    emit(streams["external_references"], {"sample_id": target_id, **unit.detail})
                if reason:
                    emit(streams["exclusions"], {**target, "reason": reason})
                    bucket["excluded_units/" + reason] += 1
                    continue
                forms = source_forms(item, genre, chosen_docs)
                if unit.documents is None and own_source is not None:
                    sid = own_source
                else:
                    sid = key([item.scope, forms, chosen_docs])
                    if sid not in source_records:
                        source_records[sid] = chosen_docs, forms
                    links = [sid]
                    if item.native_source_id is not None:
                        links.append(f"native/{sub_source}/{item.native_source_id}")
                    if item.task != "qa":
                        links.extend(f"text/{key(legacy.normalize(d['text']).casefold())}" for d in chosen_docs)
                    else:
                        links.append(f"question/{key(legacy.normalize(item.query).casefold())}")
                    clusters.connect(links)
                    if unit.documents is None:
                        own_source = sid
                span = unit.span or positions.get(unit.text if item.dataset == "expertqa" else i)
                fragment = item.output[span[0]:span[1]] if span and span[0] is not None else ""
                if not fragment or legacy.normalize(fragment) != legacy.normalize(unit.text):
                    target_parent = f"{target_id}/native_target"
                    emit(streams["outputs"], {
                        **parent, "parent_id": target_parent, "native_parent_id": parent_id,
                        "output": unit.text, "prefix_available": False, "output_kind": "native_target_excerpt",
                    })
                    fragment, span = unit.text, (0, len(unit.text))
                    target["parent_id"] = target_parent
                    n_outputs += 1
                    bucket["native_target_excerpt"] += 1
                target.update(target=fragment, target_span=list(span), source_id=sid, exclusion=None,
                              native_target=unit.text, setting={"task": item.task, "source_forms": forms})
                groups[sid, item.task, context["text"], legacy.normalize(fragment)].append(target)
                bucket[f"mapped/{unit.label}"] += 1

        progress("mapped", source_contexts=len(source_records), deduplication_groups=len(groups),
                 seconds=round(time.monotonic() - start, 3))
        selected, totals = set(), Counter()
        for group in groups.values():
            if len({row["label"] for row in group}) > 1:
                group_id = key(sorted(row["sample_id"] for row in group))
                totals["conflict_groups"] += 1
                for row in group:
                    bucket = counts[f"{row['dataset']}/{row['sub_source']}"]
                    bucket[f"conflict/{row['label']}"] += 1
                    totals["conflicting_targets"] += 1
                    emit(streams["exclusions"], {**row, "reason": "conflicting_human_labels", "group_id": group_id})
                continue
            kept, *aliases = sorted(group, key=ranking)
            sid = kept["source_id"]
            kept["source_cluster_id"] = key(clusters.root(sid))
            emit(streams["targets"], kept)
            selected.add(sid)
            totals[f"retained/{kept['label']}"] += 1
            counts[f"{kept['dataset']}/{kept['sub_source']}"][f"retained/{kept['label']}"] += 1
            for row in aliases:
                counts[f"{row['dataset']}/{row['sub_source']}"][f"alias/{row['label']}"] += 1
                totals["aliases"] += 1
                emit(streams["target_aliases"], {**row, "representative_id": kept["sample_id"]})
        unit_count = write_sources(source_records, selected, clusters, streams, tokenizer, encoding)

    input_files = {
        str(path): {"sha256": v4.batch.file_hash(root / path),
                    "size_bytes": (root / path).stat().st_size,
                    "releases": {name: RELEASES.get(name) for name in sorted(datasets)}}
        for path, datasets in sorted(paths.items())
    }
    if delucion_context is not None:
        input_files["restored_delucion_context"] = {
            "path": str(delucion_context), "sha256": v4.batch.file_hash(delucion_context)
        }
    v4.pilot.write_new(out / "counts.json", {
        "totals": dict(totals), "by_dataset_and_sub_source": dict(counts),
        "outputs": n_outputs, "sources": len(selected), "source_units": unit_count,
    })
    manifest = {
        "schema": "svb-raw-v4-settings-inputs", "raw_inputs": input_files,
        "label_mapping": {"0": "supported", "1": "unsupported_including_partial"},
        "raw_rows_per_input_limit": limit, "nltk": version("nltk"), "tokenizer": "English Punkt",
        "tiktoken": version("tiktoken"), "source_tokenizer": "cl100k_base",
        "source_units_sha256": v4.batch.file_hash(Path(legacy.source_units.__code__.co_filename)),
        "scripts_sha256": {name: v4.batch.file_hash(Path(__file__).with_name(name))
                           for name in ("build_raw_tables.py", "raw_adapters.py")},
        "files_sha256": {path.name: v4.batch.file_hash(path) for path in sorted(out.iterdir())},
        "seconds": round(time.monotonic() - start, 3),
    }
    v4.pilot.write_new(out / "data.complete.json", manifest)
    progress("data_complete", directory=str(out), seconds=manifest["seconds"], **totals)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows-per-input", type=int)
    parser.add_argument("--delucion-context", type=Path)
    args = parser.parse_args()
    build(args.project, args.output, args.rows_per_input, args.delucion_context)


if __name__ == "__main__":
    main()
