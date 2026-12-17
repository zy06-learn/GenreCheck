"""Read the frozen releases and retain the original provenance of each mapped label."""
from ast import literal_eval
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from itertools import islice
import json
from pathlib import Path
import re

from source_tracing import v4
from organize_verifier_efficiency_datasets import rag_passages

legacy = v4.v3
RAW = Path("data/datasets_raw_20261008")
SUPPLEMENT = Path("data/genre_expansion_20261114/raw")
REPOS = Path("data/candidates_20261007/repos")
EXPERT = REPOS / "chaitanyamalaviya__ExpertQA/data/r2_compiled_anon.jsonl"
STORY = REPOS / "melaniesubbiah__storysumm/storysumm.json"
MIRRORS = {
    "MSumBench-en": "msumbench", "UniSumEval": "unisumeval", "TofuEval": "tofueval",
    "DiverseSumm-LongFormFact": "diversesumm_longformfact", "DiaSumFact": "diasumfact",
    "Koh22-LongSum": "koh22", "Ramprasad24": "ramprasad24", "ScreenEval": "screeneval",
    "RAGTruth-Summary": "ragtruth", "RAGTruth-QA": "ragtruth", "RAGTruth-Data2txt": "ragtruth",
}
SUBSETS = {
    "cnndm": ("news", "cnn_dm"), "cnn/dm": ("news", "cnn_dm"),
    "recent news": ("news", "recent_news"), "diversesumm": ("news", "diversesumm"),
    "pubmed": ("research_papers", "pubmed"), "arxiv": ("research_papers", "arxiv"),
    "govreport": ("government_reports", "govreport"), "marco": ("web_passages", "ms_marco"),
    "meetingbank": ("meetings", "meetingbank"), "qmsum": ("meetings", "qmsum"),
    "mediasum": ("interviews", "mediasum"), "dialogsum": ("dialogue", "dialogsum"),
    "samsum": ("dialogue", "samsum"), "multiwoz": ("dialogue", "multiwoz"),
    "faceval": ("dialogue", "faceval"), "squality": ("narrative", "science_fiction"),
    "tv_transcripts": ("narrative", "tv_scripts"), "storysumm": ("narrative", "short_stories"),
    "billsum": ("law", "billsum"), "wikihow": ("howto", "wikihow"),
    "yelp": ("structured", "yelp"), "expertqa": ("web_passages", "claim_citations"),
    "delucionqa": ("manuals", "gladiator_manual"),
}
ARRAYS = {
    "MSumBench-en": ("summary_sentence", "fv_label", 1, "fv_error_type"),
    "UniSumEval": ("sentences", "fact_verification_label", 0, "fact_verification_error_type"),
    "DiverseSumm-LongFormFact": ("summary_sentence", "faithfulness_sentence", 1, None),
    "Ramprasad24": ("sentence_summary", "label_1_is_error", 0, None),
}
CITATION = re.compile(r"^\s*\[(\d+)\]\s+(https?://\S+)\s*")


@dataclass
class Unit:
    text: str
    native_label: object
    origin: str
    label: int | None
    span: tuple = ()
    exclusion: str = ""
    documents: list | None = None
    detail: dict = field(default_factory=dict)


@dataclass
class Output:
    dataset: str
    subset: str
    path: Path
    line: int
    record_id: str
    native_source_id: str | None
    output: str
    documents: list
    units: list
    generator: str | None = None
    split: str | None = None
    task: str = "summary"
    query: str | None = None
    scope: str = "source_documents"
    source_status: str | None = None
    exclusion: str = ""
    field: str | None = None
    prefix_available: bool = True


def document(text, **metadata):
    return {"text": text, **metadata}


def utterance_document(turns):
    spans, start = [], 0
    for turn in turns:
        spans.append([start, start + len(turn)])
        start += len(turn) + 1
    return document("\n".join(turns), native_turn_spans=spans)


def clean_query(value):
    if isinstance(value, str) and value.strip().casefold() not in {"", "n/a", "none", "na"}:
        return value
    return None


def from_binary(text, label, supported, error=None):
    if type(label) not in (bool, int) or label not in (0, 1):
        return Unit(text, label, "native_sentence", None, exclusion="unmapped_native_label")
    return Unit(text, label, "native_sentence", int(label != supported), detail={"native_error_type": error})


def sentence_arrays(name, ann):
    text_key, label_key, supported, error_key = ARRAYS[name]
    errors = ann.get(error_key) or []
    return [
        from_binary(text, label, supported, errors[i] if i < len(errors) else None)
        for i, (text, label) in enumerate(zip(ann[text_key], ann[label_key], strict=True))
    ]


def overlap(a, b, start, end):
    return max(a, start) < min(b, end)


def ragtruth_units(row, tokenizer):
    text, ann = row["summary"], row["annotation"]
    spans = list(tokenizer.span_tokenize(text))
    errors = ann["labels"]
    for error in errors:
        a, b = error["start"], error["end"]
        if not 0 <= a < b <= len(text) or text[a:b] != error["text"]:
            raise ValueError(f"RAGTruth's native offsets do not match row {row['record_id']}")
        if not any(overlap(start, end, a, b) for start, end in spans):
            raise ValueError(f"RAGTruth error span overlaps no target in {row['record_id']}")
    return [
        Unit(text[a:b], hits, "ragtruth_span_overlap", int(bool(hits)), (a, b),
             detail={"response_quality": ann["quality"]})
        for a, b in spans
        for hits in [[e for e in errors if overlap(a, b, e["start"], e["end"])]]
    ]


def field_lines(value, path=()):
    for key, child in value.items():
        child_path = (*path, key)
        if isinstance(child, dict) and child:
            yield from field_lines(child, child_path)
        else:
            yield ".".join(child_path) + ": " + json.dumps(child, ensure_ascii=False)


def koh_units(output, ann, tokenizer):
    annotators = ann["annotators"]
    valid = len(annotators) == 3 and all(
        len(a["sentence_error_list"]) == len(a["factual_error_type"]) for a in annotators.values()
    )
    clean = valid and all(
        float(a["factual_score"]) == 1 and not a["sentence_error_list"] for a in annotators.values()
    )
    spans = list(tokenizer.span_tokenize(output))
    texts = [legacy.normalize(output[a:b]) for a, b in spans]
    copies = Counter(texts)
    for (start, end), normalized in zip(spans, texts, strict=True):
        records = []
        for voter, a in annotators.items():
            matches = [
                {"text": text, "category": kind}
                for text, kind in zip(a["sentence_error_list"], a["factual_error_type"])
                if legacy.normalize(text) == normalized
            ]
            records.append({"annotator": voter, "score": a["factual_score"], "matching_errors": matches})
        votes = sum(
            any(m["category"] != "GramE" for m in a["matching_errors"]) for a in records
        )
        native = {"annotators": records, "non_grammar_votes": votes}
        if clean:
            yield Unit(output[start:end], native, "koh22_unanimous_clean", 0, (start, end))
        elif valid and votes >= 2 and copies[normalized] == 1:
            yield Unit(output[start:end], native, "koh22_majority_error", 1, (start, end))
        else:
            yield Unit(output[start:end], native, "koh22_votes", None, (start, end),
                       exclusion="ambiguous_koh22_vote")


def mirror_outputs(root, name, tokenizer, limit):
    path = RAW / (name + ".jsonl")
    for line, row in islice(legacy.read_rows(root / path), limit):
        subset = row["subset"]
        if "/" in subset and subset.casefold() != "cnn/dm":
            subset = subset.rsplit("/", 1)[-1]
        ann, output = row["annotation"], row["summary"] or ""
        item = Output(MIRRORS[name], subset.casefold(), path, line, row["record_id"], row["doc_id"],
                      output, [document(t) for t in (row.get("sources") or [])],
                      [], row["generator"], row["split"], source_status=row.get("source_status"))
        if name in ARRAYS:
            text_key, label_key, _, _ = ARRAYS[name]
            texts, labels = ann.get(text_key), ann.get(label_key)
            if not isinstance(texts, list) or not isinstance(labels, list) or not texts or not labels:
                item.exclusion = "missing_native_sentence_annotations"
            elif len(texts) != len(labels):
                item.exclusion = "native_sentence_label_alignment_error"
            else:
                item.units = sentence_arrays(name, ann)
            item.prefix_available = name != "Ramprasad24"
        elif name == "TofuEval":
            item.task, item.query = "topic_summary", clean_query(row["query"])
            item.units = [
                Unit(s["summ_sent"], s["sent_label"], "native_sentence",
                     {"yes": 0, "no": 1}.get(s["sent_label"]),
                     detail={"native_error_type": s.get("type"), "native_sentence_index": s.get("sent_idx")})
                for s in ann["sentences"]
            ]
            item.prefix_available = False
        elif name == "DiaSumFact":
            item.query = clean_query(row["query"])
            if item.subset == "qmsum":
                item.task = "topic_summary"
            for s in ann["sentences"]:
                labels = s["annotation"]
                kinds = {a["error_class"] for a in labels}
                item.units.append(Unit(s["sentence"], labels, "diasumfact_error_types",
                                       int(bool(kinds - {"No Error"})) if kinds else None,
                                       detail={"native_sentence_index": s.get("index")}))
        elif name == "Koh22-LongSum":
            item.units = list(koh_units(output, ann, tokenizer))
        elif name == "ScreenEval":
            sentences = ann["sentences"]
            if len({tuple(s["convo"]) for s in sentences}) != 1:
                raise ValueError(f"ScreenEval conversation differs within {item.record_id}")
            item.documents = [utterance_document(sentences[0]["convo"])]
            if item.generator not in {"gpt4", "longformer"}:
                item.exclusion = "human_or_unknown_generator"
            item.units = [
                Unit(s["inferred_summary"], s["agg_label"], "screeneval_majority",
                     int(not s["agg_label"]) if type(s["agg_label"]) is bool else None,
                     detail={"rel_utt": s["rel_utt"], "agreement": s["agreement"]})
                for s in sentences
            ]
        elif name.startswith("RAGTruth-"):
            if name == "RAGTruth-QA":
                item.task, item.query = "qa", clean_query(row["query"])
                item.scope = "fixed_retrieved_passages"
                item.documents = [document(t) for t in rag_passages(row["sources"])]
            if name == "RAGTruth-Data2txt":
                item.task = "data_to_text"
                data = json.loads(row["sources"][0])
                item.documents = [document("\n".join(field_lines(data)), field_record=data)]
                if item.split != "test":
                    item.exclusion = "auxiliary_official_test_only"
            if ann["quality"] != "good":
                item.exclusion = f"ragtruth_quality_{ann['quality']}"
            if not item.exclusion:
                item.units = ragtruth_units(row, tokenizer)
        yield item


def citation_body(value):
    match = CITATION.match(value)
    if match is None:
        return None, ""
    return (match[1], match[2]), value[match.end():].strip()


def cited_documents(evidence, lookup):
    documents, missing = [], 0
    for value in evidence:
        key, body = citation_body(value)
        if key is not None and not body and len(lookup.get(key, ())) == 1:
            body = next(iter(lookup[key]))
        if key is None or not body:
            missing += 1
        else:
            documents.append(document(body, citation_marker=key[0], url=key[1]))
    return documents, missing


def expert_outputs(root, limit):
    mapping = {"Complete": 0, "Partial": 1, "Incomplete": 1}
    for line, row in islice(legacy.read_rows(root / EXPERT), limit):
        for generator, answer in sorted(row["answers"].items()):
            lookup = defaultdict(set)
            for text in answer["attribution"]:
                key, body = citation_body(text)
                if key is not None and body:
                    lookup[key].add(body)
            units = []
            for claim in answer["claims"]:
                native = claim["support"]
                evidence = claim.get("evidence") or []
                documents, missing = cited_documents(evidence, lookup)
                exclusion = ("excluded_expertqa_native_label" if native not in mapping else
                             "missing_claim_citation_body" if missing or not documents else "")
                units.append(Unit(claim["claim_string"], native, "expertqa_claim_attribution",
                                  mapping.get(native), exclusion=exclusion, documents=documents,
                                  detail={"native_citations": evidence, "missing_citations": missing}))
            yield Output("expertqa", "expertqa", EXPERT, line, f"{line}/{generator}", None,
                         answer["answer_string"], [], units, generator, task="qa", query=row["question"],
                         scope="claim_citations", source_status="claim_evidence_from_release",
                         field=row["metadata"].get("field"))


def story_outputs(root, limit):
    with (root / STORY).open(encoding="utf-8") as f:
        records = json.load(f)
    for line, (key, row) in enumerate(islice(records.items(), limit), 1):
        units = [from_binary(text, lab, 1) for text, lab in zip(row["summary"], row["errors"], strict=True)]
        yield Output("storysumm", "storysumm", STORY, line, key, str(row["story-id"]),
                     " ".join(row["summary"]), [document(row["story"])], units,
                     row["model"], row["split"], prefix_available=False)


def circum_outputs(root, path, tokenizer, limit):
    with (root / path).open(encoding="utf-8", newline="") as stream:
        for line, row in enumerate(islice(csv.DictReader(stream), limit), 2):
            summary = row["summary"]
            spans = list(tokenizer.span_tokenize(summary))
            marks = literal_eval(row["nonfactual_spans"])
            kinds = literal_eval(row["linguistic_categories"])
            evidence = defaultdict(list)
            if len(marks) == len(kinds):
                for mark, kind in zip(marks, kinds, strict=True):
                    if not isinstance(mark, str) or not mark.strip() or kind == "INVALID":
                        continue
                    hits = list(re.finditer(re.escape(mark.strip()), summary))
                    if len(hits) == 1:
                        for a, b in spans:
                            if overlap(a, b, *hits[0].span()):
                                evidence[a, b].append({"text": mark, "category": kind})
            clean = row["factual_error"] == "0" and not marks
            units = []
            for a, b in spans:
                found = evidence[a, b]
                native = {"summary_error_flag": row["factual_error"], "aligned_errors": found}
                if clean or found:
                    units.append(Unit(summary[a:b], native, "circumstantial_inference_annotation",
                                      int(bool(found)), (a, b)))
                else:
                    units.append(Unit(summary[a:b], native, "circumstantial_inference_annotation",
                                      None, (a, b), "no_sentence_level_judgment"))
            subset = row["origin"].casefold()
            yield Output("circumstantial_inference", subset, path, line, str(line), row["docid"],
                         summary, [document(row["dialogue"])], units, row["model"])


def delucion_outputs(root, path, restored, limit):
    mapping = {"Supported": 0, "Neither": 1, "Conflicted": 1}
    with (root / path).open(encoding="utf-8", newline="") as stream:
        for line, row in enumerate(islice(csv.DictReader(stream), limit), 2):
            labels = literal_eval(row["Sentence_labels"])
            units = []
            for sent in literal_eval(row["Answer_sent_tokenized"]):
                key, sep, text = sent.partition(":")
                label = labels.get(key) if sep else None
                units.append(Unit(text.strip() if sep else sent, label, "delucionqa_native_sentence",
                                  mapping.get(label), detail={"native_sentence": sent}))
            sid = row["sample_id"]
            body = restored.get(sid, "")
            yield Output("delucionqa", "delucionqa", path, line, sid, sid, row["Answer"],
                         [document(body)] if body else [], units, None, "test", "qa", row["Question"],
                         "official_rebuilt_manual", exclusion="" if body else "missing_official_manual_context")


def adapter_outputs(root, tokenizer, limit, delucion_context):
    for name in MIRRORS:
        yield from mirror_outputs(root, name, tokenizer, limit)
    yield from expert_outputs(root, limit)
    yield from story_outputs(root, limit)
    for pattern, parser in (
        ("circumstantial_inference_*.csv", circum_outputs), ("delucionqa_original_test_*.csv", delucion_outputs)
    ):
        matches = sorted((root / SUPPLEMENT).glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one raw input for {pattern}; found {len(matches)}")
        extra = tokenizer if parser is circum_outputs else delucion_context
        yield from parser(root, matches[0].relative_to(root), extra, limit)
