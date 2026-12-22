"""Readers of the twelve released datasets: outputs, their sentences or claims, and the mapped human labels.

Every reader yields `Output` records. A unit is one sentence (or one claim in ExpertQA) with label 0 = supported and
1 = unsupported, partial support included. The label is the one that the release gives for the sentence; where a release
marks spans or gives several votes, the rule is stated at the reader. A unit without a usable label carries the reason
in `exclusion`. Files are read from data/raw as laid out by scripts/download_data.py.
"""
import ast
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from genrecheck.common import read_jsonl

csv.field_size_limit(sys.maxsize)
CITATION = re.compile(r"^\s*\[(\d+)\]\s+(https?://\S+)\s*")
PASSAGE = re.compile(r"(?im)^passage\s+(\d+)\s*:[ \t]*")
# file names that enter the hash of the target ids; they keep the ids of the released tables stable
ID_KEY = {
    **{name: f"data/datasets_raw_20261008/{name}.jsonl" for name in (
        "MSumBench-en", "UniSumEval", "TofuEval", "DiverseSumm-LongFormFact", "DiaSumFact", "Koh22-LongSum",
        "Ramprasad24", "ScreenEval", "RAGTruth-Summary", "RAGTruth-QA")},
    "ExpertQA": "data/candidates_20261007/repos/chaitanyamalaviya__ExpertQA/data/r2_compiled_anon.jsonl",
    "StorySumm": "data/candidates_20261007/repos/melaniesubbiah__storysumm/storysumm.json",
    "Circumstantial": "data/genre_expansion_20261114/raw/circumstantial_inference_06e14ea.csv",
}


@dataclass
class Unit:
    text: str
    label: int | None
    span: tuple = ()  # character offsets in the output, when the release gives them
    exclusion: str = ""
    documents: list | None = None  # own source of a claim (ExpertQA)


@dataclass
class Output:
    dataset: str
    subset: str
    key: tuple  # (file, line, record id)
    source_id: str | None  # id of the source document in the release
    text: str
    documents: list
    units: list = field(default_factory=list)
    generator: str | None = None
    split: str | None = None
    task: str = "summary"
    query: str | None = None
    scope: str = "source_documents"
    exclusion: str = ""


def document(text, **metadata):
    return {"text": text, **metadata}


def parsed(x):
    """containers that a release stores as strings"""
    if isinstance(x, str) and x[:1] in "[{":
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(x)
            except (ValueError, SyntaxError):
                return x
    return x


def load(path):
    """json, jsonl, or a json list per split"""
    text = Path(path).read_text(encoding="utf-8")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [x for s in rows for x in s] if isinstance(rows, list) and rows and isinstance(rows[0], list) else rows


def clean_query(value):
    return value if isinstance(value, str) and value.strip().casefold() not in {"", "n/a", "none", "na"} else None


def squeeze(text):
    return " ".join(text.split())


def binary(text, label, supported):
    if type(label) not in (bool, int) or label not in (0, 1):
        return Unit(text, None, exclusion="unmapped_label")
    return Unit(text, int(label != supported))


def sentence_labels(out, texts, labels, supported):
    if not isinstance(texts, list) or not isinstance(labels, list) or not texts or not labels:
        out.exclusion = "missing_sentence_annotations"
    elif len(texts) != len(labels):
        out.exclusion = "sentences_and_labels_differ_in_number"
    else:
        out.units = [binary(t, l, supported) for t, l in zip(texts, labels)]
    return out


def overlap(a, b, start, end):
    return max(a, start) < min(b, end)


# ------------------------------------------------------------------------------------------ sentence labels
def msumbench(raw, _):
    for n, r in enumerate(load(raw / "DISL-Lab__MSumBench/dataset/msumbench_en_v2.jsonl"), 1):
        out = Output("msumbench", r["dataset"], (ID_KEY["MSumBench-en"], n, str(r["uid"])), str(r["doc_id"]),
                     r["summary"], [document(r["input_text"])], generator=r["summary_model"])
        yield sentence_labels(out, parsed(r["summary_sentence"]), parsed(r["fv_label"]), 1)


def unisumeval(raw, _):
    for n, r in enumerate(read_jsonl(raw / "DISL-Lab__UniSumEval-v1.0/data/unisumeval_faithfulness.jsonl"), 1):
        out = Output("unisumeval", r["source"], (ID_KEY["UniSumEval"], n, str(n - 1)),
                     None if r.get("doc_id") is None else str(r["doc_id"]), r["summary"],
                     [document(r["input_context"])], generator=r["model"])
        yield sentence_labels(out, parsed(r["sentences"]), parsed(r["fact_verification_label"]), 0)


def diversesumm(raw, _):
    path = raw / "meetdavidwan__longformfact/data/metric_benchmark/diversesumm.jsonl"
    for n, r in enumerate(read_jsonl(path), 1):
        sid = r.get("id") or r.get("doc_id")
        out = Output("diversesumm_longformfact", r.get("dataset_name") or "news",
                     (ID_KEY["DiverseSumm-LongFormFact"], n, str(n - 1)), None if sid is None else str(sid),
                     r["summary"], [document(d) for d in r["documents"]], generator=r.get("model"))
        yield sentence_labels(out, parsed(r["summary_sentence"]), parsed(r["faithfulness_sentence"]), 1)


def zero_shot(raw, _):
    """Ramprasad et al. (2024), in the release of FineSumFact"""
    n = 0
    for split in ("train", "test"):
        for r in load(raw / f"DISL-Lab__FineSumFact/dataset/human_label_{split}.json"):
            if "faceval_domains" not in r["source"]:
                continue
            n += 1
            sentences = parsed(r["model_summary"])
            out = Output("ramprasad24", r["source"].split("_")[0], (ID_KEY["Ramprasad24"], n, str(r["id"])), None,
                         " ".join(sentences) if isinstance(sentences, list) else sentences, [document(r["doc"])],
                         split=split)
            yield sentence_labels(out, sentences, parsed(r["label"]), 0)


def tofueval(raw, _):
    base = raw / "amazon-science__tofueval"
    ids = json.loads((base / "document_ids_dev_test_split.json").read_text())
    wanted = {c: set(ids["dev"][c]) | set(ids["test"][c]) for c in ("mediasum", "meetingbank")}
    transcripts = {}
    for r in read_jsonl(raw / "nbroad__mediasum/test.json"):
        if r["id"] in wanted["mediasum"]:
            transcripts["mediasum", r["id"]] = "\n".join(f"{s}: {u}" for s, u in zip(r["speaker"], r["utt"])).strip()
    with open(raw / "lytang__MeetingBank-transcript/test.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["meeting_id"] in wanted["meetingbank"]:
                transcripts["meetingbank", r["meeting_id"]] = r["source"]
    n = 0
    for corpus in ("mediasum", "meetingbank"):
        for split in ("dev", "test"):
            groups = defaultdict(list)
            with open(base / f"factual_consistency/{corpus}_factual_eval_{split}.csv", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    groups[r["doc_id"], r["topic"], r["model_name"]].append(r)
            for (doc, topic, model), rows in groups.items():
                n += 1
                rows.sort(key=lambda x: int(x["sent_idx"]))
                text = transcripts.get((corpus, doc))
                yield Output("tofueval", corpus, (ID_KEY["TofuEval"], n, f"{corpus}:{split}:{doc}:{topic}:{model}"), doc,
                             " ".join(x["summ_sent"] for x in rows), [document(text)] if text else [],
                             [Unit(x["summ_sent"], {"yes": 0, "no": 1}.get(x["sent_label"])) for x in rows],
                             model, split, "topic_summary", clean_query(topic))


def diasumfact(raw, _):
    """unsupported when the release names at least one error type"""
    n = 0
    for dialog, r in load(raw / "731935354__Dia-Sum-Fact/annotations.json").items():
        text = "\n".join(u if isinstance(u, str) else ": ".join(str(x) for x in u.values()) for u in r["utterances"])
        for model, a in r["annotations"].items():
            n += 1
            units = []
            for s in a["sentence_annotations"]:
                kinds = {e["error_class"] for e in s["annotation"]}
                units.append(Unit(s["sentence"], int(bool(kinds - {"No Error"})) if kinds else None))
            corpus = r["dataset_name"].casefold()
            yield Output("diasumfact", corpus, (ID_KEY["DiaSumFact"], n, f"{dialog}:{model}"), str(dialog),
                         a["model_prediction"], [document(text)], units, model,
                         task="topic_summary" if corpus == "qmsum" else "summary", query=clean_query(r["query"]))


def screeneval(raw, _):
    """majority label of the release; human-written summaries are left out"""
    table = json.loads((raw / "blattimer__ScreenEval/screen_eval.json").read_text())
    groups = defaultdict(list)
    for k in sorted(table["convo_id"], key=int):
        groups[table["convo_id"][k], table["summary_id"][k]].append(k)
    for n, ((convo, model), keys) in enumerate(groups.items(), 1):
        turns = table["convo"][keys[0]]
        spans, start = [], 0
        for turn in turns:
            spans.append([start, start + len(turn)])
            start += len(turn) + 1
        labels = [table["agg_label"][k] for k in keys]
        yield Output("screeneval", "tv_transcripts", (ID_KEY["ScreenEval"], n, f"{convo}:{model}"), str(convo),
                     re.sub(r"</?mark>|<\\mark>", "", table["annotated_summary"][keys[0]]).strip(),
                     [document("\n".join(turns), native_turn_spans=spans)],
                     [Unit(table["inferred_summary"][k], int(not l) if type(l) is bool else None)
                      for k, l in zip(keys, labels)],
                     model, exclusion="" if model in {"gpt4", "longformer"} else "human_or_unknown_generator")


def storysumm(raw, _):
    rows = json.loads((raw / "melaniesubbiah__storysumm/storysumm.json").read_text(encoding="utf-8"))
    for n, (k, r) in enumerate(rows.items(), 1):
        yield Output("storysumm", "storysumm", (ID_KEY["StorySumm"], n, k), str(r["story-id"]), " ".join(r["summary"]),
                     [document(r["story"])], [binary(t, l, 1) for t, l in zip(r["summary"], r["errors"], strict=True)],
                     r["model"], r["split"])


# ------------------------------------------------------------------------------------------ marked spans and votes
def ragtruth(raw, tokenizer):
    """A sentence is unsupported when an annotated error span overlaps it. Only responses of good quality are used."""
    base = raw / "ParticleMedia__RAGTruth/dataset"
    sources = {r["source_id"]: r for r in read_jsonl(base / "source_info.jsonl")}
    responses = list(read_jsonl(base / "response.jsonl"))
    for kind in ("Summary", "QA"):
        n = 0
        for r in responses:
            s = sources[r["source_id"]]
            if s["task_type"] != kind:
                continue
            n += 1
            out = Output("ragtruth", s["source"], (ID_KEY[f"RAGTruth-{kind}"], n, str(r["id"])), str(r["source_id"]),
                         r["response"], [], generator=r["model"], split=r["split"])
            if kind == "QA":
                text = s["source_info"]["passages"]
                starts = list(PASSAGE.finditer(text))
                if [m[1] for m in starts] != ["1", "2", "3"]:
                    raise ValueError(f"three ordered passages expected in RAGTruth source {r['source_id']}")
                ends = [m.start() for m in starts[1:]] + [len(text)]
                out.documents = [document(text[m.end():e].strip()) for m, e in zip(starts, ends)]
                out.task, out.scope = "qa", "fixed_retrieved_passages"
                out.query = clean_query(s["source_info"]["question"])
            else:
                out.documents = [document(s["source_info"])]
            if r["quality"] != "good":
                out.exclusion = f"ragtruth_quality_{r['quality']}"
            else:
                out.units = [Unit(out.text[a:b], int(any(overlap(a, b, e["start"], e["end"]) for e in r["labels"])), (a, b))
                             for a, b in tokenizer.span_tokenize(out.text)]
            yield out


def longsum(raw, tokenizer):
    """Koh et al. (2022), three annotators per summary. Supported: every annotator finds the summary free of errors.
    Unsupported: at least two annotators mark the sentence with an error other than grammar. Other sentences have no
    label."""
    base = raw / "huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization"
    rows = load(base / "robust_long_abstractive_human_annotation_dataset.jsonl")
    documents = json.loads((raw / "koh22_documents.json").read_text())
    for n, (r, a) in enumerate(zip(rows, load(base / "annotation_data.jsonl")), 1):
        text = documents.get(f"{r['dataset']}:{r['dataset_id']}")
        votes = [{k: parsed(v) for k, v in parsed(x).items()} for x in a.values()]
        valid = len(votes) == 3 and all(len(v["sentence_error_list"]) == len(v["factual_error_type"]) for v in votes)
        clean = valid and all(float(v["factual_score"]) == 1 and not v["sentence_error_list"] for v in votes)
        summary = r["model_summary"]
        spans = list(tokenizer.span_tokenize(summary))
        copies = Counter(squeeze(summary[s:e]) for s, e in spans)
        units = []
        for s, e in spans:
            sentence = squeeze(summary[s:e])
            errors = sum(any(squeeze(t) == sentence and kind != "GramE"
                             for t, kind in zip(v["sentence_error_list"], v["factual_error_type"])) for v in votes)
            label = 0 if clean else 1 if valid and errors >= 2 and copies[sentence] == 1 else None
            units.append(Unit(summary[s:e], label, (s, e), "" if label is not None else "no_clear_vote"))
        yield Output("koh22", r["dataset"], (ID_KEY["Koh22-LongSum"], n, f"{r['dataset']}:{r['dataset_id']}:{r['model_type']}"),
                     str(r["dataset_id"]), summary, [document(text)] if text else [], units, r["model_type"])


def circumstantial(raw, tokenizer):
    """A sentence is unsupported when it holds an annotated span, and supported when the summary has no error."""
    with open(raw / "circumstantial_inference/annotations.csv", encoding="utf-8", newline="") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            summary = r["summary"]
            spans = list(tokenizer.span_tokenize(summary))
            marks, kinds = ast.literal_eval(r["nonfactual_spans"]), ast.literal_eval(r["linguistic_categories"])
            wrong = set()
            for mark, kind in zip(marks, kinds) if len(marks) == len(kinds) else ():
                if isinstance(mark, str) and mark.strip() and kind != "INVALID":
                    hits = list(re.finditer(re.escape(mark.strip()), summary))
                    if len(hits) == 1:
                        wrong |= {(a, b) for a, b in spans if overlap(a, b, *hits[0].span())}
            clean = r["factual_error"] == "0" and not marks
            units = [Unit(summary[a:b], int((a, b) in wrong), (a, b)) if clean or (a, b) in wrong else
                     Unit(summary[a:b], None, (a, b), "no_sentence_label") for a, b in spans]
            yield Output("circumstantial_inference", r["origin"], (ID_KEY["Circumstantial"], n, str(n)), r["docid"],
                         summary, [document(r["dialogue"])], units, r["model"])


# ------------------------------------------------------------------------------------------ claims with citations
def expertqa(raw, _):
    """claims with their cited passages; complete support = supported, partial or incomplete support = unsupported"""
    def citation(value):
        m = CITATION.match(value)
        return (None, "") if m is None else ((m[1], m[2]), value[m.end():].strip())

    path = raw / "chaitanyamalaviya__ExpertQA/data/r2_compiled_anon.jsonl"
    for n, r in enumerate(read_jsonl(path), 1):
        for generator, answer in sorted(r["answers"].items()):
            bodies = defaultdict(set)
            for text in answer["attribution"]:
                key, body = citation(text)
                if key is not None and body:
                    bodies[key].add(body)
            units = []
            for claim in answer["claims"]:
                documents, missing = [], False
                for value in claim.get("evidence") or []:
                    key, body = citation(value)
                    if key is not None and not body and len(bodies.get(key, ())) == 1:
                        body = next(iter(bodies[key]))
                    if key is None or not body:
                        missing = True
                    else:
                        documents.append(document(body, citation_marker=key[0], url=key[1]))
                label = {"Complete": 0, "Partial": 1, "Incomplete": 1}.get(claim["support"])
                units.append(Unit(claim["claim_string"], label, documents=documents, exclusion=(
                    "unmapped_label" if label is None else "missing_citation" if missing or not documents else "")))
            yield Output("expertqa", "expertqa", (ID_KEY["ExpertQA"], n, f"{n}/{generator}"), None,
                         answer["answer_string"], [], units, generator, task="qa", query=r["question"],
                         scope="claim_citations")


READERS = [msumbench, unisumeval, tofueval, diversesumm, diasumfact, longsum, zero_shot, screeneval, ragtruth, expertqa,
           storysumm, circumstantial]
