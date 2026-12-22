"""Build the benchmark from the released datasets.

  python -m genrecheck.construction.build --raw data/raw --out data/benchmark

1. Every output is split into sentence targets with human labels (genrecheck.construction.releases).
2. Targets without a label, a source, or the question or topic that they answer are left out, and RAGTruth keeps its
   test split.
3. Targets with the same text, source and task are merged; when their labels disagree, all of them are left out.
4. Sources that share a document are connected into one source cluster, the unit of cross-validation and bootstrap.
5. Every source is split into sentences, or into the sentences of each speaker turn in transcripts.

Outputs
  natural.jsonl   one row per target: sources, target, label, genre, task, tokens; `level` = genre|source-length bin
  outputs.jsonl   the full output of each target
  units.jsonl     the source sentences of each source
  counts.json     kept, merged and left-out targets per dataset and reason
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import tiktoken
from nltk.tokenize import PunktTokenizer

from genrecheck.common import GENRES, SRC_BINS, bin_of, join_sources
from genrecheck.construction.releases import READERS, squeeze

# source corpus -> (genre, name of the corpus in the benchmark)
CORPORA = {
    "cnndm": ("news", "cnn_dm"), "cnn/dm": ("news", "cnn_dm"), "recent news": ("news", "recent_news"),
    "diversesumm": ("news", "diversesumm"), "pubmed": ("papers", "pubmed"), "arxiv": ("papers", "arxiv"),
    "govreport": ("reports", "govreport"), "marco": ("web", "ms_marco"), "expertqa": ("web", "claim_citations"),
    "meetingbank": ("meetings", "meetingbank"), "qmsum": ("meetings", "qmsum"), "mediasum": ("interviews", "mediasum"),
    "dialogsum": ("dialogue", "dialogsum"), "samsum": ("dialogue", "samsum"), "multiwoz": ("dialogue", "multiwoz"),
    "faceval": ("dialogue", "faceval"), "squality": ("narrative", "science_fiction"),
    "tv_transcripts": ("narrative", "tv_scripts"), "storysumm": ("narrative", "short_stories"),
}
OUTSIDE = {"billsum", "wikihow"}  # law and how-to texts are outside the eight genres
SPEAKER = re.compile(r"^(?P<speaker>[^:\n]{1,110})[ \t]*:[ \t]*")
SPLIT_RANK = {"test": 0, "val": 1, "dev": 1, "train": 3}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def key(value):
    return sha256(encode(value).encode()).hexdigest()


class Clusters:
    """union-find over sources, their ids in the releases, and their document texts"""

    def __init__(self):
        self.parent = {}

    def root(self, k):
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def connect(self, keys):
        first, *rest = sorted({self.root(k) for k in keys})
        for k in rest:
            self.parent[k] = first


def source_forms(out, genre, documents):
    """how the source is presented; selects the reading rules of the source annotation"""
    if out.task == "qa":
        return ["passages"]
    if genre == "narrative":
        return ["narrative", "transcript"] if out.dataset == "screeneval" else ["narrative"]
    if genre in ("meetings", "interviews", "dialogue"):
        return ["transcript"]
    return ["documents" if len(documents) > 1 else "document"]


def split_document(doc, transcript, tokenizer):
    """(paragraph, turn, speaker, start, end) of every sentence; a speaker label is not part of the sentence"""
    text = doc["text"]
    if "native_turn_spans" in doc:
        blocks = [(a, text[a:b]) for a, b in doc["native_turn_spans"]]
    elif transcript:
        blocks = [(m.start(), m[0]) for m in re.finditer(r"[^\r\n]+", text)]
    else:
        blocks = [(m.start(), m[0]) for m in re.finditer(r"\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)", text)]
    turn, speaker = None, None
    for paragraph, (start, block) in enumerate(blocks):
        if "native_turn_spans" in doc:
            turn, speaker, match = paragraph, None, SPEAKER.match(block)
        else:
            match = SPEAKER.match(block) if transcript and ("\n" in text or "\r" in text) else None
            if match:
                turn = 0 if turn is None else turn + 1
        if match:
            speaker = match["speaker"].strip()
            start, block = start + match.end(), block[match.end():]
        for a, b in tokenizer.span_tokenize(block):
            if block[a:b].strip():
                yield paragraph, turn, speaker, start + a, start + b


def aligned_spans(output, texts):
    """offsets of the sentences in the output, ignoring whitespace: in order when they rebuild the output, else the
    only occurrence of each"""
    chars = [(i, c) for i, c in enumerate(output) if not c.isspace()]
    compact = "".join(c for _, c in chars)
    sentences = ["".join(t.split()) for t in texts]
    if "".join(sentences) == compact:
        end = 0
        for s in sentences:
            start, end = end, end + len(s)
            yield (chars[start][0], chars[end - 1][0] + 1) if s else None
        return
    for s in sentences:
        start = compact.find(s) if s else -1
        found = start >= 0 and compact.find(s, start + 1) == -1
        yield (chars[start][0], chars[start + len(s) - 1][0] + 1) if found else None


def locate(out):
    """unit index -> offsets in the output"""
    spans = {i: u.span for i, u in enumerate(out.units) if u.span}
    todo = [i for i, u in enumerate(out.units) if not u.span and isinstance(u.text, str)]
    if out.dataset == "expertqa":
        for i in todo:
            text = out.units[i].text
            start = out.text.find(text) if text.strip() else -1
            if start >= 0 and out.text.find(text, start + 1) == -1:
                spans[i] = (start, start + len(text))
    elif todo:
        spans.update({i: s for i, s in zip(todo, aligned_spans(out.text, [out.units[i].text for i in todo])) if s})
    return spans


def reason_to_exclude(out, unit, documents):
    if out.exclusion or unit.exclusion:
        return out.exclusion or unit.exclusion
    if unit.label is None:
        return "unmapped_label"
    if not isinstance(unit.text, str) or not unit.text.strip():
        return "empty_target"
    if not documents or not all(d["text"].strip() for d in documents):
        return "missing_source"
    if out.task != "summary" and not out.query:
        return "missing_question_or_topic"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/benchmark")
    args = ap.parse_args()
    tokenizer, encoding = PunktTokenizer("english"), tiktoken.get_encoding("cl100k_base")

    def tokens(text):
        return len(encoding.encode(text, disallowed_special=()))

    sources, outputs, groups, clusters = {}, {}, defaultdict(list), Clusters()
    counts = defaultdict(Counter)
    for reader in READERS:
        for out in reader(Path(args.raw), tokenizer):
            name = out.subset.casefold()
            if name in OUTSIDE:
                continue
            genre, corpus = CORPORA[name]
            count = counts[f"{out.dataset}/{corpus}"]
            parent = f"{out.dataset}/{key(list(out.key))}"
            spans = locate(out)
            if out.exclusion and not out.units:
                count[f"output left out: {out.exclusion}"] += 1
            for i, unit in enumerate(out.units):
                documents = out.documents if unit.documents is None else unit.documents
                if reason := reason_to_exclude(out, unit, documents):
                    count[f"left out: {reason}"] += 1
                    continue
                forms = source_forms(out, genre, documents)
                sid = key([out.scope, forms, documents])
                sources[sid] = documents, forms
                links = [sid] + ([f"native/{corpus}/{out.source_id}"] if out.source_id is not None else [])
                links += ([f"question/{key(squeeze(out.query).casefold())}"] if out.task == "qa" else
                          [f"text/{key(squeeze(d['text']).casefold())}" for d in documents])
                clusters.connect(links)
                target, span = f"{parent}/s{i}", spans.get(i)
                text = out.text[span[0]:span[1]] if span else ""
                if squeeze(text) == squeeze(unit.text):
                    owner, full = parent, out.text
                else:  # the release gives the sentence, but not in the form in which it stands in the output
                    owner, full, text, span = f"{target}/native_target", unit.text, unit.text, (0, len(unit.text))
                outputs[owner] = full
                query = out.query if out.task != "summary" else None
                groups[sid, out.task, query, squeeze(text)].append({
                    "id": target, "parent_id": owner, "dataset": out.dataset, "subset": corpus, "genre": genre,
                    "task": out.task, "source_forms": forms, "original_split": out.split, "source_id": sid,
                    "generator": out.generator, "query": query,
                    "query_type": {"qa": "question", "topic_summary": "topic"}.get(out.task, "none"),
                    "summary": text, "target_span": list(span), "faithful": unit.label == 0})

    rows, source_tokens = [], {}
    for group in groups.values():
        name = f"{group[0]['dataset']}/{group[0]['subset']}"
        if len({r["faithful"] for r in group}) > 1:
            counts[name]["left out: conflicting labels"] += len(group)
            continue
        kept = min(group, key=lambda r: (SPLIT_RANK.get(r["original_split"], 2),
                                         r["parent_id"].endswith("/native_target"), r["id"]))
        counts[name]["merged duplicates"] += len(group) - 1
        if kept["dataset"] == "ragtruth" and kept["original_split"] != "test":
            counts[name]["left out: training split"] += 1
            continue
        sid = kept["source_id"]
        texts = [d["text"] for d in sources[sid][0]]
        if sid not in source_tokens:
            source_tokens[sid] = tokens(join_sources(texts))
        counts[name]["kept"] += 1
        rows.append({**kept, "source_cluster_id": key(clusters.root(sid)), "sources": texts,
                     "ref_tokens": {"sources": source_tokens[sid], "summary": tokens(kept["summary"])},
                     "level": f"{kept['genre']}|{bin_of(source_tokens[sid], SRC_BINS)}"})
    bins = [name for _, name in SRC_BINS]
    rows.sort(key=lambda r: (GENRES.index(r["genre"]), bins.index(r["level"].split("|")[1]), r["ref_tokens"]["sources"],
                             r["id"]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "natural.jsonl", "x", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(out / "outputs.jsonl", "x", encoding="utf-8") as f:
        for p in sorted({r["parent_id"] for r in rows}):
            f.write(json.dumps({"parent_id": p, "output": outputs[p]}, ensure_ascii=False) + "\n")
    with open(out / "units.jsonl", "x", encoding="utf-8") as f:
        for sid in sorted(source_tokens):
            documents, forms = sources[sid]
            units = []
            for d, doc in enumerate(documents):
                for order, (paragraph, turn, speaker, a, b) in enumerate(split_document(doc, "transcript" in forms, tokenizer)):
                    text = doc["text"][a:b]
                    units.append({"id": f"{sid}/d{d}/u{order}", "doc": d, "order": order, "start": a, "end": b,
                                  "text": text, "tokens": tokens(text), "turn": turn, "speaker": speaker,
                                  "paragraph": paragraph})
            f.write(json.dumps({"source_id": sid, "units": units}, ensure_ascii=False) + "\n")
    (out / "counts.json").write_text(json.dumps(counts, indent=1, sort_keys=True))
    print(len(rows), "targets,", len(source_tokens), "sources,", len({r["source_cluster_id"] for r in rows}), "clusters")


if __name__ == "__main__":
    main()
