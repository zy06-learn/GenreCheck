"""Read next-stage releases and restore public sources by ID; no inference or new labels.

Collectors return raw records consumed by classify_public_samples.py. Running this
file writes next_stage_release_audit.json: release counts, label distributions in
their original vocabularies, restoration checks and exclusions. Labels are never
converted here; mapping proposals live in next_stage_overrides.json.
"""
import csv
import difflib
import hashlib
import html
import io
import json
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from html.parser import HTMLParser
from statistics import mean

from summarize_public_files import DATA, ROOT, read

csv.field_size_limit(sys.maxsize)
XLSUM_LANGS = ("english", "spanish", "russian", "turkish", "vietnamese")
LONGNOVEL_TIERS = ("16k", "32k", "64k", "100k")
# Same exclusion list and unit filter as longeval/results_utils.py read_mturk_data.
LONGEVAL_EXCLUDED_WORKERS = {"A1KPNR32IOU0TP", "A8OTFKR8I2PL0", "A3DC192EMQSNUQ"}


def path(repo, name):
    return DATA / repo.replace("/", "__") / name


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def alnum(text):
    return re.sub(r"[^\w]", "", text.lower())


# ---------------------------------------------------------------- restoration
@lru_cache(maxsize=None)
def tofueval_sources():
    """MediaSum/MeetingBank transcripts keyed by TofuEval doc_id (README procedure)."""
    ids = read("amazon-science/tofueval", "document_ids_dev_test_split.json")
    want = {d: set(ids["dev"][d]) | set(ids["test"][d]) for d in ("mediasum", "meetingbank")}
    out, seen = {}, Counter()
    # nbroad/mediasum is a third-party mirror of the official test split in the original
    # record format; the README transcript format is "speaker: utt" joined by newlines.
    for line in path("nbroad/mediasum", "test.json").open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["id"] in want["mediasum"]:
                seen[("mediasum", r["id"])] += 1
                out[("mediasum", r["id"])] = "\n".join(
                    f"{s}: {u}" for s, u in zip(r["speaker"], r["utt"])).strip()
    for r in csv.DictReader(path("lytang/MeetingBank-transcript", "test.csv").open(encoding="utf-8")):
        if r["meeting_id"] in want["meetingbank"]:
            seen[("meetingbank", r["meeting_id"])] += 1
            out[("meetingbank", r["meeting_id"])] = r["source"]
    assert len(out) == sum(map(len, want.values())) and max(seen.values()) == 1
    return out


@lru_cache(maxsize=None)
def cnndm_test():
    import pyarrow.parquet as pq
    rows = pq.read_table(path("abisee/cnn_dailymail", "3.0.0/test-00000-of-00001.parquet")).to_pylist()
    return {r["id"]: r for r in rows}


def summeval_article(record_id):
    return cnndm_test()[record_id.split("-", 2)[2]]["article"]


@lru_cache(maxsize=None)
def seahorse_sources():
    """GEM gem_id -> (document, reference) rebuilt with the GEM loader rules."""
    out = {}
    for lang in XLSUM_LANGS:
        with tarfile.open(path("GEM/xlsum", f"data/{lang}_XLSum_v2.0.tar.bz2"), "r:bz2") as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith(f"{lang}_test.jsonl"))
            # Iterate like the GEM loader's text-mode file; str.splitlines would also split on U+2028.
            for idx, line in enumerate(io.TextIOWrapper(tar.extractfile(member), encoding="utf-8"), 1):
                r = json.loads(line)
                out[f"xlsum_{lang}-test-{idx}"] = (r["text"], r["summary"])
    import pyarrow.parquet as pq
    xsum = {r["id"]: r for r in pq.read_table(path("EdinburghNLP/xsum", "data/test-00000-of-00001.parquet")).to_pylist()}
    split_ids = json.loads(path("GEM/xsum", "gem_xsum_confidence_0.8.json").read_text())
    for idx, bbc_id in enumerate(split_ids["test"]):
        if bbc_id in xsum:
            out[f"xsum-test-{idx}"] = (xsum[bbc_id]["document"], xsum[bbc_id]["summary"])
    bad = json.loads(path("GEM/mlsum", "gem_mlsum_bad_ids_fixed.json").read_text())
    for lang in ("de", "es"):
        bad_urls = {url for _, url in bad[f"{lang}-test"]}
        with zipfile.ZipFile(path("GEM/mlsum", f"{lang}_test.zip")) as z:
            name = next(n for n in z.namelist() if n.endswith(".jsonl"))
            idx = -1
            for line in io.TextIOWrapper(z.open(name), encoding="utf-8"):
                r = json.loads(line)
                if r["url"] in bad_urls:
                    continue
                idx += 1
                out[f"mlsum_{lang}-test-{idx}"] = (r["text"], r["summary"])
    return out


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def html_text(document):
    """Visible text of a SQuALITY HTML story; whitespace normalized per line."""
    parser = _Text()
    parser.feed(document)
    lines = [re.sub(r"\s+", " ", x).strip() for x in "".join(parser.parts).splitlines()]
    return "\n".join(x for x in lines if x)


# ------------------------------------------------------------------ readers
def seahorse_rows(split="test"):
    with zipfile.ZipFile(path("google-research-datasets/seahorse", "seahorse_data.zip")) as z:
        text = z.read(f"seahorse_data/{split}.tsv").decode("utf-8")
    return list(csv.DictReader(text.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))


def seahorse_q4_valid(row):
    return row["question1"] == "Yes" and row["question4"] in ("Yes", "No")


def longnovel_rows():
    out, seen = [], set()
    for tier in LONGNOVEL_TIERS:
        for i, r in enumerate(json.loads(path("SII-BDML/LongNovel", f"test_{tier}.json").read_text())):
            key = (r["id"], r["article"], r["summary"], r["output"])
            label = json.loads(r["output"])
            out.append(dict(r, tier=tier, index=i, score=label["score"], types=label["type"],
                            reason=label["reason"], exact_duplicate=key in seen))
            seen.add(key)
    return out


def bump_rows():
    out = []
    for task in ("task1", "task2"):
        for r in read("dataminr-ai/BUMP", f"data/{task}_dataset.json"):
            out.append(dict(r, task=task))
    return out


@lru_cache(maxsize=None)
def diasumfact_rows():
    out = []
    for dialog_id, r in read("731935354/Dia-Sum-Fact", "annotations.json").items():
        for model, a in r["annotations"].items():
            out.append({"dialog_id": dialog_id, "dataset_name": r["dataset_name"], "model": model,
                        "utterances": r["utterances"], "query": r["query"] or None,
                        "summary": a["model_prediction"], "sentences": a["sentence_annotations"]})
    return out


@lru_cache(maxsize=None)
def fables_rows():
    with zipfile.ZipFile(path("mungg/FABLES", "data/FABLES.json.zip")) as z:
        data = json.loads(z.read("FABLES.json"))["FABLES"]
    return [{"book": book, "model": model, "summary": v["summary"], "claims": list(v["claims"].values())}
            for book, models in data.items() for model, v in models.items()]


def _longeval_fine(pattern):
    rows = []
    for f in sorted((path("martiansideofthemoon/longeval-summarization", "drive")).glob(pattern)):
        for r in csv.DictReader(f.open(encoding="utf-8")):
            r["_setting"] = f.parent.name
            rows.append(r)
    kept = [r for r in rows if r["WorkerId"] not in LONGEVAL_EXCLUDED_WORKERS
            and "claim-sent" in r["Input.annotated_summary"]]
    return rows, kept


@lru_cache(maxsize=None)
def longeval_rows():
    """120 LongEval summaries with released sources and FINE units (story keys as upstream)."""
    out = []
    raw, kept = _longeval_fine("pubmed_annotations/pubmed*fine/*.csv")
    units = defaultdict(set)
    for r in kept:
        units[(r["_setting"].replace("_fine", ""), f'{r["Input.doc_id"]}_{r["Input.model"]}'.replace("-", "_"))].add(
            _span(r["Input.annotated_summary"]))
    coarse = {}
    for f in sorted(path("martiansideofthemoon/longeval-summarization", "drive").glob("pubmed_annotations/pubmed*coarse/*.json")):
        for dd in json.loads(f.read_text()):
            coarse.setdefault((f.parent.name.replace("_coarse", ""), dd["data"]["model_article_code"]), dd["data"])
    for (setting, story), u in sorted(units.items()):
        code = hashlib.md5(story.replace("bigbird_pegasus", "bigbird-pegasus").encode("utf-8")).hexdigest()
        d = coarse[(setting, code)]
        out.append({"subset": setting, "story": story, "doc_id": d["doc_id"], "source": d["original_source_doc"],
                    "summary": d["original_summary"], "query": None, "fine_units": len(u)})
    sq_raw, sq_kept = _longeval_fine("squality_annotations/squality_fine/*.csv")
    tests = {}
    for line in path("martiansideofthemoon/longeval-summarization",
                     "drive/squality_annotations/squality_coarse/test.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        tests[r["metadata"]["passage_id"]] = r
    human = {}
    for line in path("martiansideofthemoon/longeval-summarization",
                     "drive/squality_annotations/squality_coarse/all-human-responses.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        human[r["passage-id"]] = r
    sq_units = defaultdict(set)
    for r in sq_kept:
        sq_units[f'{r["Input.doc_id"]}_{r["Input.model"]}'.replace("-", "_")].add(_span(r["Input.annotated_summary"]))
    for story, u in sorted(sq_units.items()):
        passage_id, model = story.split("_")[0], "-".join(story.split("_")[1:])
        q0 = tests[passage_id]["questions"][0]
        assert q0["question_number"] == 1
        out.append({"subset": "squality", "story": story, "doc_id": passage_id,
                    "source": html_text(tests[passage_id]["document"]),
                    "summary": human[passage_id]["questions"]["0"][model]["response"],
                    "query": q0["question_text"], "fine_units": len(u)})
    return out, {"pubmed_fine_rows": len(raw), "pubmed_fine_rows_kept": len(kept),
                 "squality_fine_rows": len(sq_raw), "squality_fine_rows_kept": len(sq_kept),
                 "fine_labels_kept": dict(Counter(r["Answer.semantic-similarity.label"] for r in kept + sq_kept)),
                 "workers_per_unit_by_subset": {
                     name: dict(Counter(len(v) for v in _workers(rows).values()))
                     for name, rows in (("pubmed", [r for r in kept if r["_setting"] == "pubmed_fine"]),
                                        ("pubmed_block", [r for r in kept if r["_setting"] == "pubmed_block_fine"]),
                                        ("squality", sq_kept))},
                 "unit_count_rule": "distinct highlighted units per summary, union over annotators; SQuALITY "
                                    "annotators saw different unit subsets (about 20 each, union about 30+)"}


def _span(annotated):
    found = re.search(r"<span id='claim-sent'[^>]*>(.*?)</span>", annotated, re.S)
    return re.sub(r"\s+", " ", found.group(1)).strip()


def _workers(rows):
    out = defaultdict(set)
    for r in rows:
        out[(r["_setting"], r["Input.doc_id"], r["Input.model"], _span(r["Input.annotated_summary"]))].add(r["WorkerId"])
    return out


# ------------------------------------------------------------------ samples
def next_stage_samples(sample, article, dialogue):
    """Index rows for newly imported resources; `sample` is classify_public_samples.sample."""
    out = []
    src = seahorse_sources()
    for i, r in enumerate(seahorse_rows("test")):
        if not seahorse_q4_valid(r):
            continue
        corpus = r["gem_id"].rsplit("-", 2)[0]
        restored = r["gem_id"] in src
        out.append(sample("SEAHORSE", corpus, f"test:{i}", [src[r["gem_id"]][0]] if restored else None,
                          r["summary"], article, r["model"], source_group=r["gem_id"],
                          boundary_status="restored_by_gem_id" if restored else "source_not_restored_legacy_tfds_ids",
                          notes="split=test; Q4=" + r["question4"], language=r["worker_lang"]))
    for r in longnovel_rows():
        if r["exact_duplicate"]:
            continue
        out.append(sample("LongNovel", r["tier"], f'{r["tier"]}:{r["index"]}', [r["article"]], r["summary"], article,
                          "", role="stress_mixed_gold", style="mixed_model_and_injected",
                          notes=f'nominal tier {r["tier"]}; release score={r["score"]}; construction method not released',
                          language={"_en": "en"}.get(r["language"], r["language"])))
    references = {}
    for r in bump_rows():
        group = digest(r["article"])
        out.append(sample("BUMP", r["task"], f'{r["task"]}:{r["id"]}:edited', [r["article"]], r["edited_summary"],
                          article, "human_edit", source_group=group, role="paired_control",
                          style="human_minimal_edit_of_reference",
                          notes=f'pair_id={r["task"]}:{r["id"]}; error_type={r["error_type"]}; unfaithful by construction'))
        references[group] = r
    for group, r in sorted(references.items()):
        out.append(sample("BUMP", "reference_side", f"ref:{group[:16]}", [r["article"]], r["reference_summary"],
                          article, "reference", source_group=group, role="paired_control_reference",
                          style="dataset_reference_summary",
                          notes="unedited CNN/DM reference side shared by all pairs of this article; faithful by assumption"))
    for r in diasumfact_rows():
        qmsum = r["dataset_name"] == "QMSum"
        out.append(sample("DIASUMFACT", r["dataset_name"], f'{r["dialog_id"]}:{r["model"]}', ["\n".join(r["utterances"])],
                          r["summary"], dialogue, r["model"], query=r["query"], source_group=r["dialog_id"],
                          boundary_status="release_selected_query_span" if qmsum else "release_utterances",
                          notes="QMSum input is the released query-relevant span, not the full meeting" if qmsum else ""))
    for r in longeval_rows()[0]:
        out.append(sample("LongEval", r["subset"], r["story"], [r["source"]], r["summary"], article,
                          r["story"].split("_", 1)[1], query=r["query"], source_group=f'{r["subset"]}:{r["doc_id"]}',
                          boundary_status="release_html_text_extracted" if r["subset"] == "squality" else "release_payload"))
    for r in fables_rows():
        out.append(sample("FABLES", "books", f'{r["book"]}:{r["model"]}', None, r["summary"], article, r["model"],
                          source_group=r["book"], role="restricted_source_candidate",
                          boundary_status="book_text_not_public",
                          notes="claims GPT-4 extracted, labels by readers of the full book; book text withheld"))
    return out


def released_units():
    """(dataset, subset, record_id) -> (count, unit type, origin) for released annotation units."""
    out = {}
    for r in diasumfact_rows():
        out[("DIASUMFACT", r["dataset_name"], f'{r["dialog_id"]}:{r["model"]}')] = (
            len(r["sentences"]), "sentence", "released_sentence_annotations")
    for r in longeval_rows()[0]:
        out[("LongEval", r["subset"], r["story"])] = (r["fine_units"], "fine_unit_clause", "released_FINE_units")
    for r in fables_rows():
        out[("FABLES", "books", f'{r["book"]}:{r["model"]}')] = (
            len(r["claims"]), "claim", "released_GPT4_extracted_claims_human_labeled")
    return out


# ------------------------------------------------------------------- audit
def restoration_checks():
    checks = {}
    tofu = tofueval_sources()
    support = defaultdict(list)
    words = lambda t: {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 3}
    for ds in ("mediasum", "meetingbank"):
        for split in ("dev", "test"):
            groups = defaultdict(list)
            for r in read("amazon-science/tofueval", f"factual_consistency/{ds}_factual_eval_{split}.csv"):
                groups[(r["doc_id"], r["topic"], r["model_name"])].append(r)
            for (doc, _, _), g in groups.items():
                w = words(" ".join(x["summ_sent"] for x in g))
                if w:
                    support[ds].append(len(w & words(tofu[(ds, doc)])) / len(w))
    checks["TofuEval"] = {
        "route": "doc_id join: MediaSum official test ids via nbroad/mediasum mirror (original record format); "
                 "MeetingBank via lytang/MeetingBank-transcript test.csv named in TofuEval README",
        "documents_requested": len(tofu), "documents_resolved_unique": len(tofu),
        "mediasum_ids_in_official_test_split": sum(
            k[1] in set(read("zcgzcgzcg1/MediaSum", "data/train_val_test_split.json")["test"])
            for k in tofu if k[0] == "mediasum"),
        "word_punct_tokens_mean": {ds: round(mean(len(re.findall(r"\w+|[^\w\s]", v)) for k, v in tofu.items()
                                                  if k[0] == ds), 1) for ds in ("mediasum", "meetingbank")},
        "paper_table5_avg_len": {"mediasum": 970, "meetingbank": 930},
        "summary_content_word_support_mean": {k: round(mean(v), 3) for k, v in support.items()},
        "limit": "official MediaSum 1.47GB Drive zip not downloaded; mirror fidelity checked by ID/split/length/support only"}
    cnn = cnndm_test()
    summeval = read("Yale-LILY/SummEval", "model_annotations.aligned.jsonl")
    first_ref = {r["id"]: r["references"][0] for r in summeval}
    kinds = Counter()
    for rid, ref in first_ref.items():
        a, b = alnum(cnn[rid.split("-", 2)[2]]["highlights"]), alnum(ref)
        kinds["equal" if a == b else "prefix" if a.startswith(b) or b.startswith(a)
              else "near_identical_ratio>=0.99" if difflib.SequenceMatcher(None, a, b).ratio() >= 0.99 else "mismatch"] += 1
    checks["SummEval"] = {"route": "id hash join to abisee/cnn_dailymail 3.0.0 test article (not pair_data.py raw stories)",
                          "articles_requested": len(first_ref),
                          "articles_resolved": sum(rid.split("-", 2)[2] in cnn for rid in first_ref),
                          "highlights_vs_first_reference": dict(kinds)}
    src = seahorse_sources()
    rows = seahorse_rows("test")
    ref_kind = defaultdict(Counter)
    for r in rows:
        corpus = r["gem_id"].rsplit("-", 2)[0]
        if r["model"] != "reference":
            continue
        if r["gem_id"] not in src:
            ref_kind[corpus]["source_not_restored"] += 1
            continue
        a, b = alnum(src[r["gem_id"]][1]), alnum(r["summary"])
        # SEAHORSE occasionally truncates a long reference with "..."; a prefix still pins the ID.
        ref_kind[corpus]["equal" if a == b else "seahorse_truncated_prefix" if b and a.startswith(b)
                         else "near_identical_ratio>=0.95"
                         if difflib.SequenceMatcher(None, a, b).ratio() >= 0.95 else "mismatch"] += 1
    checks["SEAHORSE"] = {
        "route": "rebuild GEM gem_id (xlsum line index from 1; xsum split-list position joined to EdinburghNLP/xsum id; "
                 "mlsum line index after GEM bad-id filter); wiki_lingua needs legacy TFDS ids and is not restored",
        "reference_summary_vs_restored_target": {k: dict(v) for k, v in sorted(ref_kind.items())}}
    return checks


def audit():
    out = {"date": "2026-10-06", "kind": "release audit; original label vocabularies; no inference"}
    rows = seahorse_rows("test")
    valid = [r for r in rows if seahorse_q4_valid(r)]
    out["SEAHORSE"] = {
        "released_rows": {s: len(seahorse_rows(s)) for s in ("train", "validation", "test")},
        "test_q1": dict(Counter(r["question1"] for r in rows)), "test_q4": dict(Counter(r["question4"] for r in rows)),
        "test_q4_valid": len(valid), "test_q4_valid_label": dict(Counter(r["question4"] for r in valid)),
        "test_q4_valid_sources": len({r["gem_id"] for r in valid}),
        "test_q4_valid_by_language": dict(Counter(r["worker_lang"] for r in valid)),
        "test_q4_valid_by_model": dict(Counter(r["model"] for r in valid)),
        "test_q4_valid_by_corpus": dict(Counter(r["gem_id"].rsplit("-", 2)[0] for r in valid)),
        "test_summaries_per_source": dict(Counter(Counter(r["gem_id"] for r in valid).values())),
        "duplicates_dir_rows": "separate multiply-annotated items; README says not for metric training; not indexed"}
    ln = longnovel_rows()
    uniq = [r for r in ln if not r["exact_duplicate"]]
    out["LongNovel"] = {
        "released_test_rows": len(ln), "exact_duplicate_rows_excluded": len(ln) - len(uniq),
        "indexed_rows": len(uniq), "by_tier": dict(Counter(r["tier"] for r in uniq)),
        "score": dict(Counter(r["score"] for r in uniq)),
        "paper_binary_rule_count": {"hallucinated_score_0_2": sum(r["score"] <= 2 for r in uniq),
                                    "non_hallucinated_score_3_5": sum(r["score"] >= 3 for r in uniq)},
        "language": dict(Counter(r["language"] for r in uniq)),
        "articles_unique": len({r["article"] for r in uniq}),
        "templated_score5_reason_rows": sum(r["score"] == 5 and (
            r["reason"].startswith("The summary is highly accurate and captures the main")
            or r["reason"].startswith("该摘要高度准确，捕捉了原文本的主要情节走向与人物关系动态")) for r in uniq),
        "release_fields": ["id", "language", "article", "summary", "input", "output", "instruction"],
        "missing_provenance": "no per-row field for construction method (MMA vs entity injection) or human revision"}
    bump = bump_rows()
    refs = defaultdict(set)
    for r in bump:
        refs[digest(r["article"])].add(r["reference_summary"])
    out["BUMP"] = {"pairs": dict(Counter(r["task"] for r in bump)),
                   "articles_by_task": {t: len({r["article_id"] for r in bump if r["task"] == t}) for t in ("task1", "task2")},
                   "articles_unique_by_text": len(refs), "references_per_article_text": dict(Counter(map(len, refs.values()))),
                   "error_type": dict(Counter(r["error_type"] for r in bump))}
    dia = diasumfact_rows()
    labels = Counter()
    for r in dia:
        for s in r["sentences"]:
            labels[";".join(sorted({a["error_class"] for a in s["annotation"]}))] += 1
    out["DIASUMFACT"] = {"dialogues": len({r["dialog_id"] for r in dia}), "summaries": len(dia),
                         "sentences": sum(len(r["sentences"]) for r in dia),
                         "by_dataset": dict(Counter(r["dataset_name"] for r in dia)),
                         "sentence_error_class_sets": dict(labels.most_common()),
                         "qmsum_input_scope": "released utterances are the QMSum query-relevant span, not the full meeting"}
    fab = fables_rows()
    out["FABLES"] = {"books": len({r["book"] for r in fab}), "summaries": len(fab),
                     "claims": sum(len(r["claims"]) for r in fab),
                     "claim_label": dict(Counter(c["label"] for r in fab for c in r["claims"])),
                     "summaries_with_No_or_PartialSupport": sum(any(c["label"] in ("No", "PartialSupport")
                                                                    for c in r["claims"]) for r in fab),
                     "book_text": "not released; README offers access by emailing an author; not requested"}
    le, fine = longeval_rows()
    out["LongEval"] = {"summaries": dict(Counter(r["subset"] for r in le)),
                       "sources": len({(r["subset"] == "squality", r["doc_id"]) for r in le}),
                       "fine_units": sum(r["fine_units"] for r in le), **fine}
    out["mapping_impact"] = mapping_impact()
    out["restoration"] = restoration_checks()
    return out


def mapping_impact():
    """Counts under proposed summary-level mappings; proposals only, labels stay original."""
    out = {}
    valid = [r for r in seahorse_rows("test") if seahorse_q4_valid(r)]
    out["SEAHORSE"] = {"proposal": "Q4 Yes->faithful, No->unfaithful; drop Q1!=Yes and Q4=Unsure",
                       "faithful": sum(r["question4"] == "Yes" for r in valid),
                       "unfaithful": sum(r["question4"] == "No" for r in valid),
                       "dropped": len(seahorse_rows("test")) - len(valid),
                       "reference_model_rows_kept": sum(r["model"] == "reference" for r in valid)}
    uniq = [r for r in longnovel_rows() if not r["exact_duplicate"]]
    out["LongNovel"] = {"proposal": "paper rule: score<=2 hallucinated, 3-5 non-hallucinated",
                        "score_3_or_4_folded_into_non_hallucinated": sum(r["score"] in (3, 4) for r in uniq)}
    dia = diasumfact_rows()
    any_err = [any(a["error_class"] != "No Error" for s in r["sentences"] for a in s["annotation"]) for r in dia]
    only_others = [all(a["error_class"] in ("No Error", "Others") for s in r["sentences"] for a in s["annotation"])
                   and any(a["error_class"] == "Others" for s in r["sentences"] for a in s["annotation"]) for r in dia]
    out["DIASUMFACT"] = {"proposal": "summary unfaithful if any sentence has an error class other than No Error",
                         "unfaithful": sum(any_err), "faithful": len(dia) - sum(any_err),
                         "unfaithful_only_via_Others_class": sum(only_others)}
    fab = fables_rows()
    out["FABLES"] = {"proposal": "claim-level labels kept; summary-level only for diagnostics",
                     "summaries_with_No": sum(any(c["label"] == "No" for c in r["claims"]) for r in fab),
                     "summaries_with_No_or_PartialSupport": sum(any(c["label"] in ("No", "PartialSupport")
                                                                    for c in r["claims"]) for r in fab),
                     "claims_Inapplicable_excluded_from_binary": sum(c["label"] == "Inapplicable"
                                                                     for r in fab for c in r["claims"])}
    tofu = []
    for ds in ("mediasum", "meetingbank"):
        for split in ("dev", "test"):
            groups = defaultdict(list)
            for r in read("amazon-science/tofueval", f"factual_consistency/{ds}_factual_eval_{split}.csv"):
                groups[(r["doc_id"], r["topic"], r["model_name"])].append(r["sent_label"])
            tofu += [any(x == "no" for x in g) for g in groups.values()]
    out["TofuEval"] = {"proposal": "summary unfaithful if any sentence label is no",
                       "unfaithful": sum(tofu), "faithful": len(tofu) - sum(tofu)}
    se = read("Yale-LILY/SummEval", "model_annotations.aligned.jsonl")
    expert = [[a["consistency"] for a in r["expert_annotations"]] for r in se]
    out["SummEval"] = {"proposal_strict": "faithful only if all three expert consistency ratings are 5",
                       "faithful_strict": sum(all(x == 5 for x in e) for e in expert),
                       "proposal_mean": "faithful if expert mean >= 4.5 (alternative; not adopted)",
                       "faithful_mean_ge_4_5": sum(mean(e) >= 4.5 for e in expert), "rows": len(se)}
    le = longeval_rows()[0]
    _, kept = _longeval_fine("pubmed_annotations/pubmed*fine/*.csv")
    _, sq = _longeval_fine("squality_annotations/squality_fine/*.csv")
    votes = defaultdict(list)
    for r in kept + sq:
        setting = r["_setting"].replace("_fine", "")
        story = f'{r["Input.doc_id"]}_{r["Input.model"]}'.replace("-", "_")
        votes[(setting, story, _span(r["Input.annotated_summary"]))].append(r["Answer.semantic-similarity.label"])
    bad_story = Counter()
    for (setting, story, _), v in votes.items():
        bad_story[(setting, story)] += v.count("No") > v.count("Yes")
    out["LongEval"] = {"proposal": "keep native FINE score (per-annotator percent Yes, averaged); binary 'any unit "
                                   "majority No' shown only as sensitivity because SQuALITY unit sets differ by annotator",
                       "unfaithful": sum(bad_story[(r["subset"], r["story"])] > 0 for r in le),
                       "summaries": len(le),
                       "tied_units": sum(v.count("No") == v.count("Yes") for v in votes.values())}
    return out


if __name__ == "__main__":
    result = audit()
    (ROOT / "next_stage_release_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "restoration"}, ensure_ascii=False)[:3000])
