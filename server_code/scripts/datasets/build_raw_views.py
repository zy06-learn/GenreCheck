"""Raw views of every faithfulness dataset on the server, for dataset analysis (2026-10-08).

One JSONL per dataset in data/datasets_raw_20261008/, one record per annotated summary (or per response for
the adjacent QA sets):
  dataset, record_id, split (original, if any), subset, doc_id, sources (list of documents; null when the
  release has no text and it could not be restored), source_status, query, summary, generator,
  annotation (the release's annotation fields, verbatim apart from parsing; nothing is binarized or merged).
Readers reuse the release paths of scripts/candidates/convert_candidates.py and the restoration helpers of
the dataset survey (scripts/candidates/survey_readers). Run with the NLP_ilp venv (pyarrow, tiktoken).
"""
import ast
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path("~/projects/summary-verification-benchmark")
DATA = PROJECT / "data"
CAND = DATA / "candidates_20261007"
OUT = Path(os.environ.get("RAW_OUT", DATA / "datasets_raw_20261008"))
sys.path.insert(0, str(PROJECT / "scripts/candidates/survey_readers"))
import import_next_stage as ins  # noqa: E402  (survey readers: SEAHORSE, BUMP, DiaSumFact, LongEval, ...)
import pyarrow.parquet as pq  # noqa: E402

csv.field_size_limit(sys.maxsize)


def rec(dataset, record_id, sources, summary, annotation, split=None, subset="", doc_id=None, query=None,
        generator=None, source_status=None):
    if isinstance(sources, str):
        sources = [sources]
    return {"dataset": dataset, "record_id": str(record_id), "split": split, "subset": subset,
            "doc_id": None if doc_id is None else str(doc_id), "sources": sources,
            "source_status": source_status or ("in_release" if sources else "missing"),
            "query": query or None, "summary": summary, "generator": generator, "annotation": annotation}


def load(path):
    text = Path(path).read_text()
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    return [x for s in rows for x in s] if isinstance(rows, list) and rows and isinstance(rows[0], list) else rows


def lit(x):
    """Parse stringified python/JSON containers left in some releases."""
    if isinstance(x, str) and x[:1] in "[{":
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(x)
            except (ValueError, SyntaxError):
                return x
    return x


def drop(r, *keys):
    return {k: lit(v) for k, v in r.items() if k not in keys}


def hfdir(name):
    return Path(glob.glob(str(CAND / "hf" / name / "*"))[0])


# ============================================================ natural summaries, human annotation
def ragtruth(task):
    src = {r["source_id"]: r for r in map(json.loads, open(DATA / "repos/ParticleMedia__RAGTruth/dataset/source_info.jsonl"))}
    for r in map(json.loads, open(DATA / "repos/ParticleMedia__RAGTruth/dataset/response.jsonl")):
        s = src[r["source_id"]]
        if s["task_type"] != task:
            continue
        info, query = s["source_info"], None
        if task == "QA":
            query, info = info["question"], info["passages"]
        elif task == "Data2txt":
            info = json.dumps(info, ensure_ascii=False)
        yield rec(f"RAGTruth-{task}", r["id"], info, r["response"], drop(r, "response"), split=r["split"],
                  subset=s["source"], doc_id=r["source_id"], query=query, generator=r["model"])


def unisumeval():
    for i, r in enumerate(map(json.loads, open(DATA / "repos/DISL-Lab__UniSumEval-v1.0/data/unisumeval_faithfulness.jsonl"))):
        yield rec("UniSumEval", i, r["input_context"], r["summary"], drop(r, "input_context", "summary"),
                  subset=r["source"], doc_id=r.get("doc_id"), generator=r["model"])


def longformfact_diversesumm():
    for i, r in enumerate(map(json.loads, open(DATA / "repos/meetdavidwan__longformfact/data/metric_benchmark/diversesumm.jsonl"))):
        yield rec("DiverseSumm-LongFormFact", i, list(r["documents"]), r["summary"], drop(r, "documents", "summary"),
                  subset=r.get("dataset_name") or "news", doc_id=r.get("id") or r.get("doc_id"), generator=r.get("model"))


def diversumm():
    for i, r in enumerate(csv.DictReader(open(DATA / "repos/HJZnlp__Infuse/DiverSumm.csv", encoding="utf-8-sig"))):
        docs = [d.strip() for d in r["doc"].split("|||||") if d.strip()] if r["origin"] == "multinews" else [r["doc"]]
        yield rec("DiverSumm", i, docs, r["summary"], drop(r, "doc", "summary"), subset=r["origin"],
                  generator=r.get("model_name"))


def screeneval():
    se = json.load(open(DATA / "files/screeneval/screen_eval.json"))
    groups = defaultdict(list)
    for k in sorted(se["convo_id"], key=int):
        groups[(se["convo_id"][k], se["summary_id"][k])].append(k)
    for (convo, model), keys in groups.items():
        summary = re.sub(r"</?mark>|<\\mark>", "", se["annotated_summary"][keys[0]]).strip()
        sents = [{f: se[f][k] for f in se if f not in ("original_convo", "annotated_summary")} for k in keys]
        yield rec("ScreenEval", f"{convo}:{model}", se["original_convo"][keys[0]], summary, {"sentences": sents},
                  subset="tv_transcripts", doc_id=convo, generator=model)


def longeval():
    rows, _ = ins.longeval_rows()
    votes = defaultdict(lambda: defaultdict(list))
    for pattern in ("pubmed_annotations/pubmed*fine/*.csv", "squality_annotations/squality_fine/*.csv"):
        _, kept = ins._longeval_fine(pattern)
        for r in kept:
            setting = r["_setting"].replace("_fine", "")
            setting = "squality" if setting.startswith("squality") else setting
            story = f'{r["Input.doc_id"]}_{r["Input.model"]}'.replace("-", "_")
            votes[(setting, story)][ins._span(r["Input.annotated_summary"])].append(
                {"worker": r["WorkerId"], "label": r["Answer.semantic-similarity.label"]})
    for r in rows:
        units = votes.get((r["subset"], r["story"]), {})
        yield rec("LongEval", f"{r['subset']}:{r['story']}", r["source"], r["summary"],
                  {"fine_units": [{"unit": u, "votes": v} for u, v in units.items()], "story": r["story"]},
                  subset=r["subset"], doc_id=r["doc_id"], query=r["query"], generator=r["story"].split("_", 1)[-1])


def summeval():
    for r in map(json.loads, open(DATA / "files/summeval/model_annotations.aligned.jsonl")):
        try:
            doc, status = ins.summeval_article(r["id"]), "restored:cnn_dailymail by id"
        except KeyError:
            doc, status = None, "missing"
        yield rec("SummEval", f"{r['id']}:{r['model_id']}", doc, r["decoded"], drop(r, "decoded"),
                  subset="cnndm", doc_id=r["id"], generator=r["model_id"], source_status=status)


def tofueval():
    src = ins.tofueval_sources()
    base = DATA / "survey_sources_20261006/amazon-science__tofueval/factual_consistency"
    for corpus in ("mediasum", "meetingbank"):
        for split in ("dev", "test"):
            groups = defaultdict(list)
            for r in csv.DictReader(open(base / f"{corpus}_factual_eval_{split}.csv", encoding="utf-8")):
                groups[(r["doc_id"], r["topic"], r["model_name"])].append(r)
            for (doc, topic, model), rs in groups.items():
                rs.sort(key=lambda x: int(x["sent_idx"]))
                yield rec("TofuEval", f"{corpus}:{split}:{doc}:{topic}:{model}", src.get((corpus, doc)),
                          " ".join(x["summ_sent"] for x in rs), {"sentences": [drop(x, "doc_id", "topic", "model_name") for x in rs]},
                          split=split, subset=corpus, doc_id=doc, query=topic, generator=model,
                          source_status="restored:transcript by doc_id" if (corpus, doc) in src else "missing")


def diasumfact():
    for r in ins.diasumfact_rows():
        utts = "\n".join(u if isinstance(u, str) else ": ".join(str(x) for x in u.values()) for u in r["utterances"])
        yield rec("DiaSumFact", f"{r['dialog_id']}:{r['model']}", utts, r["summary"], {"sentences": r["sentences"]},
                  subset=r["dataset_name"], doc_id=r["dialog_id"], query=r["query"], generator=r["model"])


def faithbench():
    for f in sorted((CAND / "repos/vectara__FaithBench/data_for_release").glob("batch_*.json")):
        for s in json.load(open(f))["samples"]:
            meta = lit(s.get("metadata"))
            yield rec("FaithBench", f"{f.stem}:{s['sample_id']}", s["source"], s["summary"].strip(),
                      {"annotations": lit(s["annotations"]), "metadata": meta}, subset=f.stem,
                      generator=(meta or {}).get("summarizer") if isinstance(meta, dict) else None)


def aggrefact():
    with open(CAND / "repos/Liyan06__AggreFact/data/aggre_fact_final.csv", newline="") as f:
        for r in csv.DictReader(f):
            ann = {k: r[k] for k in ("label", "dataset", "origin", "model_name", "cut")}
            yield rec("AggreFact", f"{r['dataset']}:{r['id']}:{r['model_name']}", r["doc"], r["summary"], ann,
                      split=r["cut"], subset=f"{r['dataset']}/{r['origin']}", doc_id=r["id"], generator=r["model_name"])


def zhang23():
    groups, first = defaultdict(list), {}
    for r in load(CAND / "repos/Tiiiger__benchmark_llm_summarization/likert_evaluation_results.json"):
        key = (r["article"] if isinstance(r["article"], str) else "", r["model"], r["summary"] if isinstance(r["summary"], str) else "")
        groups[key].append({k: r[k] for k in ("annotator_id", "faithfulness", "coherence", "relevance")})
        first[key] = r
    for i, (key, anns) in enumerate(groups.items()):
        r = first[key]
        yield rec("Zhang23-LLMNews", i, key[0] or None, key[2], {"annotations": anns, "dataset": r["dataset"]},
                  subset=r["dataset"], generator=r["model"])


def koh22():
    base = CAND / "repos/huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization"
    main = load(base / "robust_long_abstractive_human_annotation_dataset.jsonl")
    ann = load(base / "annotation_data.jsonl")
    restored = json.loads((CAND / "restored/koh22.json").read_text())
    for m, a in zip(main, ann):
        doc = restored.get(f"{m['dataset']}:{m['dataset_id']}")
        yield rec("Koh22-LongSum", f"{m['dataset']}:{m['dataset_id']}:{m['model_type']}", doc, m["model_summary"],
                  {"relevance": m["relevance"], "factual_consistency": m["factual_consistency"],
                   "annotators": {k: lit(v) for k, v in a.items()}},
                  subset=m["dataset"], doc_id=m["dataset_id"], generator=m["model_type"],
                  source_status="restored:by report / arXiv id" if doc else "missing")


def storysumm():
    for k, r in load(CAND / "repos/melaniesubbiah__storysumm/storysumm.json").items():
        summ = lit(r["summary"])
        yield rec("StorySumm", k, r["story"], " ".join(summ) if isinstance(summ, list) else summ,
                  drop(r, "story", "summary"), split=r.get("split"), doc_id=r.get("story-id"), generator=r.get("model"))


def ramprasad24():
    for split in ("train", "test"):
        for r in load(CAND / f"repos/DISL-Lab__FineSumFact/dataset/human_label_{split}.json"):
            if "faceval_domains" in r["source"]:
                summ = lit(r["model_summary"])
                yield rec("Ramprasad24", r["id"], r["doc"], " ".join(summ) if isinstance(summ, list) else summ,
                          {"sentence_summary": summ, "label_1_is_error": lit(r["label"]), "source": r["source"]},
                          split=split, subset=r["source"].split("_")[0])


def exteval():
    for k, r in load(CAND / "repos/ZhangShiyue__extractive_is_not_faithful/data/data_finalized.json").items():
        yield rec("ExtEval", k, r["document"], re.sub(r"\s+", " ", re.sub(r"</?t>", " ", r["summary"])).strip(),
                  drop(r, "document", "summary", "summary_for_annotation", "document_for_annotation"),
                  subset=k.split("_", 1)[1], doc_id=k.split("_")[0], generator=k.split("_", 1)[1])


def verigray():
    for k, r in enumerate(load(next(hfdir("Ding-Qiang__veri-gray").glob("*.jsonl")))):
        yield rec("VeriGray", k, r["question"], r["answer"].strip(), {"sentences": lit(r["sentences"])},
                  generator=r.get("generator"))


def seahorse_en():
    src = ins.seahorse_sources()
    for split in ("test",):
        for r in ins.seahorse_rows(split):
            if r["worker_lang"] != "en-US":
                continue
            doc = src.get(r["gem_id"], (None,))[0]
            yield rec("SEAHORSE-en", f"{r['gem_id']}:{r['model']}:{ins.digest(r['summary'])[:8]}", doc, r["summary"],
                      drop(r, "summary"), split=split, subset=r["gem_id"].split("-")[0], doc_id=r["gem_id"],
                      generator=r["model"], source_status="restored:GEM id" if doc else "missing")


def lcfo():
    base = hfdir("facebook__LCFO") / "data"
    src = {(r["subset"], r["item_id"]): r for r in pq.read_table(base / "source_data.parquet").to_pylist()}
    restored = json.loads((CAND / "restored/lcfo.json").read_text())
    for r in pq.read_table(base / "summarization_eval.parquet").to_pylist():
        s = src[(r["subset"], r["item_id"])]
        text = s["source_text"] or restored.get(f"{r['subset']}:{r['item_id']}")
        status = "in_release" if s["source_text"] else "restored:paragraph-length match" if text else "missing"
        for ratio in ("20", "10", "5"):
            yield rec("LCFO", f"{r['subset']}:{r['item_id']}:{r['model']}:{ratio}", text, r[f"summary_{ratio}"],
                      {"summary_ratio": ratio, "eval": r[f"eval_{ratio}"], "source_word_count": s["word_count"]},
                      subset=r["subset"], doc_id=r["item_id"], generator=r["model"], source_status=status)


def story_sumeval():
    for r in load(PROJECT / "docs/dataset_candidate_audit_20261006_v1/audit_payload.jsonl"):
        if r["dataset"] == "Story-SumEval":
            yield rec("Story-SumEval", r["record_id"], r.get("source"), r["summary"],
                      {"factual": r["faithful"], "original_id": r["original_id"], "source_group": r["source_group"]},
                      split=r["split"], subset=r["subset"], generator=r["generator"],
                      source_status=r["source_status"] if r.get("source") else "missing")


def dialsummeval():
    for r in load(CAND / "repos/kite99520__DialSummEval/annotation_campus/human_judgment.jsonl"):
        yield rec("DialSummEval", f"{r['id']}:{r['model_id']}", r["dialogue"].replace(" | ", "\n").strip(" |"),
                  r["summary"], {"annotations": lit(r["annotations"]), "model_id": r["model_id"]},
                  doc_id=r["id"], generator=r["model_id"])


def longsciverify():
    base = CAND / "repos/jbshp__LongDocFACTScore/data"
    for corpus in ("arxiv", "pubmed"):
        docs = {d["article_id"]: d for d in load(base / f"raw_data/LongSciVerify/{corpus}_test.json")}
        revs = []
        for i in (1, 2, 3):
            with open(base / f"human_eval_results/LongSciVerify/{corpus}_reviewer_{i}.csv", newline="", encoding="utf-8-sig") as f:
                revs.append({r["id"]: r for r in csv.DictReader(f)})
        systems = [c for c in next(iter(revs[0].values())) if c != "id" and not c.startswith("model_")]
        for did, r0 in revs[0].items():
            d = docs.get(did)
            text = " ".join(lit(d["article_text"])) if d else None
            for m, sysname in enumerate(systems, start=1):
                per = [{k: rv[did][k] for k in rv[did] if k.startswith(f"model_{m}_")} for rv in revs if did in rv]
                yield rec("LongSciVerify", f"{corpus}:{did}:{sysname}", text, r0[sysname], {"reviewers": per},
                          subset=corpus, doc_id=did, generator=sysname)


def fables():
    for r in ins.fables_rows():
        yield rec("FABLES", f"{r['book']}:{r['model']}", None, r["summary"], {"claims": r["claims"]},
                  doc_id=r["book"], generator=r["model"], source_status="missing:book text by request only")


# ============================================================ edited / constructed / synthetic
def summedits():
    for r in load(next(hfdir("salesforce__summedits").glob("summedits.json"))):
        yield rec("SummEdits", r["id"], r["doc"], r["summary"], drop(r, "doc", "summary"), subset=r["domain"])


def summexecedit():
    for r in load(next(hfdir("Salesforce__summexecedit").glob("*.json"))):
        yield rec("SummExecEdit", r["sample_id"], r["doc"], r["edited_summary"], drop(r, "doc", "edited_summary"),
                  subset=r["domain"], doc_id=r["doc_id"], generator=r.get("model"))


def fib():
    for r in load(next(hfdir("r-three__fib").glob("test.jsonl"))):
        for k, s in enumerate(lit(r["list_choices"])):
            yield rec("FIB", f"{r['id']}:{k}", r["input"], s.strip(),
                      {"choice_index": k, "correct_index": int(r["lbl"]), "distractor_model": r["distractor_model"]},
                      subset=r["dataset"], doc_id=r["id"])


def bump():
    seen = set()
    for r in ins.bump_rows():
        if (r["task"], r["article_id"]) not in seen:
            seen.add((r["task"], r["article_id"]))
            yield rec("BUMP", f"{r['task']}:{r['article_id']}:reference", r["article"], r["reference_summary"],
                      {"role": "reference"}, subset=r["task"], doc_id=r["article_id"])
        yield rec("BUMP", f"{r['task']}:{r['article_id']}:{r['id']}", r["article"], r["edited_summary"],
                  {"role": "edited", **drop(r, "article", "reference_summary", "edited_summary")},
                  subset=r["task"], doc_id=r["article_id"])


def halueval():
    for k, r in enumerate(load(CAND / "repos/RUCAIBox__HaluEval/data/summarization_data.json")):
        for role, key in (("right", "right_summary"), ("hallucinated", "hallucinated_summary")):
            yield rec("HaluEval-Sum", f"{k}:{role}", r["document"], r[key], {"role": role}, subset="cnndm", doc_id=k)


def msumbench():
    for r in load(CAND / "repos/DISL-Lab__MSumBench/dataset/msumbench_en_v2.jsonl"):
        yield rec("MSumBench-en", r["uid"], r["input_text"], r["summary"], drop(r, "input_text", "summary"),
                  subset=f"{r['domain']}/{r['dataset']}", doc_id=r["doc_id"], generator=r["summary_model"])


def longnovel():
    for r in ins.longnovel_rows():
        yield rec("LongNovel", f"{r['tier']}:{r['index']}", r["article"], r["summary"],
                  drop(r, "article", "summary", "input"), subset=f"{r['tier']}/{r['language']}")


# ============================================================ adjacent task: grounded QA
def ragbench():
    keep = ("dataset_name", "generation_model_name", "annotating_model_name", "adherence_score", "relevance_score",
            "utilization_score", "completeness_score", "unsupported_response_sentence_keys", "overall_supported_explanation")
    for f in sorted((CAND / "hf/rungalileo__ragbench").glob("*/*/*.parquet")):
        for r in pq.read_table(f).to_pylist():
            yield rec("QA:RAGBench", f"{f.parent.name}:{f.name.split('-')[0]}:{r['id']}", list(lit(r["documents"])),
                      r["response"], {k: lit(r.get(k)) for k in keep}, split=f.name.split("-")[0], subset=f.parent.name,
                      query=r["question"], generator=r.get("generation_model_name"))


def halubench():
    for r in pq.read_table(next((CAND / "hf/PatronusAI__HaluBench").glob("*/data/*.parquet"))).to_pylist():
        yield rec("QA:HaluBench", r["id"], r["passage"], r["answer"], {"label": r["label"]}, subset=r["source_ds"],
                  query=r["question"])


READERS = [lambda: ragtruth("Summary"), unisumeval, longformfact_diversesumm, diversumm, screeneval, longeval, summeval,
           tofueval, diasumfact, faithbench, aggrefact, zhang23, koh22, storysumm, ramprasad24, exteval, verigray,
           seahorse_en, lcfo, story_sumeval, dialsummeval, longsciverify, fables,
           summedits, summexecedit, fib, bump, halueval, msumbench, longnovel,
           lambda: ragtruth("QA"), lambda: ragtruth("Data2txt"), ragbench, halubench]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, os.environ.get("RAW_ONLY", "").split(",")))
    for reader in READERS:
        try:
            rows = list(reader())
        except Exception as e:
            print(f"!! {getattr(reader, '__name__', reader)}: {type(e).__name__}: {e}")
            continue
        if not rows or (only and rows[0]["dataset"] not in only):
            continue
        name = rows[0]["dataset"].replace(":", "_")
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{rows[0]['dataset']:26} {len(rows):7} records, sources {sum(r['sources'] is not None for r in rows):7}")


if __name__ == "__main__":
    main()
