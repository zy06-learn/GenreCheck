"""Convert candidate datasets to the benchmark setting and count them by length.

Setting: source text (sources joined by a blank line) + summary -> whole-summary gold faithful / unfaithful.
Each converter states its rule; items the rule cannot decide get faithful=None and are counted, not dropped
silently. Lengths are cl100k_base tokens (tiktoken 0.12.0, encode_ordinary) of the pure source and of the
summary, binned like the benchmark (source 6 bins, summary 4 bins). Only files under raw/ are read; nothing
is downloaded and benchmark_v1 is not touched.

Outputs: converted.jsonl (one row per converted summary, with source and summary text, for case reading),
stats.json and stats.csv (per dataset), overlap.json (source reuse across candidate datasets).
"""
import ast
import collections
import csv
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import tiktoken

HERE = Path(__file__).parent
RAW = Path(os.environ.get("CAND_RAW", HERE / "raw"))  # candidate downloads (repos/, hf/, hf_parquet/, direct/)
OUT = Path(os.environ.get("CAND_OUT", HERE))
PROJECT = Path(os.environ.get("SVB_ROOT", "~/projects/summary-verification-benchmark"))
ENC = tiktoken.get_encoding("cl100k_base")
SRC_BINS = [(512, "<=512"), (1024, "512-1K"), (2048, "1-2K"), (4096, "2-4K"), (8192, "4-8K"), (float("inf"), ">8K")]
SUM_BINS = [(64, "<=64"), (128, "64-128"), (256, "128-256"), (float("inf"), ">256")]
csv.field_size_limit(10 ** 9)


def bin_of(x, bins):
    return next(n for e, n in bins if x <= e)


def norm_hash(text):
    return hashlib.sha1(re.sub(r"\W+", " ", text.lower()).strip().encode()).hexdigest()[:16]


def row(dataset, rid, source, summary, faithful, rule, subset="", group=None, extra=None):
    if isinstance(summary, list):  # some releases store the summary as a list of sentences
        summary = " ".join(summary)
    return {"dataset": dataset, "subset": subset, "id": str(rid), "source": source, "summary": summary,
            "faithful": faithful, "rule": rule, "group": group or (norm_hash(source) if source else None),
            **(extra or {})}


def repo(name):
    return RAW / "repos" / name


def hf(name):
    return Path(glob.glob(str(RAW / "hf" / name / "*"))[0])


def load_json_any(path):
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]


# ------------------------------------------------------------------ converters
def aggrefact():
    """AggreFact (9 classic short-news sets, unified): label 1 = consistent. Kept with its component name."""
    with open(repo("Liyan06__AggreFact") / "data/aggre_fact_final.csv", newline="") as f:
        for r in csv.DictReader(f):
            yield row("AggreFact", f"{r['dataset']}:{r['id']}:{r['model_name']}", r["doc"], r["summary"],
                      r["label"] == "1", "release binary label (1 = consistent)",
                      subset=f"{r['dataset']}/{r['origin']}", extra={"orig_split": r["cut"]})


def fib():
    """FIB: per document one reference-derived correct summary + model distractors verified inconsistent."""
    for r in load_json_any(hf("r-three__fib") / "test.jsonl"):
        choices = ast.literal_eval(r["list_choices"]) if isinstance(r["list_choices"], str) else r["list_choices"]
        for k, s in enumerate(choices):
            yield row("FIB", f"{r['id']}:{k}", r["input"], s.strip(), k == int(r["lbl"]),
                      "correct choice = faithful, distractor = unfaithful", subset=r["dataset"],
                      extra={"constructed": "paired"})


def summedits():
    """SummEdits: seed summaries and human-verified edits, label 1 = consistent."""
    for r in load_json_any(hf("salesforce__summedits") / "summedits.json"):
        yield row("SummEdits", r["id"], r["doc"], r["summary"], str(r["label"]) == "1",
                  "release binary label (1 = consistent)", subset=r["domain"],
                  extra={"constructed": "edits", "edit_types": r.get("edit_types"), "seed_summary": r.get("seed_summary")})


def halueval():
    """HaluEval summarization: reference-style summary (faithful by assumption) + ChatGPT-made hallucination."""
    for k, r in enumerate(load_json_any(repo("RUCAIBox__HaluEval") / "data/summarization_data.json")):
        yield row("HaluEval-Sum", f"{k}:right", r["document"], r["right_summary"], True,
                  "right_summary = faithful (assumed)", subset="cnndm", extra={"constructed": "synthetic"})
        yield row("HaluEval-Sum", f"{k}:hallu", r["document"], r["hallucinated_summary"], False,
                  "hallucinated_summary = unfaithful (LLM-generated)", subset="cnndm",
                  extra={"constructed": "synthetic"})


def zhang23():
    """Zhang et al. TACL 2024 (LLM news summaries): per-annotator binary faithfulness; majority vote."""
    votes = collections.defaultdict(list)
    meta = {}
    for r in load_json_any(repo("Tiiiger__benchmark_llm_summarization") / "likert_evaluation_results.json"):
        if not isinstance(r["summary"], str) or not isinstance(r["article"], str) or r["faithfulness"] in (None, ""):
            zhang23.skipped = getattr(zhang23, "skipped", 0) + 1  # empty summary / article in the release
            continue
        key = (norm_hash(r["article"]), r["model"], norm_hash(r["summary"]))
        votes[key].append(int(float(r["faithfulness"])))
        meta[key] = r
    for key, v in votes.items():
        r = meta[key]
        ones = sum(v)
        faithful = True if ones * 2 > len(v) else False if ones * 2 < len(v) else None
        yield row("Zhang23-LLMNews", "|".join(key), r["article"], r["summary"], faithful,
                  f"majority of {len(v)} annotators (tie = undecided)", subset=r["dataset"],
                  extra={"votes": v, "generator": r["model"]})


def restored(name):
    """Sources restored by scripts/candidates/restore_sources.py (empty if not run)."""
    p = RAW / "restored" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def koh22():
    """Koh et al. EMNLP 2022 (arXiv / GovReport long docs): % factually consistent sentences per annotator.
    faithful iff every annotator found no inconsistent sentence. Source text is not in the release."""
    ann = load_json_any(repo("huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization") / "annotation_data.jsonl")
    main = load_json_any(repo("huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization") /
                         "robust_long_abstractive_human_annotation_dataset.jsonl")
    sources = restored("koh22")
    for k, (m, a) in enumerate(zip(main, ann)):
        scores = [json.loads(a[x])["factual_score"] if isinstance(a[x], str) else a[x]["factual_score"]
                  for x in ("a1", "a2", "a3") if x in a]
        doc = sources.get(f"{m['dataset']}:{m['dataset_id']}")
        yield row("Koh22-LongSum", f"{m['dataset']}:{m['dataset_id']}:{m['model_type']}", doc, m["model_summary"],
                  all(float(s) >= 0.9999 for s in scores), "faithful iff all annotators: 100% sentences consistent",
                  subset=m["dataset"], group=f"{m['dataset']}:{m['dataset_id']}",
                  extra={"needs_source_restore": None if doc else f"{m['dataset']} id {m['dataset_id']}",
                         "source_origin": "restored by id" if doc else None})


def storysumm():
    """StorySumm: final label (0 unfaithful, 1 faithful)."""
    for k, r in load_json_any(repo("melaniesubbiah__storysumm") / "storysumm.json").items():
        summ = r["summary"]
        summ = " ".join(ast.literal_eval(summ)) if isinstance(summ, str) and summ.startswith("[") else (
            " ".join(summ) if isinstance(summ, list) else summ)
        yield row("StorySumm", k, r["story"], summ, str(r["label"]) == "1", "release final label",
                  subset=r["split"], group=f"story:{r['story-id']}",
                  extra={"sentence_errors": r.get("errors"), "explanations": r.get("explanations"),
                         "difficulty": r.get("difficulty"), "generator": r.get("model")})


def faithbench():
    """FaithBench: worst label across annotators (official binarize.py 'worst'); Unwanted = unfaithful.
    Worst = Questionable is left undecided."""
    with open(repo("vectara__FaithBench") / "FaithBench.csv", newline="") as f:
        for k, r in enumerate(csv.DictReader(f)):
            w = r["worst-label"]
            faithful = False if w == "Unwanted" else True if w in ("Consistent", "Benign") else None
            yield row("FaithBench", k, r["source"], r["summary"].strip(), faithful,
                      "worst annotator label: Unwanted -> 0, Consistent/Benign -> 1, Questionable -> undecided",
                      extra={"generator": r["LLM"], "worst": w, "best": r["best-label"]})


def dialsummeval():
    """DialSummEval (SAMSum dialogues): 3 consistency ratings 1-5; faithful iff all 5, unfaithful iff any <= 3,
    otherwise undecided."""
    for r in load_json_any(repo("kite99520__DialSummEval") / "annotation_campus/human_judgment.jsonl"):
        anns = r["annotations"] if isinstance(r["annotations"], list) else json.loads(r["annotations"])
        c = [a["consistency"] for a in anns]
        faithful = True if min(c) == 5 else False if min(c) <= 3 else None
        yield row("DialSummEval", f"{r['id']}:{r['model_id']}", r["dialogue"].replace(" | ", "\n").strip(" |"),
                  r["summary"], faithful, "consistency: all 5 -> 1, any <=3 -> 0, else undecided",
                  extra={"consistency": c})


def msumbench():
    """MSumBench (English): sentence-level fact-verification labels; faithful iff every sentence is 1."""
    for r in load_json_any(repo("DISL-Lab__MSumBench") / "dataset/msumbench_en_v2.jsonl"):
        labels = r["fv_label"] if isinstance(r["fv_label"], list) else json.loads(r["fv_label"])
        yield row("MSumBench-en", r["uid"], r["input_text"], r["summary"], all(int(x) == 1 for x in labels),
                  "all sentence fv_label = 1", subset=f"{r['domain']}/{r['dataset']}",
                  group=f"{r['dataset']}:{r['doc_id']}",
                  extra={"generator": r["summary_model"], "sentence_labels": labels, "error_types": r.get("fv_error_type")})


def longsciverify():
    """LongSciVerify (arXiv/PubMed): only 3 sampled sentences per summary, 3 reviewers each.
    unfaithful iff a majority marks some sampled sentence non-factual; faithful iff all three sampled sentences
    are factual by majority (weak: unsampled sentences are unchecked)."""
    base = repo("jbshp__LongDocFACTScore") / "data"
    for corpus in ("arxiv", "pubmed"):
        docs = {d["article_id"]: d for d in load_json_any(base / f"raw_data/LongSciVerify/{corpus}_test.json")}
        revs = []
        for i in (1, 2, 3):
            with open(base / f"human_eval_results/LongSciVerify/{corpus}_reviewer_{i}.csv", newline="", encoding="utf-8-sig") as f:
                revs.append({r["id"]: r for r in csv.DictReader(f)})
        systems = [c for c in next(iter(revs[0].values())) if c not in ("id",) and not c.startswith("model_")]
        for did, r0 in revs[0].items():
            src = " ".join(json.loads(docs[did]["article_text"]) if isinstance(docs[did]["article_text"], str)
                           else docs[did]["article_text"]) if did in docs else None
            for m, sysname in enumerate(systems, start=1):
                sent_ok = []
                for s in (1, 2, 3):
                    v = [int(rv[did][f"model_{m}_sent_{s}_factuality"]) for rv in revs
                         if did in rv and rv[did][f"model_{m}_sent_{s}_factuality"].strip()]
                    sent_ok.append(None if not v else sum(v) * 2 > len(v))
                label = False if False in sent_ok else None if None in sent_ok else True
                yield row("LongSciVerify", f"{corpus}:{did}:{sysname}", src, r0[sysname], label,
                          "3 sampled sentences, majority of 3 reviewers (weak positive)", subset=corpus,
                          group=f"{corpus}:{did}", extra={"weak_label": True})


def ramprasad24():
    """Ramprasad'24 (BillSum / PubMed part, via FineSumFact human labels): sentence labels, 1 = error."""
    base = repo("DISL-Lab__FineSumFact") / "dataset"
    for split in ("train", "test"):
        for r in load_json_any(base / f"human_label_{split}.json"):
            if "faceval_domains" not in r["source"]:
                continue  # the rest re-packages AggreFact / DiaSumFact / TofuEval
            labels = r["label"] if isinstance(r["label"], list) else ast.literal_eval(r["label"])
            summ = r["model_summary"]
            summ = " ".join(ast.literal_eval(summ)) if isinstance(summ, str) and summ.startswith("[") else summ
            yield row("Ramprasad24", r["id"], r["doc"], summ, not any(int(x) for x in labels),
                      "all sentence labels 0 (no error)", subset=r["source"].split("_")[0],
                      extra={"sentence_labels_1_is_error": labels})


def lcfo():
    """LCFO: attribution (s_2a, 0-4) by ~3 annotators for human / model summaries at 20%, 10%, 5% length.
    faithful iff all give 4, unfaithful iff any <= 2, else undecided. Source text only for the Wikipedia subset."""
    base = hf("facebook__LCFO") / "data"
    src = {(r["subset"], r["item_id"]): r for r in pq.read_table(base / "source_data.parquet").to_pylist()}
    back = restored("lcfo")
    for r in pq.read_table(base / "summarization_eval.parquet").to_pylist():
        s = src.get((r["subset"], r["item_id"]), {})
        text = s.get("source_text") or back.get(f"{r['subset']}:{r['item_id']}")
        for ratio in ("20", "10", "5"):
            ev = r[f"eval_{ratio}"] or {}  # {annotator id: {s_2a: ..., ...} or None}
            a = []
            for per in ev.values():
                v = (per or {}).get("s_2a")
                a += [int(x) for x in (v if isinstance(v, list) else [v]) if x is not None]
            if not a:
                continue
            faithful = True if min(a) == 4 else False if min(a) <= 2 else None
            yield row("LCFO", f"{r['subset']}:{r['item_id']}:{r['model']}:{ratio}", text, r[f"summary_{ratio}"],
                      faithful, "attribution 0-4: all 4 -> 1, any <=2 -> 0, else undecided",
                      subset=r["subset"], group=f"{r['subset']}:{r['item_id']}",
                      extra={"summary_ratio": ratio, "generator": r["model"], "attribution": a,
                             "source_words": s.get("word_count"),
                             "needs_source_restore": None if text else f"{r['subset']} {r['item_id']}"})


def exteval():
    """ExtEval (CNN/DM extractive summaries, 16 systems): faithful iff no annotated problem (incorrect /
    incomplete coreference, incorrect / incomplete discourse, misleading information)."""
    keys = ("incorrect_coref", "incomplete_coref", "incorrect_discourse", "incomplete_discourse",
            "misleading1", "misleading2")
    for k, r in load_json_any(repo("ZhangShiyue__extractive_is_not_faithful") / "data/data_finalized.json").items():
        summ = re.sub(r"\s+", " ", re.sub(r"</?t>", " ", r["summary"])).strip()
        problems = {x: r.get(x) for x in keys if str(r.get(x, "no")).lower() not in ("no", "")}
        yield row("ExtEval", k, r["document"], summ, not problems, "any annotated problem -> unfaithful",
                  subset=k.split("_", 1)[1], group=f"exteval:{k.split('_')[0]}",
                  extra={"constructed": "extractive", "problems": problems})


def summexecedit():
    """SummExecEdit: consistent summaries taken from SummEdits, inconsistent ones made by executable edits."""
    for r in load_json_any(next(hf("Salesforce__summexecedit").glob("*.json"))):
        yield row("SummExecEdit", r["sample_id"], r["doc"], r["edited_summary"], r["edit_type"] == "summedits",
                  "edit_type summedits -> 1, summexecedit -> 0", subset=r["domain"],
                  group=f"see:{r['domain']}:{r['doc_id']}",
                  extra={"constructed": "edits", "explanation": r.get("explanation"),
                         "replaced": [r.get("original_text"), r.get("replace_text")], "generator": r.get("model")})


VERIGRAY_OK = {"explicitly-supported", "implicitly-supported", "no-fact"}
VERIGRAY_BAD = {"fabricated", "contradicting"}


def verigray():
    """VeriGray (FaithBench documents, newer LLM summaries): sentence labels; fabricated / contradicting -> 0,
    all supported or no-fact -> 1, only gray (out-dependent / ambiguous) problems -> undecided."""
    for k, r in enumerate(load_json_any(next(hf("Ding-Qiang__veri-gray").glob("*.jsonl")))):
        sents = r["sentences"] if isinstance(r["sentences"], list) else ast.literal_eval(r["sentences"])
        labs = {x["annotation"].lower() for x in sents}
        faithful = False if labs & VERIGRAY_BAD else True if labs <= VERIGRAY_OK else None
        yield row("VeriGray", k, r["question"], r["answer"].strip(), faithful,
                  "fabricated/contradicting -> 0; supported/no-fact only -> 1; gray only -> undecided",
                  extra={"generator": r.get("generator"), "sentence_labels": [x["annotation"] for x in sents]})


def codex_audit_payload():
    """TofuEval and Story-SumEval as converted by the Codex candidate audit (any sentence No -> 0; release label)."""
    p = PROJECT / "docs/dataset_candidate_audit_20261006_v1/audit_payload.jsonl"
    for r in load_json_any(p):
        faithful = None if r.get("faithful") is None or not r.get("labels_complete", True) else bool(r["faithful"])
        yield row(r["dataset"], r["record_id"], r.get("source"), r["summary"], faithful,
                  "Codex audit 2026-10-06 (TofuEval: any sentence No; Story-SumEval: release label)",
                  subset=r.get("subset", ""), group=r.get("source_group"),
                  extra={"query": r.get("query") or None, "orig_split": r.get("split"), "generator": r.get("generator"),
                         "error_types": r.get("error_types"), "source_status": r.get("source_status")})


def survey_readers():
    sys.path.insert(0, str(PROJECT / "scripts/candidates/survey_readers"))
    import import_next_stage as ins
    return ins


def seahorse_en():
    """SEAHORSE English test, Q4 (fully attributable) Yes/No among Q1=Yes rows; source restored by GEM id."""
    ins = survey_readers()
    src = ins.seahorse_sources()
    for r in ins.seahorse_rows("test"):
        if r["worker_lang"] != "en-US" or not ins.seahorse_q4_valid(r):
            continue
        doc = src.get(r["gem_id"], (None,))[0]
        yield row("SEAHORSE-en", f"{r['gem_id']}:{r['model']}:{ins.digest(r['summary'])[:8]}", doc, r["summary"],
                  r["question4"] == "Yes", "Q4 Yes -> 1, No -> 0", subset=r["gem_id"].split("-")[0],
                  group=f"seahorse:{r['gem_id']}", extra={"generator": r["model"],
                                                          "needs_source_restore": None if doc else r["gem_id"]})


def bump():
    """BUMP: reference summary (faithful by assumption, once per article) + minimally edited unfaithful summary."""
    ins = survey_readers()
    seen = set()
    for r in ins.bump_rows():
        key = (r["task"], r["article_id"])
        if key not in seen:
            seen.add(key)
            yield row("BUMP", f"{r['task']}:{r['article_id']}:ref", r["article"], r["reference_summary"], True,
                      "reference = faithful (assumed)", subset=r["task"], group=f"bump:{r['article_id']}",
                      extra={"constructed": "edits"})
        yield row("BUMP", f"{r['task']}:{r['article_id']}:{r['id']}", r["article"], r["edited_summary"], False,
                  "edited = unfaithful", subset=r["task"], group=f"bump:{r['article_id']}",
                  extra={"constructed": "edits", "error_type": r.get("error_type")})


def diasumfact():
    """DiaSumFact (SAMSum dialogues, QMSum query spans): any sentence with an error class -> 0."""
    ins = survey_readers()
    for r in ins.diasumfact_rows():
        errs = [a["error_class"] for s in r["sentences"] for a in s["annotation"] if a["error_class"] != "No Error"]
        src = "\n".join(u if isinstance(u, str) else ": ".join(str(x) for x in u.values()) for u in r["utterances"])
        yield row("DiaSumFact", f"{r['dialog_id']}:{r['model']}", src, r["summary"], not errs,
                  "any sentence error class -> 0", subset=r["dataset_name"], group=f"dsf:{r['dialog_id']}",
                  extra={"query": r["query"], "error_classes": errs, "generator": r["model"]})


def longeval():
    """LongEval (PubMed, SQuALITY): FINE units, each judged by up to 3 workers; a unit is unsupported when the
    majority says No; summary 0 iff some unit unsupported."""
    ins = survey_readers()
    rows, _ = ins.longeval_rows()
    votes = collections.defaultdict(lambda: collections.defaultdict(list))
    for pattern in ("pubmed_annotations/pubmed*fine/*.csv", "squality_annotations/squality_fine/*.csv"):
        _, kept = ins._longeval_fine(pattern)
        for r in kept:
            setting = r["_setting"].replace("_fine", "")
            setting = "squality" if setting.startswith("squality") else setting
            story = f'{r["Input.doc_id"]}_{r["Input.model"]}'.replace("-", "_")
            votes[(setting, story)][ins._span(r["Input.annotated_summary"])].append(
                r["Answer.semantic-similarity.label"])
    for r in rows:
        units = votes.get((r["subset"], r["story"]), {})
        bad = [u for u, v in units.items() if sum(x == "No" for x in v) * 2 > len(v)]
        faithful = None if not units else not bad
        yield row("LongEval", f"{r['subset']}:{r['story']}", r["source"], r["summary"], faithful,
                  "unit unsupported by majority -> summary 0", subset=r["subset"], group=f"longeval:{r['doc_id']}",
                  extra={"query": r["query"], "units": len(units), "unsupported_units": len(bad)})


def longnovel():
    """LongNovel (Chinese novels + BookSum chapters): paper rule score 0-2 hallucinated, 3-5 not."""
    ins = survey_readers()
    for r in ins.longnovel_rows():
        if r["exact_duplicate"]:
            continue
        yield row("LongNovel", f"{r['tier']}:{r['index']}", r["article"], r["summary"], int(r["score"]) >= 3,
                  "score >= 3 -> 1 (paper rule)", subset=f"{r['tier']}/{r['language']}", group=f"ln:{norm_hash(r['article'])}",
                  extra={"language": r["language"], "types": r.get("types"), "reason": r.get("reason")})


def ragbench():
    """RAGBench (adjacent task: grounded QA, not summaries): adherence_score from the GPT-4 annotator, all splits."""
    for f in sorted((RAW / "hf/rungalileo__ragbench").glob("*/*/*.parquet")):
        sub, split = f.parent.name, f.name.split("-")[0]
        for r in pq.read_table(f).to_pylist():
            docs = r["documents"] if isinstance(r["documents"], list) else ast.literal_eval(r["documents"])
            yield row("QA:RAGBench", f"{sub}:{split}:{r['id']}", "\n\n".join(docs), r["response"],
                      None if r["adherence_score"] is None else bool(r["adherence_score"]),
                      "adherence_score (GPT-4 annotator) True -> 1", subset=sub,
                      extra={"query": r["question"], "orig_split": split, "llm_label": True,
                             "generator": r.get("generation_model_name")})


def halubench():
    """HaluBench (adjacent task: grounded QA): PASS -> 1, FAIL -> 0; mixes human labels and perturbations."""
    for r in pq.read_table(next((RAW / "hf/PatronusAI__HaluBench").glob("*/data/*.parquet"))).to_pylist():
        yield row("QA:HaluBench", r["id"], r["passage"], r["answer"], r["label"] == "PASS", "PASS -> 1",
                  subset=r["source_ds"], extra={"query": r["question"]})


def v1():
    """benchmark_v1 (current five datasets, dev + test) for side-by-side reading; labels as frozen."""
    for split in ("dev", "test"):
        for r in load_json_any(PROJECT / "data/benchmark_v1" / f"{split}.jsonl"):
            yield row(f"v1:{r['dataset']}", r["id"], "\n\n".join(r["sources"]), r["summary"], bool(r["faithful"]),
                      "benchmark_v1 frozen label", subset=r.get("subset", ""), group=r["source_group"],
                      extra={"query": r.get("query"), "orig_split": split, "generator": r.get("generator")})


CONVERTERS = [aggrefact, fib, summedits, halueval, zhang23, koh22, storysumm, faithbench, dialsummeval,
              msumbench, longsciverify, ramprasad24, lcfo,
              exteval, summexecedit, verigray, codex_audit_payload, seahorse_en, bump, diasumfact, longeval,
              longnovel, v1, ragbench, halubench]


def new_stats(doc):
    return {"converter_doc": doc, "rows": 0, "faithful": 0, "unfaithful": 0, "undecided": 0, "groups": set(),
            "with_source": 0, "subsets": collections.Counter(), "src_bins": collections.Counter(),
            "sum_bins": collections.Counter(), "src_bins_decided": collections.Counter()}


def main():
    only = set(filter(None, os.environ.get("CAND_ONLY", "").split(",")))  # optional subset of converter names
    stats, sources_by_ds = {}, collections.defaultdict(set)
    with open(OUT / "converted.jsonl", "w") as out:
        for conv in CONVERTERS:
            if only and conv.__name__ not in only:
                continue
            try:
                rows = list(conv())
            except Exception as e:  # a missing download must not hide the other datasets
                print(f"!! {conv.__name__} failed: {type(e).__name__}: {e}")
                continue
            for r in rows:
                st = stats.setdefault(r["dataset"], new_stats(conv.__doc__.strip().split("\n")[0]))
                st["rows"] += 1
                st[{True: "faithful", False: "unfaithful", None: "undecided"}[r["faithful"]]] += 1
                st["groups"].add(r["group"])
                st["subsets"][r["subset"]] += 1
                r["sum_tokens"] = len(ENC.encode_ordinary(r["summary"]))
                st["sum_bins"][bin_of(r["sum_tokens"], SUM_BINS)] += 1
                if r["source"]:
                    st["with_source"] += 1
                    r["src_tokens"] = len(ENC.encode_ordinary(r["source"]))
                    b = bin_of(r["src_tokens"], SRC_BINS)
                    st["src_bins"][b] += 1
                    if r["faithful"] is not None:
                        st["src_bins_decided"][(b, r["faithful"])] += 1
                    sources_by_ds[r["dataset"]].add(norm_hash(r["source"]))
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name, st in stats.items():
        st["groups"] = len(st["groups"])
        st["subsets"] = dict(st["subsets"].most_common())
        st["src_bins"] = {n: st["src_bins"][n] for _, n in SRC_BINS}
        st["sum_bins"] = {n: st["sum_bins"][n] for _, n in SUM_BINS}
        st["src_bins_decided"] = {n: {"faithful": st["src_bins_decided"][(n, True)],
                                      "unfaithful": st["src_bins_decided"][(n, False)]} for _, n in SRC_BINS}
        print(f"{name:26} rows {st['rows']:6} F/U/? {st['faithful']}/{st['unfaithful']}/{st['undecided']} "
              f"groups {st['groups']} src {st['src_bins']}")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    names = list(sources_by_ds)
    overlap = {f"{a}~{b}": len(sources_by_ds[a] & sources_by_ds[b]) for i, a in enumerate(names) for b in names[i + 1:]
               if sources_by_ds[a] & sources_by_ds[b]}
    (OUT / "overlap.json").write_text(json.dumps(overlap, indent=1))
    print("source overlap:", overlap)


if __name__ == "__main__":
    main()
