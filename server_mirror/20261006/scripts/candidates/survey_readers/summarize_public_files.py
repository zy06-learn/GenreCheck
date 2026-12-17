"""Describe frozen public files; lengths are whitespace word counts, not tokens."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sources" / "data"


def read(repo, path):
    file = DATA / repo.replace("/", "__") / path
    if file.suffix == ".csv":
        return list(csv.DictReader(file.open(encoding="utf-8-sig")))
    if file.suffix == ".jsonl":
        return [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    return json.loads(file.read_text())


def lengths(texts):
    values = sorted(len(text.split()) for text in texts if isinstance(text, str) and text.strip())
    if not values:
        return None
    return {"n_nonempty": len(values), "mean": round(mean(values), 2),
            "median": median(values), "min": values[0], "max": values[-1],
            "p90_nearest_rank": values[(9 * len(values) + 9) // 10 - 1]}


def describe(rows, doc, summary, group):
    return {"rows": len(rows), "source_groups": len({group(row) for row in rows}),
            "source_words_weighted_by_summary": lengths([doc(row) for row in rows]),
            "summary_words": lengths([summary(row) for row in rows])}


def inventory():
    out = {"word_count_method": "Python str.split; no inference or tokenizer; source lengths weighted by summary"}
    uni = read("DISL-Lab/UniSumEval-v1.0", "data/unisumeval_faithfulness.jsonl")
    out["UniSumEval"] = describe(uni, lambda r: r["input_context"], lambda r: r["summary"],
                                 lambda r: (r["source"], r["doc_id"]))
    out["UniSumEval"]["missing_sentences"] = sum(r["sentences"] is None for r in uni)
    out["UniSumEval"]["missing_labels"] = sum(r["fact_verification_label"] is None for r in uni)
    out["UniSumEval"]["success_states"] = dict(Counter(r["summary_success_state"] for r in uni))
    usable_uni = [r for r in uni if r["summary_success_state"] == "success"
                  and r["fact_verification_label"] is not None]
    out["UniSumEval"]["usable_labeled"] = describe(
        usable_uni, lambda r: r["input_context"], lambda r: r["summary"],
        lambda r: (r["source"], r["doc_id"]))
    out["UniSumEval"]["domains"] = {}
    for domain in sorted({r["source"] for r in uni}):
        rows = [r for r in uni if r["source"] == domain]
        out["UniSumEval"]["domains"][domain] = describe(
            rows, lambda r: r["input_context"], lambda r: r["summary"], lambda r: r["doc_id"])
        out["UniSumEval"]["domains"][domain]["labeled_summaries"] = sum(
            r["fact_verification_label"] is not None for r in rows)
    faith = [s for b in range(1, 17) if b != 13
             for s in read("vectara/FaithBench", f"data_for_release/batch_{b}.json")["samples"]]
    out["FaithBench_final_JSON"] = describe(faith, lambda r: r["source"], lambda r: r["summary"],
                                             lambda r: r["source"])
    out["FaithBench_root_CSV_rows"] = len(read("vectara/FaithBench", "FaithBench.csv"))
    diver = read("HJZnlp/Infuse", "DiverSumm.csv")
    out["DiverSumm"] = describe(diver, lambda r: r["doc"], lambda r: r["summary"],
                               lambda r: (r["origin"], r["doc"]))
    out["DiverSumm"]["domains"] = {}
    for origin in sorted({r["origin"] for r in diver}):
        rows = [r for r in diver if r["origin"] == origin]
        out["DiverSumm"]["domains"][origin] = describe(
            rows, lambda r: r["doc"], lambda r: r["summary"], lambda r: r["doc"])
        out["DiverSumm"]["domains"][origin]["unique_release_ids"] = len({r["id"] for r in rows})
    out["TofuEval"] = {}
    for dataset in ["mediasum", "meetingbank"]:
        out["TofuEval"][dataset] = {}
        for split in ["dev", "test"]:
            rows = read("amazon-science/tofueval", f"factual_consistency/{dataset}_factual_eval_{split}.csv")
            summaries = defaultdict(list)
            for row in rows:
                summaries[(row["doc_id"], row["topic"], row["model_name"])].append(row)
            texts = [" ".join(r["summ_sent"] for r in sorted(group, key=lambda r: int(r["sent_idx"])))
                     for group in summaries.values()]
            out["TofuEval"][dataset][split] = {
                "sentence_rows": len(rows), "summary_groups": len(summaries),
                "source_groups": len({r["doc_id"] for r in rows}), "summary_words": lengths(texts),
                "models": dict(Counter(r["model_name"] for r in rows)),
            }
    sources = read("ParticleMedia/RAGTruth", "dataset/source_info.jsonl")
    responses = read("ParticleMedia/RAGTruth", "dataset/response.jsonl")
    source_map = {row["source_id"]: row for row in sources}
    out["RAGTruth_source_task_counts"] = dict(Counter(r["task_type"] for r in sources))
    out["RAGTruth_sources"] = dict(Counter(r["source"] for r in sources))
    summary_rows = [r for r in responses if source_map[r["source_id"]]["task_type"].lower() == "summary"]
    out["RAGTruth_summary"] = describe(
        summary_rows, lambda r: source_map[r["source_id"]]["source_info"],
        lambda r: r["response"], lambda r: r["source_id"])
    out["RAGTruth_summary"]["splits"] = dict(Counter(r["split"] for r in summary_rows))
    out["RAGTruth_summary"]["quality"] = dict(Counter(r["quality"] for r in summary_rows))
    out["LongSciVerify"] = {}
    for domain in ["arxiv", "pubmed"]:
        docs = read("jbshp/LongDocFACTScore", f"data/raw_data/LongSciVerify/{domain}_test.json")
        annot = read("jbshp/LongDocFACTScore", f"data/human_eval_results/LongSciVerify/{domain}_reviewer_1.csv")
        summaries = [row[field] for row in annot for field in ["gencomparesumabs", "dancersum", "section_conditional"]]
        out["LongSciVerify"][domain] = {
            "source_groups": len(docs), "unique_summary_count": len(summaries),
            "source_words": lengths([" ".join(row["article_text"]) for row in docs]),
            "summary_words": lengths(summaries),
            "annotation_scope": "Only three sampled sentences per summary against retrieved snippets",
        }
    return out


if __name__ == "__main__":
    result = inventory()
    (ROOT / "public_file_statistics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
