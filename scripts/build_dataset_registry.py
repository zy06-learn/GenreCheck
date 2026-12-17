"""Build the registry and a 20-study reading guide from live audit artifacts."""
import collections
import csv
import json
import re
import sys
from pathlib import Path

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs/dataset_registry_20261008"
SERVER = "~/projects/summary-verification-benchmark"
REMOTE = SERVER + "/data/dataset_registry_20261008"
POOL = json.loads((BASE / "existing_pool_profile.json").read_text())["profiles"]
NATIVE = json.loads((BASE / "native_release_profiles.json").read_text())["profiles"]
FILES = json.loads((BASE / "existing_file_inventory.json").read_text())["files"]
MANIFEST = json.loads((BASE / "acquisition_manifest.json").read_text())
NEW = [r for r in MANIFEST["files"] if r["status"] != "failed"]
ROWS = []


def paths(*patterns):
    out = []
    for pattern in patterns:
        matched = [r["path"] for r in FILES + NEW if pattern in r["path"] and not r.get("lfs_pointer")]
        matched.sort(key=lambda p: (Path(p).suffix not in {".json", ".jsonl", ".csv", ".parquet", ".xlsm", ".zip"}, len(p)))
        out.extend(matched[:1])
    return " ; ".join(dict.fromkeys(out))


def native(name):
    return [r for r in NATIVE if r["dataset"] == name]


def add(name, domain, origin, unit, fields, status, source_url, paper_url="", pool=None,
        native_name=None, raw_paths="", duplicates="", notes="", count=None, count_unit="",
        reading=0, state="already_on_server"):
    p = POOL.get(pool, {})
    ns = native(native_name) if native_name else []
    if count is None:
        count = sum(x.get("raw_rows", 0) for x in ns) if ns else p.get("candidate_rows", "")
    if not count_unit:
        count_unit = "native_release_rows" if ns else "existing_exploratory_view_rows"
    row = dict(dataset=name, domain=domain, availability_class=status, label_origin=origin,
        annotation_unit=unit, native_fields=fields, record_count=count, count_unit=count_unit,
        full_text_rows_in_count=(sum(x.get("nonempty_source_summary_rows") or 0 for x in ns)
                                 if ns else p.get("nonempty_source_summary_rows", "")),
        exact_source_texts_in_view=(ns[0].get("exact_source_texts", "") if len(ns) == 1 else p.get("exact_nonempty_source_texts", "")),
        exact_summary_texts_in_view=(ns[0].get("exact_summary_texts", "") if len(ns) == 1 else p.get("exact_summary_texts", "")),
        server_state=state, server_paths=raw_paths, existing_reading_view=(SERVER + "/data/candidate_pool_20261008/converted.jsonl" if pool else ""),
        view_selector=("dataset=" + pool if pool else ""), source_url=source_url, paper_url=paper_url,
        duplicate_or_overlap=duplicates, limitations=notes, reading_order=reading, checked_date="2026-10-08")
    ROWS.append(row)
    return row


def main():
    # Original annotation studies or separately useful subsets, not a new benchmark protocol.
    specs = [
      ("RAGTruth-Summary", "新闻", "人工", "span", "source_info + response; labels spans", "A", "https://github.com/ParticleMedia/RAGTruth", "https://aclanthology.org/2024.acl-long.585/", "v1:RAGTruth-Summary", "ParticleMedia__RAGTruth/dataset/source_info.jsonl", 1,
       "原始 Summary 任务 5,658 条（train 4,758/test 900），943 source IDs；现有 v1 阅读视图 1,122 条。仅取 Summary，不能混入 QA/Data2txt。"),
      ("UniSumEval", "跨领域", "人工", "sentence", "input_context; summary; fact_verification_label; faithfulness_score", "A", "https://github.com/DISL-Lab/UniSumEval-v1.0", "https://aclanthology.org/2024.findings-emnlp.227/", "v1:UniSumEval", "DISL-Lab__UniSumEval-v1.0/data/unisumeval_faithfulness.jsonl", 2,
       "原始 faithfulness 发布 2,025 条；现有 v1 阅读视图 1,828 条，含长度/资格筛选。"),
      ("FaithBench", "新闻/现代 LLM", "人工专家", "span / annotator disagreement", "source; summary; annotations; severity", "A", "https://github.com/vectara/FaithBench", "https://aclanthology.org/2025.naacl-short.38/", "FaithBench", "vectara__FaithBench/FaithBench.csv", 5,
       "800 条；官方允许不同严重度聚合。现有视图有 77 条 undecided；不可强行当负例或宣称统一 gold。"),
      ("Zhang23-LLMNews", "新闻/LLM", "人工多数票", "summary", "article; model summaries; faithfulness votes", "A", "https://github.com/Tiiiger/benchmark_llm_summarization", "https://aclanthology.org/2024.tacl-1.3/", "Zhang23-LLMNews", "Tiiiger__benchmark_llm_summarization/README.md", 6,
       "3,649 为既有转换视图，部分空摘要行此前被跳过；保留原始投票。"),
      ("TofuEval", "采访/会议", "人工", "sentence", "document_id; topic; summary sentences; factual labels", "A", "https://github.com/amazon-science/tofueval", "https://aclanthology.org/2024.naacl-long.251/", "TofuEval", "amazon-science__tofueval/factual_consistency/", 7,
       "原文已恢复；1,777 组摘要记录中有 5 组句号/重复异常，严格可用数需另审；topic/query 需要保留。"),
      ("DiaSumFact", "对话/会议", "人工", "sentence / error span", "annotations.json; summary sentences; error_class; span", "A", "https://github.com/731935354/Dia-Sum-Fact", "https://aclanthology.org/2023.acl-long.377/", "DiaSumFact", "731935354__Dia-Sum-Fact/annotations.json", 8,
       "475 摘要；QMSum 部分的输入是与 query 相关的片段，不是完整会议。"),
      ("DialSummEval", "SAMSum 对话", "人工量表", "summary / 3 ratings", "consistency 1-5; dialogue; model summary", "A", "https://github.com/kite99520/DialSummEval", "https://aclanthology.org/2022.naacl-main.418/", "DialSummEval", "kite99520__DialSummEval/README.md", 9,
       "1,400 条；量表二值化阈值未在本任务决定，阅读时看原始 3 人评分。"),
      ("DiverseSumm-LongFormFact", "多文档新闻", "人工", "sentence", "document bundle; summary; sentence labels", "A", "https://github.com/meetdavidwan/longformfact", "https://aclanthology.org/2025.naacl-long.442/", "v1:DiverseSumm-LongFormFact", "meetdavidwan__longformfact/data/metric_benchmark/diversesumm.jsonl", 10,
       "377 条摘要、100 组文档；与 DiverSumm 不同。跨组共享成员原文需单独查重。"),
      ("DiverSumm", "科学/政府/会议/多文档", "人工", "summary / fine annotations", "DiverSumm.csv; document; summary; labels", "A", "https://github.com/HJZnlp/Infuse", "https://aclanthology.org/2024.eacl-long.102/", "v1:DiverSumm", "HJZnlp__Infuse/DiverSumm.csv", 11,
       "此处为 v1 阅读视图 560 条，不等于原始发布总量；与 DiverseSumm 名称相近但资源不同。"),
      ("ScreenEval", "剧本/长对话", "人工", "utterance / summary annotations", "original_convo; inferred_summary; annotated_summary; agg_label", "A", "https://github.com/asappresearch/scale-score", "https://arxiv.org/abs/2310.13189", "v1:ScreenEval", "files/screeneval/screen_eval.json", 12,
       "当前文件为 614 个句子标注项；现有 v1 视图是 153 条摘要记录/51 原文。README 的 624 句/52 原文是不同统计，需保留版本差异。不能把句子数当摘要数。"),
      ("LongEval", "PubMed / SQuALITY 故事", "人工", "clause / summary rating", "FINE Yes/No units; COARSE ratings; source text", "A", "https://github.com/martiansideofthemoon/longeval-summarization", "https://aclanthology.org/2023.eacl-main.121/", "LongEval", "martiansideofthemoon__longeval-summarization/drive/", 13,
       "120 摘要记录；PubMed 30 + blocked 30 + SQuALITY 60；部分标注者看到不同单元子集。"),
      ("LongSciVerify", "arXiv / PubMed", "人工抽样句子", "3 sampled sentences / summary", "raw_data + human_eval_results; reviewer labels", "B", "https://github.com/jbshp/LongDocFACTScore", "https://aclanthology.org/2024.lrec-main.941/", "LongSciVerify", "jbshp__LongDocFACTScore/data/raw_data/LongSciVerify/arxiv_test.json", 14,
       "90 条摘要，既有转换只关联出 75 条非空原文；每条只抽 3 句，全部抽样句正确不代表整篇摘要正确。"),
      ("StorySumm", "Reddit 故事", "人工", "summary / error explanations", "story; summary; label; errors; difficulty", "A", "https://github.com/melaniesubbiah/storysumm", "https://aclanthology.org/2024.emnlp-main.557/", "StorySumm", "melaniesubbiah__storysumm/storysumm.json", 15,
       "96 条，32 个原文；与 Story-SummEval 是两个数据集。"),
      ("SummEdits", "10 个领域", "人工编辑与验证", "summary / edit types", "doc; summary; label; domain; seed_summary; edit_types", "A", "https://huggingface.co/datasets/salesforce/summedits", "https://aclanthology.org/2023.emnlp-main.600/", "SummEdits", "salesforce__summedits/ce0c479aaf59259abb6b67e42248b2f49004b7d5/summedits.json", 16,
       "6,348 条；人工编辑构造分布，独立于自然生成错误分布讨论。"),
      ("BUMP", "新闻", "人工最小编辑", "edited / reference pairs", "task1_dataset.json; task2_dataset.json; edit types", "A", "https://github.com/dataminr-ai/BUMP", "", "BUMP", "dataminr-ai__BUMP/data/task1_dataset.json", 17,
       "现有视图 1,182 条含原参考侧；参考侧为正确的假设未经逐条验证，不能把构造正例当自然 gold。"),
      ("MSumBench", "新闻/科学/政府/会议/对话", "人工流程含 LLM 辅助", "sentence / error types", "source; summary; fv_label; error types", "A", "https://github.com/DISL-Lab/MSumBench", "https://aclanthology.org/2025.acl-long.702/", "MSumBench-en", "DISL-Lab__MSumBench/README.md", 20,
       "1,200 是英文既有视图；原始仓库还有中文部分，未纳入此视图。标签流程中的 LLM 辅助须披露。"),
      ("FIB", "CNN/DM / XSum", "配对构造/人工验证干扰项", "choice / summary", "input; list_choices; lbl; dataset", "A", "https://huggingface.co/datasets/r-three/fib", "https://aclanthology.org/2023.findings-acl.322/", "FIB", "r-three__fib/e8aa28670485bbe09d7cc3ce8a47ea4186f01429/test.jsonl", 0,
       "7,158 是展开选项后的候选摘要记录，不是 7,158 篇独立原文。"),
      ("HaluEval-Summarization", "CNN/DM", "LLM 合成", "paired summaries", "document; right_summary; hallucinated_summary", "D", "https://github.com/RUCAIBox/HaluEval", "https://aclanthology.org/2023.emnlp-main.397/", "HaluEval-Sum", "RUCAIBox__HaluEval/data/summarization_data.json", 0,
       "原始 10,000 对，展开为 20,000 摘要记录；参考侧正确属于构造假设；与 RAGTruth 共享部分新闻原文。"),
      ("Ramprasad24", "BillSum / PubMed", "人工", "sentence", "doc; model_summary; label; source", "A", "https://github.com/DISL-Lab/FineSumFact", "https://aclanthology.org/2024.eacl-short.7/", "Ramprasad24", "DISL-Lab__FineSumFact/dataset/human_label_train.json", 0,
       "167 条来自 FineSumFact-Human 的对应 source；不能再与整合包累加。"),
      ("Koh22-LongSum", "arXiv / GovReport", "人工", "sentence consistency percentage / 3 ratings", "summary; source IDs; per-reviewer proportion", "A", "https://github.com/huankoh/How-Far-are-We-from-Robust-Long-Abstractive-Summarization", "https://aclanthology.org/2022.emnlp-main.172/", "Koh22-LongSum", "huankoh__How-Far-are-We-from-Robust-Long-Abstractive-Summarization/robust_long_abstractive_human_annotation_dataset.jsonl", 0,
       "408 摘要，34 原文；34 篇现已恢复，额外原文映射在 restored/koh22.json；二值阈值需单独决定。"),
      ("LCFO", "10 类长文档", "人工量表", "length variants / attribution ratings", "source_data; summarization_eval; s_2a attribution 0-4", "B", "https://huggingface.co/datasets/facebook/LCFO", "https://arxiv.org/abs/2412.08268", "LCFO", "facebook__LCFO/9109c9f66e74a0b78b82aba2b54ffeecf3b57c44/data/summarization_eval.parquet", 0,
       "2,976 个摘要/长度视图记录中只有 540 条现已关联非空原文；其余 2,436 待恢复。阈值未在本任务决定。"),
      ("Story-SummEval", "文学故事", "人工", "summary", "summary; factual; text_id; source", "B", "https://huggingface.co/datasets/Babelscape/story-summeval", "https://aclanthology.org/2024.findings-acl.841/", "Story-SumEval", "/raw/story/data/test.jsonl", 0,
       "319 条仅有 66 条在既有视图关联到非空原文；5 个来源映射还含目录页风险，66 不等于已验证完整可用数。"),
      ("SEAHORSE-English-Q4", "新闻/操作说明", "人工", "summary attribution", "summary; question1; question4; gem_id", "B", "https://github.com/google-research-datasets/seahorse", "https://aclanthology.org/2023.emnlp-main.584/", "SEAHORSE-en", "google-research-datasets__seahorse/seahorse_data.zip", 0,
       "英文 test Q4-valid 4,137 条，2,735 已有原文；wiki_lingua 1,402 待恢复。完整原始多语 train/val/test ZIP 已在。"),
      ("LongNovel", "中英文小说", "模型仲裁/注入/部分人工修订", "summary score 0-5", "article; summary; output.score; output.reason", "D", "https://huggingface.co/datasets/SII-BDML/LongNovel", "https://arxiv.org/abs/2608.18082", "LongNovel", "SII-BDML__LongNovel/test_16k.json", 0,
       "test 600 原始行去两个完全重复后 598；不能称为纯人工 gold；许可及逐行标签来源不明确。"),
      ("ExtEval", "抽取式新闻摘要", "人工", "summary / error types", "extractive summaries; correctness/context/temporal errors", "A", "https://github.com/ZhangShiyue/extractive_is_not_faithful", "", "ExtEval", "ZhangShiyue__extractive_is_not_faithful/", 0,
       "1,600 条；抽取式摘要独立作对照。"),
      ("SummExecEdit", "SummEdits 领域", "程序编辑构造", "summary", "doc; summary; executable edits; consistency", "D", "https://huggingface.co/datasets/Salesforce/summexecedit", "", "SummExecEdit", "Salesforce__summexecedit/", 0,
       "4,241 条；派生自 SummEdits，不能计为新独立文档来源。"),
      ("VeriGray", "FaithBench 来源/现代 LLM", "人工/灰区 taxonomy", "sentence", "source; summary; sentence taxonomy", "A", "https://huggingface.co/datasets/Ding-Qiang/veri-gray", "https://arxiv.org/abs/2510.21118", "VeriGray", "Ding-Qiang__veri-gray/", 0,
       "412 条；部分判断依赖外部知识，不能直接等同严格 D+S 支持关系；与 FaithBench 来源重叠。"),
    ]
    for name, domain, origin, unit, fields, status, url, paper, pool, pattern, priority, note in specs:
        pattern = {"Zhang23-LLMNews": "Tiiiger__benchmark_llm_summarization/likert_evaluation_results.json",
                   "DialSummEval": "kite99520__DialSummEval/annotation_campus/human_judgment.jsonl",
                   "MSumBench": "DISL-Lab__MSumBench/dataset/msumbench_en_v2.jsonl",
                   "ExtEval": "ZhangShiyue__extractive_is_not_faithful/data/data_finalized.json",
                   "SummExecEdit": "defies_summedits_final_all_combined.json",
                   "VeriGray": "FaithBench_sentence_level_reannotated_20251225.jsonl"}.get(name, pattern)
        row = add(name, domain, origin, unit, fields, status, url, paper, pool=pool,
                  raw_paths=paths(pattern), reading=priority, notes=note)
        if name == "Koh22-LongSum":
            row["server_paths"] += " ; " + SERVER + "/data/candidates_20261007/restored/koh22.json"
        if name == "LCFO":
            row["server_paths"] += " ; " + SERVER + "/data/candidates_20261007/restored/lcfo.json"
        if name == "RAGTruth-Summary":
            row["server_paths"] += " ; " + paths("ParticleMedia__RAGTruth/dataset/response.jsonl")
        if name == "TofuEval":
            row["server_paths"] += " ; ~/projects/NLP_ilp_dpp_mmr_experiment/external_data/tofueval_prepared/tofueval_sources.jsonl"
    agg_path = paths("Liyan06__AggreFact/data/aggre_fact_final.csv")
    component_names = {"CLIFF": "CLIFF", "Cao22": "Cao et al. 2022", "FactCC": "FactCC", "Goyal21": "Goyal & Durrett 2021", "Polytope": "Polytope", "XSumFaith": "XSumFaith"}
    for component, name in component_names.items():
        p = native("AggreFact-component:" + component)[0]
        extra = (paths("github/hddbang__PolyTope/") if component == "Polytope" else
                 paths("hallucination_annotations_xsum_summaries.csv") if component == "XSumFaith" else "")
        add(name, "新闻", "人工（AggreFact 统一视图）", "summary binary; native unit varies", "doc; summary; label; dataset; origin; model_name", "A",
            "https://github.com/Liyan06/AggreFact", native_name="AggreFact-component:" + component,
            raw_paths=agg_path + (" ; " + extra if extra else ""), duplicates="AggreFact component; other wrappers overlap", count_unit="AggreFact_processed_component_rows",
            notes=("记录数为 AggreFact 对应 component。" + ("Polytope 的 omission/addition/duplication 不直接当事实错误，保留原始 xlsm。" if component == "Polytope" else "FactCC 原始人工包官方旧地址返回 403；现成完整三元组已在 AggreFact。" if component == "FactCC" else "保留原始来源及聚合规则。")))
    add("FRANK", "CNN/DM / XSum 新闻", "人工", "sentence / error type", "article; summary; summary_sentences_annotations", "A",
        "https://github.com/artidoro/frank", "https://aclanthology.org/2021.naacl-main.383/", native_name="FRANK-native", raw_paths=native("FRANK-native")[0]["path"], reading=3, state="downloaded_this_task",
        duplicates="AggreFact FRANK component is a subset/processed view", notes="原始 2,246 行，2,243 精确 doc-summary 对；AggreFact 的 FRANK 是 1,393 行，不是同一版本规模。")
    add("SummEval", "CNN/DM 新闻", "人工专家/众包量表", "summary consistency rating", "decoded; expert_annotations.consistency; id -> CNN/DM article", "A",
        "https://github.com/Yale-LILY/SummEval", "https://aclanthology.org/2021.tacl-1.24/", raw_paths=paths("files/summeval/model_annotations.aligned.jsonl") + " ; " + agg_path,
        count=1600, count_unit="native_annotation_summary_rows", reading=4, duplicates="AggreFact SummEval component: 1,698 processed rows",
        notes="原始 model_annotations 1,600 行；需按 ID 关联原文，服务器已有 CNN/DM。AggreFact 的 1,698 行不能替代原始 1,600 的版本说明。只用 consistency。")
    for subset, number in [("CNNDM",235),("XSum",239)]:
        add("QAGS-" + subset, "新闻", "人工", "sentence / worker judgments", "article; summary_sentences[*].sentence; responses", "A",
            "https://github.com/W4ngatang/qags", "https://aclanthology.org/2020.acl-main.450/", raw_paths=paths("data/mturk_" + subset.lower() + ".jsonl"), count=number,
            count_unit="native_document_summary_rows", duplicates="AggreFact dataset=Wang20; TRUE QAGS", notes="原始逐句 judgments 保留；474 是两个子集之和，不能再与 Wang20 累加。", state="downloaded_this_task")
    add("CoGenSumm", "CNN/DM 新闻", "人工", "summary + sentence pairs", "source_id; summary; native_label; sentence_annotations", "A",
        "https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2002", "https://aclanthology.org/P19-1213/",
        raw_paths=REMOTE + "/raw/official/CoGenSumm/summary-correctness-v1.0.zip ; " + REMOTE + "/views/cogensumm_native_triples.jsonl",
        count=935, count_unit="native_summary_records_excluding_746_sentence_pair_sides", state="downloaded_and_reconstructed_this_task",
        duplicates="SummaC; SummaCoz; do not assume included in AggreFact",
        notes="已用本机已有 CNN/DM 缓存恢复全部 249 source IDs。共 935 摘要记录 + 746 句子对侧；所有 1,681 记录有原文。不是 AggreFact 九来源之一。")
    add("DeFacto", "XSum 新闻", "人工判断/纠错/自然语言反馈", "summary / error flags", "article; candidate; has_error; intrinsic_error; extrinsic_error; feedback", "A",
        "https://github.com/microsoft/DeFacto", "https://aclanthology.org/2023.acl-long.844/", native_name="DeFacto", raw_paths=" ; ".join(r["path"] for r in native("DeFacto")), reading=18,
        state="downloaded_this_task", notes="train 1,000 / val 486 / test 1,075，共 2,561 条。保留 has_error；无需只凭编辑与否臆造标签。")
    add("TreatFact", "临床研究摘要", "领域专家", "summary ratings / PICO errors", "Abstract; Summary; reviewer; ID; What is the overall factuality score", "A",
        "https://huggingface.co/datasets/KenLuo/TreatFact", "https://arxiv.org/abs/2402.13758", native_name="TreatFact", raw_paths=paths("TreatFact.csv"), reading=19,
        state="downloaded_this_task", count_unit="reviewer_annotation_rows", notes="248 标注行 / 170 精确 doc-summary 对 / 85 原文。原生 0-3 分数；二值阈值未决定。CC-BY-NC-ND-4.0。")
    # Keep original substudies explicit, but do not add their counts to LongEval again.
    for sub, number in [("PubMed",60),("SQuALITY",60)]:
        add("LongEval-" + sub, "生物医学" if sub == "PubMed" else "文学故事", "人工", "clause / summary", "LongEval native FINE / COARSE labels", "A",
            "https://github.com/martiansideofthemoon/longeval-summarization", raw_paths=paths("martiansideofthemoon__longeval-summarization/drive/"),
            count=number, count_unit="subset_summary_rows", duplicates="LongEval subset; counted within parent 120", notes="PubMed 包含 30 普通输出 + 30 blocked 输出。" if sub == "PubMed" else "60 条故事摘要；各 annotator 可看到不同 unit 子集。")
    for name, nname, status, url, note in [
      ("AggreFact", None, "F", "https://github.com/Liyan06/AggreFact", "9 个来源的统一视图；Wang20 对应 QAGS；不含 CoGenSumm；保留 component。"),
      ("FineSumFact-Human", "FineSumFact-Human", "F", "https://github.com/DISL-Lab/FineSumFact", "6,546 条是已有人工来源整合；与 AggreFact、DiaSumFact、TofuEval、Ramprasad24 重叠。原生 label 为句子标签列表。"),
      ("FineSumFact-Machine", "FineSumFact-Machine", "D", "https://github.com/DISL-Lab/FineSumFact", "真实 640,884,130 字节文件已下载并匹配 LFS SHA；旧 134 字节指针保留。102,640 行中 102,304 行非空 D+S，102,079 个精确对；不能当人工 gold。"),
      ("FactualConsistencyScores", "achandlr/FactualConsistencyScoresTextSummarization", "F", "https://huggingface.co/datasets/achandlr/FactualConsistencyScoresTextSummarization", "21,869 行中 20,000 来自 HaluEval 合成；21,867 精确 D+S 对。预计算 verifier 分数是模型结果，不是额外人工标签。"),
      ("SummaCoz", "nkwbtb/SummaCoz", "F", "https://huggingface.co/datasets/nkwbtb/SummaCoz", "3,569 train + 2,500 validation = 6,069 行，包含解释重复；原生 label 是 0/2 而不是默认 0/1；来源为 SummaC，非独立新增 gold。CC-BY-ND-4.0。"),
      ("LLM-AggreFact", "LLM-AggreFact-cached", "F", "https://huggingface.co/datasets/lytang/LLM-AggreFact", "服务器已有 revision 981dfd0b 的 dev 30,420 / test 29,320。混有 QA/claim 等任务，RAGTruth 组件亦混任务；不能把 59,740 claim 行当整篇摘要数。仅复用缓存，未提交访问协议。"),
      ("TRUE", None, "F", "https://github.com/google-research/true", "已下载官方 loader/README；摘要来源 FRANK、QAGS、XSumFaith/MNBM、SummEval 在目录中已有。没有运行包含 QA/FEVER 等全部 11 任务的下载器。"),
      ("SummaC", None, "F", "https://github.com/tingofurro/summac", "已下载官方 loader；六来源保留各自原始/统一视图，未运行会顺带获取 FactCC 合成训练大包的整套 loader。"),
    ]:
        if name == "AggreFact":
            add(name,"新闻","人工来源整合","summary binary","doc; summary; label; dataset; model_name",status,url,
                pool="AggreFact",raw_paths=agg_path,duplicates="9 component views",notes=note)
        else:
            ns = native(nname) if nname else []
            raw = " ; ".join(p["path"] for p in ns) if ns else paths("src/download_datasets.py" if name == "TRUE" else "summac/benchmark.py")
            add(name,"跨域/来源依赖","LLM 自动标签" if status == "D" else "整合/衍生", "claim" if name == "LLM-AggreFact" else "source-dependent",
                "; ".join(ns[0]["fields"]) if ns else "official loader / original resources",status,url,native_name=nname,
                raw_paths=raw,duplicates="underlying sources must be deduplicated",notes=note, count_unit="native_release_rows" if ns else "official_loader_only_no_new_data_rows",
                state="cached_already_on_server" if name == "LLM-AggreFact" else "already_on_server" if name == "FineSumFact-Human" else "downloaded_this_task")
    add("HotelCheckSpan", "酒店描述", "人工 / 另有 LLM 标注", "error span / annotator", "description; summary; annotations; spans", "C",
        "https://huggingface.co/datasets/patuchen/hotelcheckspan", "https://aclanthology.org/2026.lrec-1.782/", count=496, count_unit="dataset_card_examples_not_downloaded",
        state="gated_not_downloaded", notes="当前 HF 门控页面：496 examples / 1,482 人工 annotation records / 794 spans。需要本人接受分享联系信息及 evaluation-only 等条款；未代为申请。")
    add("FABLES", "整本书", "人工读者", "claim", "summary; claim labels; evidence; book ID", "C",
        "https://github.com/mungg/FABLES", "https://arxiv.org/abs/2404.01261", raw_paths=paths("mungg__FABLES/data/FABLES.json.zip"),
        count=130, count_unit="annotated_summaries_books_not_present", state="annotations_present_book_text_missing",
        notes="标注已在服务器：130 摘要/3,158 claims；完整 26 本书不随发布提供，需合法获得原文。未联系作者。")
    add("ROSE", "通用摘要", "人工 ACU 内容覆盖", "content units", "ACU coverage / quality", "E",
        "https://github.com/Yale-LILY/ROSE", state="excluded_no_factuality_labels", notes="ACU coverage 不能直接充当 factual consistency 标签；不下载进主事实性目录。")
    for name, pool, url in [("RAGBench (adjacent QA)","QA:RAGBench","https://huggingface.co/datasets/rungalileo/ragbench"),
                           ("HaluBench (adjacent QA)","QA:HaluBench","https://huggingface.co/datasets/PatronusAI/HaluBench")]:
        add(name,"grounded QA","混合/自动","answer / claim","contexts; answer; labels", "E",url,pool=pool,
            raw_paths=paths("rungalileo__ragbench/" if "RAGBench" in name else "PatronusAI__HaluBench/"), notes="服务器已有；不是摘要任务，排除主清单和 20 项阅读集。")
    keys = list(ROWS[0])
    assert len({r["dataset"] for r in ROWS}) == len(ROWS)
    selected = sorted((r for r in ROWS if r["reading_order"]), key=lambda r:r["reading_order"])
    assert len(selected) == 20 and {r["reading_order"] for r in selected} == set(range(1,21))
    assert all(r["server_paths"] for r in ROWS if r["availability_class"] not in {"C","E"})
    with (BASE / "dataset_registry.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(ROWS)
    (BASE / "dataset_registry.json").write_text(json.dumps(ROWS,ensure_ascii=False,indent=2))
    summary=dict(registry_rows=len(ROWS),class_counts=dict(collections.Counter(r["availability_class"] for r in ROWS)),reading_studies=20,
                 downloaded_files=len(NEW),downloaded_bytes=sum(r["bytes"] for r in NEW), download_failures=sum(r["status"]=="failed" for r in MANIFEST["files"]),
                 warning="Resource views and aggregate wrappers are not independent datasets; no globally deduplicated usable-gold N has been asserted.")
    (BASE / "registry_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    guide=["# dgxspark 摘要事实性数据集总目录（2026-10-08）", "", 
      f"已实查服务器并登记 **{len(ROWS)} 个资源/子集/整合视图**，附 **20 个标注研究的首批阅读入口**。这些条目不等于同样数量的独立人工 gold 数据集。",
      "",f"服务器总入口：`{REMOTE}`。本机同名目录保存 CSV、说明及核验记录；大数据文件保留在服务器。",
      "", "- `dataset_registry.csv` / `.json`：全量目录、实际路径、原生字段、标签来源、重复关系与限制。",
      "- `READING_20_ZH.md`：20 个研究的领域、条数口径、值得看的标注及完整路径。",
      "- `native_release_profiles.json`：新下载数据与经典组件的实际行数、精确文本去重数、原生字段及样本。",
      "- `existing_pool_profile.json`：既有转换视图的重新清点；不沿用旧版统计推断当前状态。",
      "- `existing_file_inventory.json`：限定 NLP 项目/相关缓存路径的现场文件清单。",
      "- `acquisition_manifest.json` / `VALIDATION.json`：版本、下载 URL、大小与 SHA-256，另记 FactCC 下载失败。",
      "", "## 本轮补齐与验证", "",
      f"成功下载 {len(NEW)} 个文件，共 {sum(r['bytes'] for r in NEW):,} 字节（约 746 MB）。包括 DeFacto、TreatFact、FactualConsistencyScores、SummaCoz、FineSumFact-Machine、QAGS、FRANK、XSumFaith、Polytope、CoGenSumm 及 TRUE/SummaC loader。",
      "FineSumFact 的旧文件只是 134 字节 LFS 指针；真实 640,884,130 字节文件已另存并匹配官方 LFS SHA。没有覆盖旧文件。",
      "CoGenSumm 已按 249 个原始 ID 连接服务器现有 CNN/DM：935 条摘要 + 746 条句子对侧，全部关联成功，原生标签保留。",
      "新下载 50 个文件已独立重算 SHA-256；benchmark_v1 的既有文件 hash 全部保持一致。本轮未运行模型、verifier、生成 API 或正式评测。",
      "", "## 状态与计数解释", "",
      "A：存在可研究的 D+S+人工事实性标注，仍可能需要标签聚合或含构造假设。B：已下载，但原文关联/标注覆盖有缺口。C：有访问或原文限制。D：自动或混合弱标签。E：缺少事实性标签或任务不兼容。F：整合/衍生资源，不能作为独立新增人工集累加。",
      "`record_count` 的单位必须与 `count_unit` 一起读。既有 `converted.jsonl` 的二值规则只作为先前探索性视图被记录，本轮没有批准或冻结量表阈值，也没有改写 gold。",
      "`full_text_rows_in_count` 只表示非空原文+摘要，不能自动等于标签合格、完整覆盖且去重后的可用数。精确文本 hash 计数不是语义去重。尚未给出全库统一去重后的 N_usable。",
      "", "## 需要特别保留的限制", "",
      "- TreatFact：248 标注行对应 170 条精确 doc-summary 对、85 个原文；保留 0–3 分数与 reviewer。",
      "- FactualConsistencyScores：21,869 行里 20,000 行来自 HaluEval；不能把整包称为人工 gold。",
      "- AggreFact：10,066 行，9 个组件，其中 Wang20 是 QAGS；不含 CoGenSumm。",
      "- LLM-AggreFact：服务器已有完整 dev/test parquet 缓存；59,740 是跨任务 claim 行数，不能当摘要数。RAGTruth 组件也不能整块认作摘要。",
      "- LongSciVerify：90 摘要仅 75 条在既有转换关联到原文；标注只覆盖每摘要抽样的 3 句。",
      "- LCFO：2,976 阅读视图中 540 条有原文，2,436 条待恢复；Koh22 的 34 原文则已全部恢复。",
      "- Story-SummEval：319 条中 66 条被先前脚本关联，但部分来源映射到目录页，仍需验证；SEAHORSE 英文 Q4 的 1,402 条 wiki_lingua 缺原文。",
      "- FactCC：官方旧人工包 URL 返回 HTTP 403，记录在 manifest；完整统一三元组仍可从已有 AggreFact 对应组件阅读。",
      "- HotelCheckSpan：当前官方 HF 为门控，需用户本人接受访问条款；FABLES 标注已有，但完整书籍未提供。",
      "- ROSE、RAGBench、HaluBench 已明确不计入摘要事实性主阅读集。",
      "", "## 范围", "",
      "扫描了当前 benchmark 的 data、相关 audit 目录、LLM-AggreFact 数据缓存，并抽查其他 NLP 项目数据目录。不是全服务器所有用户/挂载盘的穷尽盘点；`/mnt/stu/<user>` 对当前账号返回 Permission denied。系统盘约 2.5 TB 可用，新增数据放在可写的项目 data 目录。",
      "", "## 直接使用", "", "```sh", f"ssh dgxspark", f"cd {REMOTE}", "less READING_20_ZH.md", "python3 - <<'PY'", "import csv", "with open('dataset_registry.csv', encoding='utf-8-sig') as f:", "    for r in csv.DictReader(f):", "        print(r['dataset'], r['availability_class'], r['server_paths'])", "PY", "```", ""]
    (BASE / "README_ZH.md").write_text("\n".join(guide))
    reading=["# 首批 20 个数据集标注研究：阅读入口", "", "此顺序仅方便逐项阅读，不代表最终 benchmark 选集或质量排名。原始数据保留，先研究定义与标注，再决定任何二值映射。", "",
             "| 顺序 | 数据集 | 领域 | 当前登记条数 | 计数单位 | 状态 |", "| --- | --- | --- | ---: | --- | --- |"]
    for r in selected:
        unit = {"existing_exploratory_view_rows":"既有摘要阅读记录", "native_release_rows":"原始发布行",
                "native_annotation_summary_rows":"原始摘要标注记录", "reviewer_annotation_rows":"人工标注次数（170 摘要）"}.get(r["count_unit"], r["count_unit"])
        reading.append(f"| {r['reading_order']} | {r['dataset']} | {r['domain']} | {r['record_count']:,} | {unit} | {r['availability_class']} |")
    reading += ["", "每个数据集先核查：原文是否完整、摘要是什么粒度、标签判定什么、谁标注、是否覆盖全篇、来源/摘要是否重复。以下路径是服务器绝对路径。", ""]
    for r in selected:
        reading += [f"## {r['reading_order']}. {r['dataset']}", "", f"标签：{r['label_origin']}；单位：{r['annotation_unit']}。字段：`{r['native_fields']}`。", "",r["limitations"],"",
                    f"[原始发布]({r['source_url']})" + (f" · [论文]({r['paper_url']})" if r["paper_url"] else ""), "", "```text", r["server_paths"].replace(" ; ","\n"), "```", ""]
        if r["existing_reading_view"]:
            reading += [f"既有集中阅读视图：`{r['existing_reading_view']}`；选择 `{r['view_selector']}`。里面的二值标签仅是此前的探索性转换，需回看原生标注。", ""]
    (BASE / "READING_20_ZH.md").write_text("\n".join(reading))
    # URLs used to verify current release/access details, for source auditing.
    (BASE / "SOURCES.md").write_text("# Primary sources checked on 2026-10-08\n\n" + "\n".join("- " + u for u in sorted({r["source_url"] for r in ROWS})) + "\n")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
