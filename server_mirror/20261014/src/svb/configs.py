"""Every verifier configuration in the benchmark. Main-table representatives have main=True; all active
configurations are run (user rule: each method family runs all of its configurations).

status: active = implemented and run; deferred = planned, not run yet (reason in note).
Official settings unless the note says "adapter" (our change, reported as such).
"""
M = "svb.methods"


def c(family, cls, params=None, env="main", main=False, status="active", note=""):
    return dict(family=family, cls=cls, params=params or {}, env=env, main=main, status=status, note=note)


CONFIGS = {
    # Lexical
    "lex-rougeL-p": c("lexical", f"{M}.lexical:RougeLPrecision", main=True,
                      note="source as reference, ROUGE-L precision, rouge-score with stemming"),
    "lex-coverage": c("lexical", f"{M}.lexical:NewsroomFragments", {"metric": "coverage"},
                      note="Newsroom extractive coverage; extractiveness variable / lexical auxiliary"),
    "lex-density": c("lexical", f"{M}.lexical:NewsroomFragments", {"metric": "density"},
                     note="Newsroom extractive density; extractiveness variable / lexical auxiliary"),
}

# SummaC (sentence granularity as in the official README; first 100 source sentences unless full-read)
CONFIGS["summac-conv-vitc"] = c("summac", f"{M}.encoders:SummaCConvOfficial", main=True,
                                note="official default conv weights (vitc, percentile bins, entailment); "
                                     "reads first 100 source sentences and first 10 summary sentences")
for backbone in ["vitc", "vitc-base", "vitc-only", "mnli", "mnli-base", "anli"]:
    CONFIGS[f"summac-zs-{backbone}"] = c("summac", f"{M}.encoders:SummaCZSOfficial", {"backbone": backbone},
                                         note="official ZS (max over source sents, mean over summary sents)")
CONFIGS["summac-zs-vitc-fullread"] = c("summac", f"{M}.encoders:SummaCZSOfficial",
                                       {"backbone": "vitc", "max_doc_sents": 10 ** 9},
                                       note="ZS with the 100-sentence cap lifted (setting of the official class)")
for name in ["snli-base", "snli-large"]:
    CONFIGS[f"summac-zs-{name}"] = c("summac", f"{M}.encoders:SummaCZSOfficial", {"backbone": name},
                                     status="deferred", note="boychaboy SNLI checkpoints return HTTP 401")

# FactCC (HF port of the BERT-base classifier)
CONFIGS["factcc-official"] = c("factcc", f"{M}.encoders:FactCC", {"mode": "official"}, main=True,
                               note="512 BERT tokens, source truncated (only_first), padded to 512")
CONFIGS["factcc-chunked"] = c("factcc", f"{M}.encoders:FactCC", {"mode": "chunked"},
                              note="adapter: sentence-aligned source chunks filling the 512 window, max over chunks")

# MiniCheck (official Inferencer logic, local weights; whole summary = one claim unless -sent)
for short, variant in [("rbta", "roberta-large"), ("dbta", "deberta-v3-large"), ("ft5", "flan-t5-large")]:
    CONFIGS[f"minicheck-{short}"] = c("minicheck", f"{M}.minicheck:MiniCheckEncoder", {"variant": variant},
                                      main=short == "dbta", note="official: whole summary as one claim, max over chunks")
    CONFIGS[f"minicheck-{short}-sent"] = c("minicheck", f"{M}.minicheck:MiniCheckEncoder",
                                           {"variant": variant, "granularity": "sentence"},
                                           note="author-suggested sentence split; min over sentences of max over chunks")
CONFIGS["minicheck-bespoke7b"] = c("minicheck", f"{M}.minicheck:BespokePT",
                                   note="official SentenceFusion logic re-implemented in PyTorch (official runs vLLM)")

# FactCG
CONFIGS["factcg-official"] = c("factcg", f"{M}.encoders:FactCG", main=True,
                               note="official: whole summary as hypothesis, 550-word chunks, max")
CONFIGS["factcg-sent"] = c("factcg", f"{M}.encoders:FactCG", {"granularity": "sentence"},
                           note="adapter: sentence split, min over sentences of max over chunks")

# AlignScore (official nli_sp)
for size in ["base", "large"]:
    CONFIGS[f"alignscore-{size}"] = c("alignscore", f"{M}.encoders:AlignScoreOfficial", {"size": size})

# HHEM
CONFIGS["hhem-2.1-open"] = c("hhem", f"{M}.encoders:HHEM21", note="official predict(); T5-base encoder, no 512 cap")
CONFIGS["hhem-1.0-open"] = c("hhem", f"{M}.encoders:HHEM10", note="DeBERTa-v3-base cross-encoder, 512 tokens")

# FENICE (own env: transformers 4.38)
CONFIGS["fenice-coref-off"] = c("fenice", f"{M}.fenice:FENICEOfficial", {"use_coref": False}, env="fenice",
                                main=True)
CONFIGS["fenice-coref-on"] = c("fenice", f"{M}.fenice:FENICEOfficial", {"use_coref": True}, env="fenice")

# MQAG-Sum (authors' HF implementation; questions from the summary, sampled; N = questions per summary)
for g1 in ["race", "squad"]:
    for n in [1, 5, 10, 20, 50]:
        CONFIGS[f"mqag-{g1}-n{n}"] = c("mqag", f"{M}.mqag:MQAGVerifier", {"g1": g1, "num_questions": n},
                                       main=(g1, n) == ("race", 10),
                                       note="official reader input; long sources push the question out of the "
                                            "4096-token window")
CONFIGS["mqag-race-n10-keepq"] = c("mqag", f"{M}.mqag:MQAGVerifier",
                                   {"g1": "race", "num_questions": 10, "keep_question": True},
                                   note="adapter: truncate the source, never the question")

# Paper methods added 2026-10-14 for the four-dimension track run (assets: methods_reproduction_20261013_v1)
CONFIGS["wecheck"] = c("wecheck", f"{M}.encoders:WeCheck", main=True,
                       note="model card: one 512-token window, source truncated first, sigmoid(logit 0)")
CONFIGS["infuse"] = c("infuse", f"{M}.encoders:InFusE", main=True,
                      note="official INFUSE, vitc NLI fp16, reverse on, NLTK pre-segmentation (seg=0), mean over sentences")
CONFIGS["halluguard-4b"] = c("halluguard", f"{M}.reasoning_llm:HalluGuard", main=True,
                             note="card prompt + sampling (thinking, T=0.6/p=0.95/k=20), max_new_tokens capped at "
                                  "8192 (card: 32768); score = label-token log-odds GROUNDED vs HALLUCINATED (adapter), "
                                  "native class in aux")
CONFIGS["faithlens-8b"] = c("faithlens", f"{M}.reasoning_llm:FaithLens", main=True,
                            note="official LLMCheck logic in HF generate (official: vLLM), T=0.6, 8192 new tokens; "
                                 "score = answer-token log-odds yes vs no (adapter), native 0/1 support in aux")

# Direct LLM judges (PyTorch + FlashAttention-2; Qwen3.5 linear-attention layers use fla kernels)
for size in ["0.8B", "2B", "4B", "9B", "27B"]:
    CONFIGS[f"llm-qwen3.5-{size.lower()}-direct"] = c("llm", f"{M}.llm_judge:DirectJudge",
                                                     {"repo": f"Qwen/Qwen3.5-{size}"}, main=size == "9B")
CONFIGS["llm-qwen3-8b-direct"] = c("llm", f"{M}.llm_judge:DirectJudge", {"repo": "Qwen/Qwen3-8B"},
                                   note="previous-generation control")
for paradigm in ["cot", "thinking", "claimwise", "selfconsistency"]:
    CONFIGS[f"llm-qwen3.5-9b-{paradigm}"] = c("llm", "", status="deferred",
                                              note="user: run Direct only for now; paradigms later")
CONFIGS["finesure-qwen3.5-9b"] = c("finesure", "", status="deferred", note="later mechanism extension")
CONFIGS["refchecker-mistral7b-nli"] = c("refchecker", "", status="deferred", note="later mechanism extension")
CONFIGS["gemma4-12b-direct"] = c("llm", "", status="deferred", note="dropped from first version")
CONFIGS["qafacteval"] = c("qa", "", status="deferred", note="replaced by MQAG in the main table")
