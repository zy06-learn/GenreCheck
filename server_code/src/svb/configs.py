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
CONFIGS["llm-qwen3.8-27b-direct"] = c("llm", f"{M}.llm_judge:DirectJudge", {"repo": "Qwen/Qwen3.8-27B"}, main=True,
                                     note="round 2 (2026-11-22): latest open Qwen (rev 37561816), same prompt and "
                                          "protocol as the Qwen3.5 direct ladder")
CONFIGS["llm-qwen3-8b-direct"] = c("llm", f"{M}.llm_judge:DirectJudge", {"repo": "Qwen/Qwen3-8B"},
                                   note="previous-generation control")
# Unified LLM judge (2026-10-21): one prompt for every LLM, MiniCheck "GPT4-Full" (Tang et al. 2024, Table 28);
# score = share of summary sentences judged "yes".
CONFIGS["judge-qwen3.5-9b"] = c("llm", f"{M}.llm_judge:ClaimsJudgeLocal", {"repo": "Qwen/Qwen3.5-9B"}, main=True,
                                note="local, greedy, thinking off; per-answer yes/no log-odds kept in aux")
CONFIGS["judge-claude-haiku-5.5"] = c("llm", f"{M}.llm_judge:ClaimsJudgeAPI", {"model": "claude-haiku-5-5"},
                                      main=True, note="Claude API, thinking off, per-run spend cap max_usd; "
                                                      "needs ANTHROPIC_API_KEY")
# E1 (2026-10-21): same prompt, the item text is a single claim (whole-summary mode: the full summary;
# sentence mode: one target sentence), so the LLM judges see exactly the unit the other verifiers see.
CONFIGS["judge-qwen3.5-9b-whole"] = c("llm", f"{M}.llm_judge:ClaimsJudgeLocal",
                                      {"repo": "Qwen/Qwen3.5-9B", "claims": "whole"}, main=True,
                                      note="E1: item text as one claim")
CONFIGS["judge-claude-haiku-5.5-whole"] = c("llm", f"{M}.llm_judge:ClaimsJudgeAPI",
                                            {"model": "claude-haiku-5-5", "claims": "whole", "max_usd": 30.0},
                                            main=True, note="E1: item text as one claim; per-run cap $30")
CONFIGS["judge-claude-sonnet-5.5-whole"] = c("llm", f"{M}.llm_judge:ClaimsJudgeAPI",
                                             {"model": "claude-sonnet-5-5", "claims": "whole", "max_usd": 350.0},
                                             main=True, note="round 2 (2026-11-22, replaces Haiku): item text as one claim; "
                                                             "thinking off via between_tools; spend cap set at launch")
CONFIGS["judge-claude-sonnet-5.5-conf"] = c("llm", f"{M}.llm_judge_conf:ClaimsJudgeAPIConf",
                                            {"model": "claude-sonnet-5-5", "claims": "whole", "max_usd": 350.0},
                                            main=True, note="2026-11-25 (user decision): LLM-AggreFact prompt plus one line "
                                                            "asking for the probability (0-100) that the claim is consistent; "
                                                            "score = probability / 100, for AUROC; spend cap set at launch")
# 2026-11-23 (user decision): the Qwen judges use the same LLM-AggreFact prompt as the Claude reference (target as one
# claim, thinking off, greedy) and the same input (sources + target); score = yes-minus-no log-odds at the answer
# token inside the JSON reply. Replaces the llm-qwen*-direct configs in the benchmark pool.
for size in ["0.8B", "2B", "4B", "9B", "27B"]:
    CONFIGS[f"judge-qwen3.5-{size.lower()}-aggrefact"] = c(
        "llm", f"{M}.llm_judge:ClaimsJudgeLocal", {"repo": f"Qwen/Qwen3.5-{size}", "claims": "whole", "score": "logodds"},
        main=size == "9B", note="AggreFact prompt as the Claude reference; answer-token log-odds")
CONFIGS["judge-qwen3.8-27b-aggrefact"] = c(
    "llm", f"{M}.llm_judge:ClaimsJudgeLocal", {"repo": "Qwen/Qwen3.8-27B", "claims": "whole", "score": "logodds"},
    main=True, note="AggreFact prompt as the Claude reference; answer-token log-odds")
for paradigm in ["cot", "thinking", "claimwise", "selfconsistency"]:
    CONFIGS[f"llm-qwen3.5-9b-{paradigm}"] = c("llm", "", status="deferred",
                                              note="user: run Direct only for now; paradigms later")
CONFIGS["finesure-qwen3.5-9b"] = c("finesure", "", status="deferred", note="later mechanism extension")
CONFIGS["refchecker-mistral7b-nli"] = c("refchecker", "", status="deferred", note="later mechanism extension")
CONFIGS["gemma4-12b-direct"] = c("llm", "", status="deferred", note="dropped from first version")
CONFIGS["qafacteval"] = c("qa", "", status="deferred", note="replaced by MQAG in the main table")

# E2 evidence strategies (2026-10-21) around unchanged base configs; see svb/methods/evidence.py.
E2_BASES = ["minicheck-ft5", "alignscore-large", "factcg-official", "hhem-2.1-open", "summac-conv-vitc",
            "judge-qwen3.5-9b-whole", "judge-claude-haiku-5.5-whole"]
for _base in E2_BASES:
    for _k in [1, 3, 5, 10, 20]:
        CONFIGS[f"{_base}@top{_k}"] = c("evidence", f"{M}.evidence:TopKEvidence", {"base": _base, "k": _k},
                                        note="E2: BM25 top-k source sentences, original order")
    for _b in [128, 256, 512, 1024, 2048]:
        CONFIGS[f"{_base}@tok{_b}"] = c("evidence", f"{M}.evidence:TopKEvidence",
                                        {"base": _base, "budget_tokens": _b},
                                        note="E2: best BM25 sentences up to a cl100k token budget")
for _base in ["minicheck-ft5", "factcg-official"]:
    for _g in [1, 4]:
        CONFIGS[f"{_base}@exit-g{_g}"] = c("evidence", f"{M}.evidence:EarlyExitChunks",
                                           {"base": _base, "tau": 0.5, "group": _g},
                                           note="E2: chunks in BM25 order, stop once max >= tau (lossless at tau)")

# Unified evidence-unit protocol (2026-10-26, svb/methods/unified.py): pairwise bases + one config per unit.
CONFIGS["summac-zs-vitc-doc"] = c("summac", f"{M}.encoders:SummaCZSOfficial",
                                  {"backbone": "vitc", "granularity": "document"},
                                  note="vitc NLI on the whole (premise, hypothesis) pair: entail - contradict")
CONFIGS["alignscore-large-nli"] = c("alignscore", f"{M}.encoders:AlignScoreOfficial", {"size": "large", "mode": "nli"},
                                    note="one pair, no splitting: P(aligned) of the 3-way head")
U_BASES = ["summac-zs-vitc-doc", "alignscore-large-nli", "factcg-official", "minicheck-ft5", "hhem-2.1-open",
           "judge-qwen3.5-9b-whole", "judge-claude-haiku-5.5-whole"]
for _base in U_BASES:
    for _unit in ["sent", "win128", "win384", "doc"]:
        CONFIGS[f"u-{_unit}:{_base}"] = c("unified", f"{M}.unified:UnifiedEvidence", {"base": _base, "unit": _unit},
                                          note="unified protocol: same evidence units for every backbone, max over units")

# Compute-budget sweeps (2026-10-26). L: first round(frac*L) layers of the native E1 recipe (svb/methods/depth.py).
# T: unified evidence windows of T cl100k tokens, every window read (F = all); F = top-F windows by BM25 is
# derived offline from the per-unit scores. 512-token models stop at T=448 (window + claim must fit);
# MiniCheck/FactCG (2048, claim kept) at 1024; HHEM, Qwen and Haiku also 1536.
L_BASES = ["summac-conv-vitc", "alignscore-large", "factcg-official", "minicheck-ft5", "hhem-2.1-open",
           "judge-qwen3.5-9b-whole"]
for _base in L_BASES:
    for _pct in [100, 88, 75, 62, 50]:
        CONFIGS[f"L{_pct}:{_base}"] = c("depth", f"{M}.depth:LayerKeep",
                                        {"base": _base, "frac": {88: 0.875, 62: 0.625}.get(_pct, _pct / 100)},
                                        note="depth budget: first round(frac*L) layers, head unchanged")
T_GRID = {"summac-zs-vitc-doc": [128, 256, 448], "alignscore-large-nli": [128, 256, 448],
          "factcg-official": [128, 256, 448, 1024], "minicheck-ft5": [128, 256, 448, 1024],
          "hhem-2.1-open": [128, 256, 448, 1024, 1536], "judge-qwen3.5-9b-whole": [128, 256, 448, 1024, 1536],
          "judge-claude-haiku-5.5-whole": [128, 256, 448, 1024, 1536]}
for _base, _ts in T_GRID.items():
    for _t in _ts:
        CONFIGS[f"T{_t}:{_base}"] = c("unified", f"{M}.unified:UnifiedEvidence", {"base": _base, "unit": f"win{_t}"},
                                      note="window budget T; all windows read; top-F derived offline")

# Qwen depth sweep without generation (2026-10-31): the JSON-generating judge collapses to garbage as soon as layers are
# cut (L88: 100% unparsed, ~2,100 generated tokens each), so the depth budget is read from one forward pass instead:
# log P(Yes) - log P(No) of the DirectJudge prompt. L100 of this base is the full-depth reference.
for _pct in [100, 88, 75, 62, 50]:
    CONFIGS[f"L{_pct}:llm-qwen3.5-9b-direct"] = c("depth", f"{M}.depth:LayerKeep",
                                                  {"base": "llm-qwen3.5-9b-direct", "frac": {88: 0.875, 62: 0.625}.get(_pct, _pct / 100)},
                                                  note="depth budget on the single-forward Yes/No log-odds judge")
# 2026-12-13 (robustness, user approved API spend): second prompt for the Claude judge, run on the stratified sample only.
CONFIGS["judge-claude-sonnet-5.5-direct-conf"] = c("llm", f"{M}.llm_judge_direct_conf:DirectJudgeAPIConf",
                                                   {"model": "claude-sonnet-5-5", "claims": "whole", "max_usd": 25.0},
                                                   note="prompt sensitivity: DirectJudge wording + answer and probability "
                                                        "(0-100) as JSON; score = probability / 100")
CONFIGS["judge-claude-opus-5.5-conf"] = c("llm", f"{M}.llm_judge_direct_conf:ClaimsJudgeAPIConfFrontier",
                                          {"model": "claude-opus-5-5", "claims": "whole", "max_usd": 60.0},
                                          note="2026-12-13 frontier reference on the stratified sample only: same prompt "
                                               "and score as judge-claude-sonnet-5.5-conf, model Opus 5.5")
