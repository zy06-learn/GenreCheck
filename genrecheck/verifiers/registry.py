"""Every verifier configuration. All of them run on the natural data; the analysis keeps, for each method, the
configuration with the highest balanced accuracy (genrecheck/analysis/common.py). Settings are the official ones
unless a note says "adapter".
"""
P = "genrecheck.verifiers"


def config(method, cls, params=None, note=""):
    return {"method": method, "cls": f"{P}.{cls}", "params": params or {}, "note": note}


CONFIGS = {
    # Classic baselines
    "lex-rougeL-p": config("ROUGE-L", "rouge:RougeLPrecision", note="source as reference, stemming on"),
    "summac-conv-vitc": config("SummaC", "encoders:SummaCConvOfficial",
                               note="official weights; reads the first 100 source sentences"),
    "summac-zs-vitc-fullread": config("SummaC", "encoders:SummaCZSOfficial", {"max_doc_sents": 10 ** 9},
                                      note="zero-shot variant with the 100-sentence cap lifted"),
    "factcc-official": config("FactCC", "encoders:FactCC", {"mode": "official"},
                              note="one 512-token window, source truncated"),
    "factcc-chunked": config("FactCC", "encoders:FactCC", {"mode": "chunked"},
                             note="adapter: sentence-aligned source chunks, max over chunks"),
    # Specialized verifiers
    "infuse": config("InFusE", "encoders:InFusE", note="official INFUSE, reverse reasoning on"),
    "alignscore-base": config("AlignScore", "encoders:AlignScoreOfficial", {"size": "base"}, note="nli_sp mode"),
    "alignscore-large": config("AlignScore", "encoders:AlignScoreOfficial", {"size": "large"}, note="nli_sp mode"),
    "minicheck-rbta": config("MiniCheck", "minicheck:MiniCheckEncoder", {"variant": "roberta-large"}),
    "minicheck-dbta": config("MiniCheck", "minicheck:MiniCheckEncoder", {"variant": "deberta-v3-large"}),
    "minicheck-ft5": config("MiniCheck", "minicheck:MiniCheckEncoder", {"variant": "flan-t5-large"}),
    "minicheck-bespoke7b": config("MiniCheck", "minicheck:BespokePT",
                                  note="official logic re-implemented in PyTorch (the official code runs vLLM)"),
    "factcg-official": config("FactCG", "encoders:FactCG", note="550-word source chunks, max over chunks"),
    "hhem-2.1-open": config("HHEM", "encoders:HHEM21", note="official predict(); reads the source in one pass"),
    "hhem-1.0-open": config("HHEM", "encoders:HHEM10", note="cross-encoder, 512 tokens"),
    # LLM judges
    **{f"judge-qwen3.5-{size.lower()}-aggrefact": config("Qwen judge", "llm_judge:LocalJudge",
                                                         {"repo": f"Qwen/Qwen3.5-{size}"})
       for size in ("0.8B", "2B", "4B", "9B")},
    "judge-claude-sonnet-5.5-conf": config("Claude", "claude_judge:ClaudeJudge",
                                           {"model": "claude-sonnet-5-5", "max_usd": 350.0},
                                           note="quality reference; needs ANTHROPIC_API_KEY"),
    # Robustness checks, run on the stratified sample only
    "llm-qwen3.5-9b-direct": config("Qwen judge", "llm_judge:DirectJudge", {"repo": "Qwen/Qwen3.5-9B"},
                                    note="second prompt"),
    "judge-claude-sonnet-5.5-direct-conf": config("Claude", "claude_judge:ClaudeDirectJudge",
                                                  {"model": "claude-sonnet-5-5", "max_usd": 25.0},
                                                  note="second prompt"),
    "judge-claude-opus-5.5-conf": config("Claude", "claude_judge:ClaudeJudge",
                                         {"model": "claude-opus-5-5", "max_usd": 60.0}, note="stronger model"),
}
