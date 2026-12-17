"""Write docs/ASSETS_20261006_ZH.md and docs/asset_inventory_20261006.json from verified run states.

Reads the final status of the model run (v3, which re-verifies v1/v2) and the data/code run.
Notes per asset are curated text; sizes, revisions, hashes and statuses come from the runs.
"""
import json
from pathlib import Path

ROOT = Path("~/projects/summary-verification-benchmark")
MODEL_RUN = ROOT / "logs/model_assets/20261006_v3/status.json"
DATA_RUN = ROOT / "logs/data_code_assets/20261006_v2/status.json"

# First-version set decided 2026-10-06: binary gold, inputs <=32K reference tokens.
FIRST_VERSION = {"RAGTruth-Summary", "UniSumEval", "DiverseSumm–LongFormFact", "DiverSumm", "ScreenEval"}
DATASETS = [
    ("UniSumEval", "UniSumEval", ["data/repos/DISL-Lab__UniSumEval-v1.0/data/unisumeval_faithfulness.jsonl"],
     "2,025 行；有效标注 1,828（summary_success_state=success 且标签非空）；225 来源组；句级标签", "仓库无许可证文件"),
    ("RAGTruth-Summary", "RAGTruth", ["data/repos/ParticleMedia__RAGTruth/dataset/response.jsonl", "data/repos/ParticleMedia__RAGTruth/dataset/source_info.jsonl"],
     "按 source_info.task_type==Summary 过滤得 5,658 条；首版用官方 test 900 条／150 原文（train 4,758 可作开发）；labels 非空即含幻觉 span（test 204 条）；3 条 quality 异常", "MIT"),
    ("LongEval", "LongEval", ["data/repos/martiansideofthemoon__longeval-summarization/", "data/files/longeval/drive/pubmed_annotations/", "data/files/longeval/drive/squality_annotations/"],
     "120 摘要（PubMed 30 + 屏蔽 ngram 30 + SQuALITY 60）／40 原文／2,756 FINE 单元；PubMed 原文在 coarse JSON 的 original_source_doc；SQuALITY 原文在 squality_coarse/test.jsonl（HTML）；读取逻辑见 longeval/results_utils.py（含标注者过滤）", "Apache-2.0；Drive 文件无单独许可"),
    ("DiverseSumm–LongFormFact", "DiverseSumm-LongFormFact", ["data/repos/meetdavidwan__longformfact/data/metric_benchmark/diversesumm.jsonl", "data/repos/salesforce__DiverseSumm/"],
     "377 摘要／100 来源组×10 文档／2,852 句标签；faithfulness 字段是句标签均值；salesforce/DiverseSumm 为原始标注出处", "Apache-2.0"),
    ("DiverSumm", "DiverSumm", ["data/repos/HJZnlp__Infuse/DiverSumm.csv"],
     "563 摘要／124 输入组；5 子集 ChemSum 90、MultiNews 90、QMSum 90、arXiv 146、GovReport 147；整篇二值（多名标注者多数票），label 1=忠实、0=不忠实（366 条为 0）；MultiNews 原文以 ||||| 分隔；ChemSum 有 3 条参考 token >32K，不在首版范围", "MIT"),
    ("ScreenEval", "", ["data/files/screeneval/screen_eval.json"],
     "153 摘要（human／Longformer／GPT-4 各 51）／51 篇剧本对话，614 个句子；句级 agg_label（true=一致）由多名标注者聚合；任一句不一致即不忠实 82 条；原文 3.2K–7.5K 参考 token；JSON 为按列存储的 dict", "MIT"),
    ("BUMP", "BUMP", ["data/repos/dataminr-ai__BUMP/data/task1_dataset.json", "data/repos/dataminr-ai__BUMP/data/task2_dataset.json"],
     "693+196 对；198 篇不同原文（两 task 共用 95 篇）；原文随数据发布", "MIT"),
    ("SummEval", "SummEval", ["data/files/summeval/model_annotations.aligned.jsonl", "data/files/cnn_dailymail/3.0.0/test-00000-of-00001.parquet", "data/repos/Yale-LILY__SummEval/"],
     "1,600 摘要／100 原文（16 系统，含 4 个抽取式系统 400 条）；原文不随发布：按 id 中的 hash 关联 CNN/DM 3.0.0 test（本地已校验 100/100）；官方 pair_data.py 需原始 story 文件（未下载）", "MIT；CNN/DM 卡片 apache-2.0"),
]
MODELS = {
    "MiniCheck-FT5": ("Specialized", "MiniCheck 官方 max_model_len 2048"),
    "Bespoke-MiniCheck-7B": ("Specialized", "InternLM2 结构，需 trust_remote_code；官方建议 vLLM；CC-BY-NC-4.0"),
    "FactCG": ("Specialized", ""), "AlignScore-large": ("Specialized", "ckpt + roberta-large backbone"),
    "AlignScore-backbone": ("Specialized 组件", ""), "HHEM-2.1-Open": ("Specialized（框架未列入首版，v1 已有）", "仅英文"),
    "HHEM-tokenizer": ("HHEM 组件", ""),
    "SummaC-NLI-vitc": ("NLI", "SummaC-ZS/Conv 的 vitc 模型；Conv checkpoint 在 summac 仓库内（1.8KB torch zip）"),
    "FENICE-claim-extractor": ("混合流程", "CC-BY-NC-SA-4.0"), "FENICE-NLI": ("混合流程", ""), "FENICE-coreference": ("混合流程", "仅 coreference 配置使用"),
    "spaCy-en_core_web_sm": ("共用工具", ""),
    "LLM-judge-Qwen3-8B": ("LLM（原短名单）", "保留以便与原短名单衔接"),
    "LLM-Qwen3.5-2B": ("LLM scaling（可选最小端）", "Qwen3.5 为图文模型，只用文本"),
    "LLM-Qwen3.5-4B": ("LLM scaling", ""), "LLM-Qwen3.5-9B": ("LLM scaling + 流程消融", ""), "LLM-Qwen3.5-27B": ("LLM scaling", "bf16 约 56GB"),
    "LLM-Gemma-4-12B-it-optional": ("LLM 跨家族检查（可选）", "Apache-2.0，未 gated"),
    "RefChecker-claim-extractor": ("扩展：RefChecker", "论文发布的 Mistral-7B 提取器"),
    "RefChecker-NLI-checker": ("扩展：RefChecker", "NLIChecker 默认模型；也是 SummaC 的 anli 选项"),
}
CODE_LICENSE = {'SummaC': 'MIT（GitHub）；setup.py 写 Apache', 'MiniCheck': 'Apache-2.0', 'FactCG': 'MIT', 'AlignScore': 'MIT', 'QAFactEval': 'BSD-3-Clause', 'FENICE': 'GitHub NOASSERTION；setup.py 写 CC-BY-NC-SA-4.0', 'FineSurE': 'Apache-2.0', 'RefChecker': 'Apache-2.0（已归档）', 'Newsroom-coverage-density': 'GitHub NOASSERTION（自定义）'}
CODE = {
    "SummaC": ("NLI", "需要 SummaC-NLI-vitc；requirements 限制 huggingface-hub<=0.28.0"),
    "MiniCheck": ("Specialized", "FT5 + Bespoke-7B 共用；Bespoke 走 vLLM；需要 NLTK punkt 数据（未下载）"),
    "FactCG": ("Specialized", "pyproject 固定 torch==2.2.1，与现有环境不同"),
    "AlignScore": ("Specialized", "pyproject 限 torch<2；服务器已有 ~/venvs/alignscore-venv"),
    "QAFactEval": ("QA", "官方组件已下载并按 download_models.sh 布局解包到 models/external/qafacteval/models；依赖 qaeval/allennlp 旧栈，ARM+py3.12 环境风险最高"),
    "FENICE": ("混合流程", "固定 transformers~=4.38.2、spacy==3.7.4；需把 HF 模型名映射到本地 prepared 路径"),
    "FineSurE": ("扩展：LLM 流程", "源码直接用 openai.OpenAI(api_key=...)；需改 base_url 指向本机 vLLM（底座替换适配）"),
    "RefChecker": ("扩展：claim-triplet", "仓库已归档；通过 litellm/vLLM 调本地模型；AlignScoreChecker 可复用已准备的 AlignScore"),
    "Newsroom-coverage-density": ("Lexical", "coverage/density 公式参考实现；ROUGE-L 用 rouge-score 包（未安装）"),
}


def human(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n} B"


def main():
    models = json.loads(MODEL_RUN.read_text())
    data = json.loads(DATA_RUN.read_text())
    repos = {r["id"]: r for r in data["repos"]}
    files = data["files"]
    lines = ["# 服务器资产清单（2026-10-06）", "",
             f"位置：`{ROOT}`。范围：只下载并校验文件，未安装或升级环境、未加载模型、未运行任何 verifier 或实验、未调用付费 API。",
             f"模型批次状态：{models['status']}（{len(models['assets'])} 个资产，含 v1 重新校验）；数据/代码批次状态：{data['status']}（失败 {data.get('failures', 0)}）。", "",
             "## 目录", "", "| 目录 | 内容 |", "| --- | --- |",
             "| `data/repos/` | 数据集官方仓库，固定 commit |", "| `data/files/` | 非 git 数据文件（LongEval Drive 标注、SummEval GCS 标注、CNN/DM test） |",
             "| `code/methods/` | 方法官方代码，固定 commit |", "| `models/prepared/<org>__<name>/<revision>/` | HF 权重（符号链接到 `models/hub` 缓存，已逐文件 hash 校验） |",
             "| `models/external/qafacteval/` | QAFactEval 官方组件（Drive/GCS） |", "| `configs/` `scripts/` `logs/` | 清单、准备脚本、逐次运行状态 |", "",
             "## 数据集", "",
             "首版选定 5 个（2026-10-06 决定）：要求整篇二值 gold；输入范围限定在参考 token ≤32K（cl100k，对原文+query+摘要计数）。"
             "合计 3,818 条：≤2K 2,228、2–8K 1,276、8–32K 314。>32K 不在首版范围。二值化规则尚未冻结，下表只是原始标签说明。", "",
             "| 数据集 | 路径 | 版本与校验 | 内容与读取要点 | 许可 |", "| --- | --- | --- | --- | --- |"]
    inv = {"datasets": [], "models": [], "code": []}
    first = [d for d in DATASETS if d[0] in FIRST_VERSION]
    rest = [d for d in DATASETS if d[0] not in FIRST_VERSION]
    for name, rid, paths, note, lic in first + [("__REST__", "", [], "", "")] + rest:
        if name == "__REST__":
            lines += ["", "已下载、不在首版（不是整篇二值 gold，或为人工构造配对）：", "",
                      "| 数据集 | 路径 | 版本与校验 | 内容与读取要点 | 许可 |", "| --- | --- | --- | --- | --- |"]
            continue
        r = repos.get(rid)
        ver = (f"commit `{r['head'][:12]}`，审计 SHA 一致 {len(r['verified_files'])} 个文件" if r else "")
        if name == "LongEval":
            dl = [f for f in files if f["id"].startswith("LongEval-") and f["status"] == "verified"]
            ver += f"；Drive 文件 {len(dl)}/93 与本地审计 SHA 一致"
        if name == "ScreenEval":
            ok = [f for f in files if f["id"].startswith("ScreenEval-") and f["status"] == "verified"]
            ver = f"HF revision e813267513，{len(ok)}/2 个文件与锁定 SHA 一致"
        if name == "SummEval":
            ok = [f for f in files if f["id"] in ("SummEval-annotations", "CNNDM-3.0.0/test-00000-of-00001.parquet") and f["status"] == "verified"]
            ver += f"；GCS 标注与 CNN/DM parquet {len(ok)}/2 与审计 SHA 一致"
        lines.append(f"| {name} | " + "<br>".join(f"`{p}`" for p in paths) + f" | {ver} | {note} | {lic} |")
        inv["datasets"].append({"name": name, "paths": paths, "verification": ver, "note": note, "license": lic})
    lines += ["", "## 模型", "", "| 资产 | 用途 | 仓库@revision | 大小 | 状态 | 备注 |", "| --- | --- | --- | ---: | --- | --- |"]
    for a in models["assets"]:
        size = sum(f["bytes"] for f in a.get("files", []))
        use, note = MODELS.get(a["id"], ("", ""))
        lines.append(f"| {a['id']} | {use} | `{a['repo_id']}@{a['revision'][:12]}` | {human(size)} | {a['status']} | {note} |")
        inv["models"].append({"id": a["id"], "repo_id": a["repo_id"], "revision": a["revision"], "path": a.get("prepared_path"),
                              "bytes": size, "files": len(a.get("files", [])), "status": a["status"], "use": use, "note": note})
    qa = [f for f in files if f["id"].startswith("QAFactEval")]
    lines += ["", f"QAFactEval 官方组件：{sum(f['status'] == 'verified' for f in qa)}/{len(qa)} 个文件下载完成（上游未提供 hash，记录首次 SHA-256），解包："
              + "；".join(f"{e['id']} {e['status']}" for e in data["extract"]), "",
              "## 方法代码", "", "| 方法 | 家族 | 路径@commit | 许可 | 运行前需处理 |", "| --- | --- | --- | --- | --- |"]
    for rid, (fam, note) in CODE.items():
        r = repos[rid]
        lines.append(f"| {rid} | {fam} | `{r['path'].replace(str(ROOT) + '/', '')}@{r['head'][:12]}` | {CODE_LICENSE[rid]} | {note} |")
        inv["code"].append({"id": rid, "family": fam, "path": r["path"], "commit": r["head"], "license": CODE_LICENSE[rid], "note": note})
    lines += ["", "## 未完成／需要你决定", "",
              "- 环境：未新建或修改任何 venv。现有 `NLP_ilp_dpp_mmr_experiment/.venv` 有 vllm 0.20.0 / transformers 5.7.0 / torch 2.11.0；`~/venvs/alignscore-venv` 有 transformers 4.57.6。各方法依赖互相冲突（FENICE 固定 transformers 4.38、FactCG 固定 torch 2.2.1、AlignScore 限 torch<2、QAFactEval 依赖 allennlp 旧栈），需要分环境。",
              "- 加载验证：Qwen3.5（图文结构）、Gemma 4、Bespoke-7B（InternLM2 remote code）在当前 vLLM 上能否加载尚未测试。",
              "- 未下载：NLTK punkt 等语料数据、rouge-score 包、SummEval 官方 pair_data.py 所需的原始 CNN/DM story（已用 HF 3.0.0 test parquet 代替并在本地校验过对应关系）。",
              "- 框架外但在 v1 已有的 HHEM-2.1 与 Qwen3-8B 保留；Gemma-4-12B-it 为可选跨家族检查。",
              "", "## 复核命令", "", "```sh",
              f"cat {MODEL_RUN.parent}/DONE.json | head", f"cat {DATA_RUN.parent}/DONE.json | head",
              f"python3 -c \"import json;d=json.load(open('{ROOT}/data/data_code_assets_20261006.json'));print(d['status'],d['failures'])\"",
              "```", ""]
    (ROOT / "docs" / "ASSETS_20261006_ZH.md").write_text("\n".join(lines))
    (ROOT / "docs" / "asset_inventory_20261006.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2) + "\n")
    print("written", len(inv["datasets"]), len(inv["models"]), len(inv["code"]))


if __name__ == "__main__":
    main()
