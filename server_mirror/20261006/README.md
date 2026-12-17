# Summary Verification Benchmark

创建日期：2026-09-26
状态：项目初始化；研究协议尚未冻结；未启动实验。

## 目标

建立摘要 hallucination / source-faithfulness verification 的质量与效率 benchmark。
研究不同核验方法在可比较的条件下，对同一批摘要的判断质量与完整处理成本。

## 延续此前讨论的范围

- 输入：原文与候选摘要；判断摘要是否得到原文支持。
- 使用场景：研究者完整评估同一批摘要。
- 当前目标：benchmark 论文。

以上范围来自此前讨论；数据集、方法清单、指标、硬件配置与预算仍待确认。

## 待论证的贡献

候选核心问题：达到给定核验质量时，完整评估同一批摘要需要多少时间与资源？
需要核查现有 benchmark 是否已覆盖相同的统一评测协议。
不能以“没有人研究 verifier 效率”为前提。
MiniCheck 已明确研究高效核验：
https://aclanthology.org/2024.emnlp-main.499/

## 目录

- docs/：文献证据、范围决策与评测协议。
- configs/：确认后的运行配置。
- data/：数据清单与经许可使用的数据。
- src/：评测实现。
- scripts/：运行与汇总入口。
- results/：结果与可复现记录。
- logs/：完整运行日志。

## 当前执行状态

2026-10-06：已整理数据集、方法／模型集合与拟议实验计划。
已准备 11 组模型／依赖资产、82 个文件，全部通过大小和内容 hash 校验；未安装或升级共享环境。
尚未验证模型加载，未运行 verifier、GPU 实验或付费 API；研究协议仍为草案。
任何既有项目的结果都不能自动视为本 benchmark 的结果。

- [集合与实验草案](docs/BENCHMARK_COLLECTION_AND_PLAN_ZH.md)
- [模型资产准备及恢复记录](docs/benchmark_plan_20261006/MODEL_PREPARATION_ZH.md)
- 资产映射：models/model_paths_20261006.json
- 准备日志与 DONE：logs/model_assets/20261006_v1/

本地 Qwen3-8B 与商业 GPT 类 judge 均纳入方案；API 执行预算与正式实验仍需确认。

2026-10-06（第二轮）：按 docs 中实验框架准备首版资产，只下载与校验。6 个数据集（UniSumEval、RAGTruth、LongEval、DiverseSumm–LongFormFact、BUMP、SummEval）、9 个方法代码仓库、20 个模型资产（含 Qwen3.5-2B/4B/9B/27B、Bespoke-MiniCheck-7B、Gemma-4-12B-it 可选、RefChecker 组件）及 QAFactEval 官方组件；未安装环境、未加载模型、未运行实验。清单见 [docs/ASSETS_20261006_ZH.md](docs/ASSETS_20261006_ZH.md)。

2026-10-06（第三轮）：首版数据集定为 5 个整篇二值 gold 资源——RAGTruth-Summary（test）、UniSumEval、DiverseSumm–LongFormFact、DiverSumm、ScreenEval；输入范围限定在参考 token ≤32K（共 3,818 条：≤2K 2,228、2–8K 1,276、8–32K 314）；>32K 不在首版。已补下载 DiverSumm 与 ScreenEval 并校验。LongEval、BUMP、SummEval 已下载但不在首版。二值化规则与 dev/test 划分尚未冻结。

2026-10-06（第四轮）：生成 data/benchmark_v1（整篇二值 gold，≤32K；test 3,225 条／548 原文组，dev 815 条；按原文分组、数据集×子集×长度分层 20% 做 dev；RAGTruth 用官方 test）。说明见 [data/benchmark_v1/README_ZH.md](data/benchmark_v1/README_ZH.md)。verifier 接入方案草案见 [docs/VERIFIER_PROTOCOL_DRAFT_ZH.md](docs/VERIFIER_PROTOCOL_DRAFT_ZH.md)；尚未建环境或运行 verifier。

2026-10-06（第五轮）：建成 envs/main（torch 2.11.0+cu130、transformers 5.7.0，不装 vLLM；flash-attn 2.8.3.post1、flash-linear-attention 0.5.2、causal-conv1d 1.7.0）。kernel 检查结果在 logs/env_main/kernel_check.json：Qwen3.5 快速路径已启用，0.8B 读入 16K token 用 kernel 0.83 秒，退回纯 torch 实现 2.35 秒。脚本为 scripts/setup_env_main.sh 和 scripts/check_env_main.py。尚未安装各方法自身的依赖，也未在数据上运行 verifier。
