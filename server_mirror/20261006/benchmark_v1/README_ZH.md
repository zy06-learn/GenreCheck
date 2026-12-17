# benchmark_v1：整篇二值忠实性数据（2026-10-06 冻结）

每条记录 = 原文（可多篇）+ 一条摘要 + 整篇 gold（`faithful`: true/false）。gold 全部来自原数据集的人工标注，只做粒度换算，不重新标注。

## 二值规则

| 数据集 | 原始 gold | 整篇判为不忠实的条件 |
| --- | --- | --- |
| RAGTruth-Summary | 人工标注的幻觉片段（4 类） | 至少 1 个片段（含 implicit_true） |
| UniSumEval | 每句 0/1（1=有错） | 任一句为 1；197 条生成失败无 gold 已排除 |
| DiverseSumm–LongFormFact | 每句 0/1（0=原文不支持） | 任一句为 0（不用 release 的均值字段） |
| ScreenEval | 每句 3 人多数票 agg_label | 任一句为 false |
| DiverSumm | 整篇多数票 label（1=忠实） | label=0（原生整篇标签） |

句级／片段级 gold 保留在 `unit_labels`，原始标签在 `raw_label`，只作辅助分析。

## 范围与划分

- 范围：参考 token（tiktoken 0.12.0 cl100k_base，对 `{sources, query, summary}` 紧凑 JSON 计数）≤32,768；排除 DiverSumm 3 条。
- 按原文分组（全部原文规范化文本哈希），在“数据集 × 子集 × 长度档”内用固定种子哈希取 20% 原文组做 dev；同一原文不会同时出现在 dev 与 test。
- RAGTruth 用官方 test 900 条作 test；dev 从官方 train 按同一比例分层抽取（quality=good）。RAGTruth 与 UniSumEval 的 2 篇重叠 CNN/DM 原文放在同一侧。
- 与本地数据审计索引逐条比对：3,887 条参考 token 完全一致（ScreenEval 为新增数据集，不在旧索引中）。

## 规模（条数／原文组／不忠实比例）

| 数据集 | dev | test | test ≤2K | test 2–8K | test 8–32K |
| --- | --- | --- | --- | --- | --- |
| RAGTruth-Summary | 222／37／32% | 900／150／23% | 882／147／23% | 18／3／28% | — |
| UniSumEval | 366／45／27% | 1462／180／23% | 919／111／24% | 488／65／24% | 55／10／13% |
| DiverseSumm-LongFormFact | 74／20／19% | 303／80／24% | — | 145／40／26% | 158／41／23% |
| DiverSumm | 123／26／67% | 437／97／65% | 155／46／79% | 244／43／57% | 38／11／58% |
| ScreenEval | 30／10／67% | 123／41／50% | — | 123／41／50% | — |
| ALL | 815／138／35% | 3225／548／30% | 1956／304／28% | 1018／192／35% | 251／62／26% |

dev 与 test 的不忠实比例在小数据集上有随机差异（如 ScreenEval dev 只有 10 个原文组）；RAGTruth 的 train 本身不忠实比例高于 test。

## 文件

| 文件 | 内容 |
| --- | --- |
| `dev.jsonl` / `test.jsonl` | 每行一条摘要：id、dataset、subset、record_id、sources[]、query(null)、summary、faithful、label_rule、raw_label、unit_labels、generator、source_group、ref_tokens{content,sources,summary,members}、length_bin、split |
| `stats.json` | 规则、种子、各单元格计数 |
| `MANIFEST.json` | 输入与输出文件 SHA-256、脚本 SHA、tokenizer 版本 |

输出 SHA：dev.jsonl `fa65639e12e1af10`；test.jsonl `9cb5503ede354fe9`。
生成脚本：`scripts/build_benchmark_v1.py`（需 tiktoken 0.12.0，用 `NLP_ilp_dpp_mmr_experiment/.venv` 运行，分词表在 `data/tokenizer_cache/`）。

test 只在 verifier 配置冻结后运行；阈值、提示词、运行参数只能用 dev 调。
