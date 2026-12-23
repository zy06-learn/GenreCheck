# Data

GenreCheck is built only from official releases. This repository holds no source text and no target text: the text is
rebuilt on your machine by `scripts/download_data.py` and `genrecheck.construction.build` (see the
[main README](../README.md#full-pipeline)). The rebuilt files are ignored by git.

## Datasets

Targets with checkable content, as used in the paper. Only the test split of RAGTruth is used.

| Dataset | Targets | Unsupported (%) | Genres | License of the release |
|---|---:|---:|---|---|
| [RAGTruth](https://github.com/ParticleMedia/RAGTruth) | 9,198 | 6.5 | news, web | MIT |
| [UniSumEval](https://github.com/DISL-Lab/UniSumEval-v1.0) | 7,464 | 7.5 | dialogue, interviews, meetings, narrative, news, papers, reports | none stated |
| [ExpertQA](https://github.com/chaitanyamalaviya/ExpertQA) | 7,450 | 26.4 | web | MIT |
| [MSumBench](https://github.com/DISL-Lab/MSumBench) | 5,378 | 16.2 | dialogue, interviews, meetings, news, papers, reports | none stated |
| [TofuEval](https://github.com/amazon-science/tofueval) | 4,925 | 19.6 | interviews, meetings | MIT-0 |
| [DiverseSumm](https://github.com/meetdavidwan/longformfact) | 2,667 | 3.3 | news | Apache-2.0 |
| [Circumstantial inference](https://github.com/sanjanaramprasad/circumstantial_inference) | 2,001 | 15.4 | dialogue | none stated |
| [DiaSumFact](https://github.com/731935354/Dia-Sum-Fact) | 1,230 | 38.8 | dialogue, meetings | MIT |
| [StorySumm](https://github.com/melaniesubbiah/storysumm) | 580 | 15.2 | narrative | MIT |
| [LongSum faithfulness](https://github.com/huankoh/How-Far-are-We-from-Robust-Long-Abstractive-Summarization) | 524 | 43.7 | papers, reports | none stated |
| [ScreenEval](https://huggingface.co/datasets/blattimer/ScreenEval) | 424 | 25.0 | narrative | MIT |
| Zero-shot factuality, in [FineSumFact](https://github.com/DISL-Lab/FineSumFact) | 300 | 0.7 | papers | none stated |
| **All** | **42,141** | **14.8** | | |

Use each dataset under its own license and the terms of its source corpora (for example MediaSum: research only;
MeetingBank and DialogSum: CC BY-NC-SA 4.0; SAMSum: CC BY-NC-ND 4.0).

## Rebuilt files, `data/benchmark/`

| File | Content |
|---|---|
| `natural.jsonl` | one target per line: `id`, `dataset`, `genre`, `task`, `generator`, `sources` (list of documents), `summary` (the target sentence), `target_span`, `faithful` (human label), `source_id`, `source_cluster_id`, `ref_tokens`, `level` (genre and length bin) |
| `outputs.jsonl` | the generated outputs that the targets come from |
| `units.jsonl` | the sentences of every source, with document, turn, speaker and position |
| `annotation.jsonl` | the facts of every target and the source sentences that state them; `source_set` is their union; `status` tells whether they were found |
| `annotation_v1.jsonl` | the first version of the annotation; `status` is `no_facts` for the 1,020 targets without checkable content, which no analysis uses |
| `padding.jsonl`, `moving.jsonl` | edited items in the format of `natural.jsonl`, with `edit.base_id` and `edit.condition` |

## Released tables, `results/tables/`

| File | One row per | Columns |
|---|---|---|
| `targets.csv.gz` | target (43,161) | metadata, lengths, `faithful`, `noncheckable`, and the score of each of the 20 configurations; an empty score is a failure |
| `batches.csv` | timed batch | configuration, genre and length level, attempted and succeeded targets, seconds |
| `dimensions.csv.gz` | target | `density`, `places`, `dispersion`, `overlap` (with the source sentences), `overlap_source` (with the whole source), `context_target`, `context_source`, `numbers` |
| `edited.csv.gz` | edited item (24,028) | base target, experiment, condition, source length, and the score and latency (ms) of the nine local verifiers |
| `annotation.jsonl.gz` | target | the source annotation with sentence ids and without text |
| `annotation_v1.jsonl.gz` | target | its first version, in the same format |

The first version of the annotation missed facts in many targets, and all targets were annotated again. The dimensions
come from the new version. Two things still rest on the first version. It sets the list of excluded targets
(`noncheckable`); the new version finds no facts in 125 further targets, which stay in the benchmark without dimensions.
It also gives the source sentences of the edited items, which cover about half of those of the new version.
`adjudication.csv` in `results/paper/robustness/annotation` describes the first version, `agreement.csv` the new one.

The ids are hashes of the position of a target in its release, so the tables join with the rebuilt files.

Rebuilding the edited items gives those of the tables with two exceptions. Prompts that occurred twice were answered
twice in the original run and are now asked once, which changes 47 of 2,447 base items of the moving edit; and the third
of the padding items with the source in the middle or at the end is drawn again.

`numbers` in `dimensions.csv.gz` is empty for targets without source sentences and for 3 targets that the parser could
not finish within 60 seconds.
