# GenreCheck

**Does verifier efficiency transfer across source genres?**
A benchmark for the quality and cost of faithfulness verifiers across eight source genres.

> **Status (2026-12):** work in progress. The code, analysis scripts, result summaries and the two living documents
> are included. The unified data file is not yet released (see [Data and licenses](#data-and-licenses)).

---

## Overview

Faithfulness verifiers decide whether each sentence of a model-written summary or grounded answer is supported by
its source. Practitioners usually pick a verifier by its average score on a mixed benchmark and assume the choice
still holds on their own data. GenreCheck tests that assumption.

- **One task.** We convert twelve human-annotated faithfulness datasets into one sentence-level task: a
  *(source document, target sentence)* pair with a binary label, *supported* or *unsupported*.
- **Eight genres.** Sources are mapped to genres in three families (written informational, spoken interactive,
  narrative), following Biber's register framework.
- **Same conditions for every verifier.** Every verifier gets the same input, and we report its quality (AUROC,
  BAcc) and its latency under one protocol. Efficiency is decided by the quality–latency Pareto frontier, without
  a composite score.
- **Explaining the gaps.** A source-tracing annotation gives five information dimensions per target. Two sets of
  controlled edits change evidence density and evidence span while the content stays fixed.

### Research questions

| | Question | Short answer |
|---|---|---|
| **RQ1** | Does verifier efficiency transfer across genres? | No. The verifiers that are efficient on all genres are not the efficient ones in 7 of the 8 genres. |
| **RQ2** | Why does it fail to transfer? | Length and task explain part of the gaps. Lower evidence density lowers quality at fixed content. The larger part of each gap remains unexplained. |
| **RQ3** | Between which genres does it transfer? | Only in 13 of the 56 directions; never from or into papers and reports. |
| **RQ4** | Can existing verifiers be combined to be efficient on every genre? | No. Tuning the threshold per genre raises the worst genre from 64.4 to 68.0 BAcc, but no combination is efficient on all genres. |

### Key findings

1. **Efficiency does not transfer.** HHEM-2.1-Open is on the frontier in genres with short sources and far behind
   it in genres with long ones. AlignScore-large, FactCG and Qwen3.5-9B each leave the frontier in some genre.
2. **Losses concentrate in long-source genres.** Of the 80 verifier–genre pairs, 33 fall significantly below the
   all-genre value (31 remain after Benjamini–Hochberg), mostly in papers and narrative. One shared threshold errs
   in opposite directions: it is too lenient on papers and too strict on web, and the latter is driven by one
   dataset (ExpertQA).
3. **Few safe stand-ins.** A labeled genre can replace an unlabeled one only in a few directions; papers and reports
   need their own labels.
4. **Scale and wording do not fix it.** On a stratified sample, a second prompt and a larger model (Claude
   Opus 5.5) leave the Claude judge's AUROC (83.8 / 83.6 / 83.7) and its order of genres (Spearman 0.98)
   unchanged.

---

## The benchmark at a glance

**Analysis set:** 42,141 targets (6,254 unsupported) from 12 datasets. The 1,020 targets without checkable content
are excluded through an exclusion list; they are not deleted.

| Family | Genre | Source corpora | Targets | Doc len | Target len | % Unsupp. |
|---|---|---|---:|---:|---:|---:|
| Written informational | News | CNN/DailyMail, recent news, DiverseSumm news | 9,180 | 2,385 | 21.7 | 5.4 |
| | Papers | PubMed, arXiv | 2,967 | 2,938 | 21.4 | 9.4 |
| | Reports | GovReport | 2,444 | 4,641 | 23.3 | 16.0 |
| | Web | MS MARCO passages, pages cited in ExpertQA | 11,956 | 181 | 23.8 | 19.3 |
| Spoken interactive | Meetings | MeetingBank, QMSum | 4,441 | 722 | 20.6 | 22.6 |
| | Interviews | MediaSum | 4,352 | 1,025 | 19.4 | 17.1 |
| | Dialogue | DialogSum, SAMSum, MultiWOZ, FacEval | 4,714 | 159 | 14.6 | 16.0 |
| Narrative | Narrative | SQuALITY, StorySumm, TV scripts | 2,087 | 3,480 | 19.3 | 13.7 |
| **Total** | | | **42,141** | 1,419 | 21.1 | 14.8 |

Lengths are average words. All grounded-QA targets are in web; every other genre is summarization.

<details>
<summary><b>Source datasets (12)</b></summary>

| Dataset | Targets | Doc len | Target len | % Unsupp. |
|---|---:|---:|---:|---:|
| RAGTruth (test split only) | 9,198 | 439 | 20.7 | 6.5 |
| UniSumEval | 7,464 | 2,485 | 19.7 | 7.5 |
| ExpertQA | 7,450 | 143 | 25.9 | 26.4 |
| MSumBench | 5,378 | 1,598 | 20.0 | 16.2 |
| TofuEval | 4,925 | 802 | 19.6 | 19.6 |
| DiverseSumm | 2,667 | 6,718 | 24.0 | 3.3 |
| Circumstantial inference | 2,001 | 117 | 15.1 | 15.4 |
| DiaSumFact | 1,230 | 214 | 16.1 | 38.8 |
| StorySumm | 580 | 659 | 20.4 | 15.2 |
| LongSum faithfulness | 524 | 5,231 | 27.4 | 43.7 |
| ScreenEval | 424 | 3,693 | 17.7 | 25.0 |
| Zero-shot factuality | 300 | 1,655 | 24.0 | 0.7 |

</details>

### Verifiers

The pool has 19 local configurations and one API reference; RQ1 uses one configuration per method, the one with the
highest BAcc.

- **Fine-tuned checkers:** SummaC (ZS, Conv), InFusE, AlignScore (base, large), MiniCheck (RoBERTa, DeBERTa,
  Flan-T5, Bespoke-7B), FactCG, FactCC (official, chunked), HHEM (1.0, 2.1).
- **Prompted LLM judges:** the Qwen3.5 ladder (0.8B, 2B, 4B, 9B) and Claude Sonnet 5.5 as an API reference.
- **Lexical baseline:** ROUGE-L precision.

A target that fails (for example, a capacity error) gets no score and counts as a failure. Verifier inputs are never
changed.

### Metrics

- **AUROC** and **BAcc** are the main metrics. BAcc uses one threshold tuned on all genres by five-fold
  cross-validation and applied unchanged in every genre.
- **FNR** and **FPR** show the direction of errors: too strict or too lenient.
- **Latency** is the mean milliseconds per target, measured under the same conditions for all local verifiers.
- **Efficiency** is membership of the quality–latency Pareto frontier, together with the gap to the frontier.

---

## Main results (natural distribution, all genres)

| Verifier | AUROC ↑ | BAcc ↑ [95% CI] | FNR ↓ | FPR ↓ | Latency (ms) ↓ |
|---|---:|---:|---:|---:|---:|
| *Fine-tuned checkers* | | | | | |
| SummaC-Conv | 63.1 | 59.0 [57.8, 60.2] | 54.1 | **27.8** | 926 |
| InFusE | 66.9 | 62.9 [62.1, 63.8] | 45.0 | 29.1 | 3,839 |
| AlignScore-large | 74.1 | 68.3 [67.3, 69.1] | 35.0 | 28.5 | 465 |
| Bespoke-MiniCheck-7B | 78.4 | 71.9 [70.9, 72.8] | 24.0 | 32.3 | 1,132 |
| FactCG | 75.4 | 69.8 [68.8, 70.7] | 30.8 | 29.6 | 700 |
| FactCC (chunked) | 61.7 | 58.7 [57.6, 59.8] | 49.1 | 33.5 | 122 |
| HHEM-2.1-Open | 69.9 | 64.6 [63.5, 65.7] | 23.3 | 47.5 | 1,057 |
| *Prompted LLM judges* | | | | | |
| Qwen3.5-9B | 79.8 | 73.1 [72.2, 74.0] | 23.8 | 29.9 | 1,436 |
| Claude Sonnet 5.5 (API) | **81.6** | **74.3** [73.4, 75.3] | **22.1** | 29.2 | – |
| *Lexical baseline* | | | | | |
| ROUGE-L | 65.7 | 61.9 [60.8, 63.1] | 29.0 | 47.1 | **22** |

The next table gives, for each genre, the mean AUROC and BAcc over the ten verifiers, the median FNR and FPR under
the shared threshold, and **Drops**: the number of verifiers whose AUROC or BAcc in the genre is significantly
below their value on all genres.

| Genre | AUROC | BAcc | FNR | FPR | Drops |
|---|---:|---:|---:|---:|---:|
| All genres | 71.6 | 66.5 | 29.9 | 29.8 | – |
| News | 71.8 | 66.0 | 17.0 | 42.9 | 1 |
| Papers | 66.4 | 58.5 | 12.1 | 71.2 | 8 |
| Reports | 72.9 | 65.8 | 9.5 | 48.1 | 2 |
| Web | 71.1 | 64.6 | 54.4 | 14.8 | 5 |
| Meetings | 70.8 | 65.9 | 19.9 | 36.7 | 2 |
| Interviews | 69.4 | 64.5 | 17.5 | 46.1 | 2 |
| Dialogue | 70.4 | 64.9 | 17.5 | 37.2 | 5 |
| Narrative | 64.7 | 60.6 | 35.2 | 31.1 | 8 |

Results by genre, by dataset, at equal length, and for every analysis are in the
[results document](docs/Benchmark_Results/Benchmark_Results_EN.pdf).

### Robustness checks

- **Without ExpertQA.** The whole pipeline is refit, including the choice of configurations. Papers and narrative
  keep their losses; web becomes easier than all genres.
- **Multiple comparisons.** Bootstrap *p*-values with Benjamini–Hochberg at a 5% false discovery rate.
- **Source tracing.** We check planted control items, compare with a second run by a stronger model on
  ScreenEval and on 100 targets per genre, let Opus 5.5 judge blind the units on which the runs disagree, and test
  convergent validity against the human label. Genre profiles of evidence share and lexical coverage are the same
  for both tracing models; span is not.
- **Context dependence (I2).** Re-annotated by the same model and by Opus 5.5.
- **Judge prompt and model.** The Claude judge is rerun with a second prompt and with Opus 5.5 on a stratified sample.
- **Latency repeatability.** Two repeated timing runs on a stratified sample reproduce the latency order of the
  verifiers in every genre and the frontier in seven genres and on all genres. In reports, Bespoke-MiniCheck-7B and
  Qwen3.5-9B tie in latency. A second Qwen prompt leaves AUROC unchanged (81.0 / 81.0).
- **Training-data overlap.** HHEM-2.1-Open was trained with the RAGTruth train split; only the RAGTruth test split
  is used here.

---

## Repository layout

```
docs/
  Benchmark_Construction/   living method document (EN/ZH, LaTeX + PDF)
  Benchmark_Results/        living results document (EN/ZH, LaTeX + PDF, figures)
server_code/                experiment code
  src/svb/                  runner, evaluation, verifier wrappers (methods/), configurations (configs.py)
  scripts/                  analysis scripts (RQ1–RQ4, RQ2 controlled builds, robustness)
  configs/  tests/
scripts/                    local analysis and document-editing scripts (scripts/rq2_20261213/: robustness)
server_mirror/              result summaries (CSV/JSON); no source text
```

## Reproducing

**Environment.** We use Python 3.12, PyTorch 2.11 (CUDA 13.0), Transformers 5.7, NumPy, pandas, scikit-learn,
NLTK and the Anthropic SDK 1.17, on one NVIDIA GB10. The main environment is built by
`server_code/scripts/setup_env_main.sh`; auxiliary methods have their own environment scripts (for example,
`setup_env_fenice.sh`).

**Run a verifier.** Each genre and length bin is one timed batch; outputs go to `cost.jsonl` and `scores.jsonl`.

```bash
cd server_code
PYTHONPATH=src python -m svb.run --config alignscore-large --input <targets.jsonl> --out <out_dir> --smoke   # smoke test
PYTHONPATH=src python -m svb.run --config alignscore-large --input <targets.jsonl> --out <out_dir>
```

Configuration names are defined in `server_code/src/svb/configs.py`. API judges read `ANTHROPIC_API_KEY` from the
environment, and every run has a USD spending cap.

**Analyses.**

- RQ1: `scripts/analyze_rq1_v17_20261211.py`
- RQ2: `scripts/rq2_dimensions_20261204.py` and the `scripts/rq2_build_*` builds
- RQ3: `scripts/analyze_rq3_20261213b.py`
- RQ4: `scripts/analyze_rq4_20261213.py`
- Robustness: `scripts/tracing_*`, `scripts/claude_sample_20261213.py`, `scripts/i2_agreement_20261213.py`,
  `scripts/analyze_mult_20261213.py`, `scripts/robust_analyze_20261213.py`

All of these are under `server_code/` and run from the project root. Every script writes to a new output directory
and never overwrites earlier results.

**Compute.** The verifier runs on the natural distribution took about 215 GPU hours, and the RQ2 controlled runs
about 135 GPU hours (timed batches only).

## Data and licenses

The benchmark is built only from the official releases of the twelve source datasets, and only the RAGTruth test
split is used. All datasets and verifiers are used for research evaluation only. Each dataset keeps its own license
and terms of use, as stated by its official release (checked 2026-12-15):

| Dataset | License of the release | Source corpora (license) |
|---|---|---|
| RAGTruth | MIT | CNN/DailyMail, recent news, MS MARCO (non-commercial research) |
| UniSumEval | none stated | CNN/DailyMail, PubMed, GovReport (CC BY 4.0), MediaSum (research only), MeetingBank (CC BY-NC-SA 4.0), DialogSum (CC BY-NC-SA 4.0), MultiWOZ (MIT), SQuALITY (Project Gutenberg; summaries CC BY 4.0) |
| ExpertQA | MIT | web pages cited in the answers |
| MSumBench | none stated | CNN/DailyMail, PubMed, GovReport, MultiWOZ, MeetingBank, MediaSum |
| TofuEval | MIT-0 | MediaSum, MeetingBank (documents not in the release) |
| DiverseSumm (release of Wan et al., 2025) | Apache-2.0 | news articles |
| Circumstantial inference | none stated | SAMSum (CC BY-NC-ND 4.0), DialogSum, FacEval (MIT) |
| DiaSumFact | MIT | SAMSum, QMSum (MIT) |
| StorySumm | MIT | short stories |
| LongSum faithfulness | none stated | arXiv, GovReport |
| ScreenEval | MIT | SummScreen TV transcripts |
| Zero-shot factuality (collection of Oh et al., 2025) | none stated; collection MIT | PubMed |

Because five releases state no license, several source corpora allow only research or non-commercial use, and
copyright in news articles, papers, TV transcripts and web pages remains with their owners, this repository does not
redistribute source documents or original labels; downloaded datasets and third-party papers are git-ignored. The
planned release contains only the added annotations (target segmentation, source tracing, context-dependence labels
and the controlled edit sets), keyed to the original identifiers, with scripts that rebuild the targets from the
official releases. Content of a release without a license will be shared only with its authors' permission. The verifiers
are used for inference only and under their licenses; Bespoke-MiniCheck-7B is licensed for non-commercial use
(CC BY-NC 4.0).

The license for the code in this repository is to be decided before the public release.

## Documents

- Benchmark Construction: [EN](docs/Benchmark_Construction/Benchmark_Construction_EN.pdf) · [ZH](docs/Benchmark_Construction/Benchmark_Construction_ZH.pdf)
- Benchmark Results: [EN](docs/Benchmark_Results/Benchmark_Results_EN.pdf) · [ZH](docs/Benchmark_Results/Benchmark_Results_ZH.pdf)

## Citation

```bibtex
@misc{genrecheck2026,
  title  = {GenreCheck: Does Summary Verifier Efficiency Transfer Across Genres?},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```
