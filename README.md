# GenreCheck: Does Hallucination Verifier Efficiency Transfer Across Genres?

**Anonymous authors**, anonymous institution. Paper: under review (link added after the review).

[Quick start](#quick-start) · [Results](#results) · [Full pipeline](#full-pipeline) · [Your own verifier](#evaluate-your-own-verifier) · [Data](data/README.md) · [License](#license) · [Citation](#citation)

Hallucination verifiers check every generated sentence against its source, so they need high quality at low latency.
GenreCheck asks whether a verifier that is efficient on one genre is also efficient on another. It unifies twelve
human-labeled datasets into one sentence-level verification task and measures both quality and latency.

- **42,141 targets** with human labels (14.8% unsupported) from 12 datasets
- **8 genres**: news, papers, reports, web; meetings, interviews, dialogue; narrative
- **10 verifiers**, from ROUGE-L to LLM judges, in 20 configurations, with batch-timed latency on one GPU
- **Source annotation** of every target, five analysis dimensions, and two controlled edits of the source
- **Routers and cascades** that combine the verifiers, tested on held-out genres

## Quick start

All tables and figures of the paper come from the released tables in [`results/tables`](results/tables), which hold
scores, latencies and annotations but no text. A CPU is enough.

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12
pip install -r requirements-analysis.txt
bash scripts/run_analysis.sh                        # writes results/reproduced
```

One research question at a time:

```bash
python -m genrecheck.analysis.rq1 --out results/reproduced/rq1
```

| Paper | Command | Output |
|---|---|---|
| RQ1, verifiers on all genres and in each genre; frontiers | `genrecheck.analysis.rq1` | `quality.csv`, `frontier.csv` |
| RQ2, genre profiles, levels of the dimensions, causes of frontier changes | `genrecheck.analysis.rq2` | `profiles.csv`, `levels.csv`, `genre_levels.csv`, `frontier_causes.csv` |
| RQ2, controlled edits (padding and moving) | `genrecheck.analysis.rq2_controlled` | `values.csv`, `contrasts.csv`, `genre_gap.csv` |
| RQ3, transfer between pairs of genres | `genrecheck.analysis.rq3` | `pairs.csv`, `deployment.csv`, `dimensions.csv` |
| RQ4, routers and cascades | `genrecheck.analysis.rq4` | `summary.csv`, `curves.csv`, `oracle.csv` |
| Figures | `genrecheck.figures.frontier`, `genrecheck.figures.combination` | pdf |

RQ4 trains several hundred small models and takes the longest (about half an hour); the other analyses take
up to 20 minutes. The outputs behind the paper are in [`results/paper`](results/paper) for comparison.

## Results

Quality and latency on all genres. BAcc: balanced accuracy, the main metric. Latency: wall-clock time per target in
batches on one NVIDIA DGX Spark.

| Verifier | BAcc | AUROC | Latency (ms) |
|---|---:|---:|---:|
| Claude Sonnet 5.5 (API, quality reference) | 74.3 | 81.6 | – |
| Qwen3.5-9B | 73.1 | 79.8 | 1,436 |
| Bespoke-MiniCheck-7B | 71.9 | 78.4 | 1,132 |
| FactCG | 69.8 | 75.4 | 700 |
| AlignScore-large | 68.3 | 74.1 | 465 |
| HHEM-2.1-Open | 64.6 | 69.9 | 1,057 |
| InFusE | 62.9 | 66.9 | 3,839 |
| ROUGE-L | 61.9 | 65.7 | 22 |
| SummaC-Conv | 59.0 | 63.1 | 926 |
| FactCC | 58.7 | 61.7 | 122 |

- **Efficiency does not transfer across genres.** The BAcc–latency frontier of a genre differs from that of all genres
  in 7 of 8 genres.
- **A genre changes quality and latency of each verifier to a different degree.** The changes in quality are linked to
  information density and reasoning demand.
- **Quality carries over mainly between similar genres.** The mean BAcc change stays within 2 points for 8 of 28 pairs.
- **Combinations need labels of the genre.** A router trained on other genres is efficient on 2 of 8 genres, and on 6
  when it is trained with labels of the genre.

## Full pipeline

The steps below rebuild the benchmark from the official releases and rerun everything.

### 1. Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
export ANTHROPIC_API_KEY=...        # annotation, dimensions, edits and the Claude judge
```

`requirements.txt` also lists the attention kernels of the LLM judges, which are built against the installed torch.

### 2. Build the benchmark

```bash
python scripts/download_data.py                 # official releases, pinned versions -> data/raw
python -m genrecheck.construction.build         # one format, one genre and one label per target -> data/benchmark
```

### 3. Annotate the source and compute the dimensions

Steps that call Claude take a spending limit in USD, cache every reply and continue where they stopped. The costs in
the comments are approximate.

```bash
python -m genrecheck.annotation.trace --max-usd 60               # source sentences of every target, about $42
python -m genrecheck.dimensions.distribution --out results/dimensions/distribution.csv
python -m genrecheck.dimensions.context --max-usd 550 --out results/dimensions/context.csv      # about $450
python -m genrecheck.dimensions.numbers --out results/dimensions/numbers.csv      # Stanford CoreNLP on localhost:9000
```

The source annotation is also released without text. It replaces the first command:

```bash
gunzip -c results/tables/annotation.jsonl.gz > data/benchmark/annotation.jsonl
```

### 4. Edit the source

The released edits and the list of excluded targets come from the first version of the annotation, which missed facts in
many targets. It is released as well, so that both can be rebuilt; the dimensions and all other analyses use the
annotation of step 3.

```bash
gunzip -c results/tables/annotation_v1.jsonl.gz > data/benchmark/annotation_v1.jsonl
# source sentences gathered or spread, about $200
python -m genrecheck.edits.moving --annotation data/benchmark/annotation_v1.jsonl --max-usd 250
# sources padded to 1K, 2K, 4K and 8K tokens, about $420
python -m genrecheck.edits.padding --annotation data/benchmark/annotation_v1.jsonl --max-usd 500
```

### 5. Run the verifiers

```bash
python scripts/download_assets.py                                   # weights and official code, pinned revisions
bash scripts/run_verifiers.sh data/benchmark/natural.jsonl          # all local configurations, one GPU
bash scripts/run_verifiers.sh data/benchmark/natural.jsonl judge-claude-sonnet-5.5-conf
for edit in padding moving; do
  bash scripts/run_verifiers.sh data/benchmark/$edit.jsonl lex-rougeL-p factcc-chunked summac-conv-vitc infuse \
    alignscore-large minicheck-bespoke7b factcg-official hhem-2.1-open judge-qwen3.5-9b-aggrefact
done
```

SummaC and InFusE also need the tokenizer file written by `scripts/export_albert_tokenizer.py`. Add `--smoke` to
`python -m genrecheck.verifiers.run` to test a configuration on about 20 targets first.

### 6. Collect the tables and analyze

```bash
python -m genrecheck.analysis.tables --runs results/runs --out results/my_tables \
    --annotation data/benchmark/annotation_v1.jsonl \
    --edited data/benchmark/padding.jsonl data/benchmark/moving.jsonl
python -m genrecheck.dimensions.merge --distribution results/dimensions/distribution.csv \
    --context results/dimensions/context.csv --numbers results/dimensions/numbers.csv \
    --out results/my_tables/dimensions.csv.gz
bash scripts/run_analysis.sh results/my_tables results/my_results
```

### 7. Robustness

```bash
python -m genrecheck.robustness.sample --annotation data/benchmark/annotation_v1.jsonl \
    --out data/benchmark/sample.jsonl                                        # up to 50 targets per genre and length
python -m genrecheck.robustness.repeat --help                                # latency and scores of repeated runs
python -m genrecheck.robustness.judges --help                                # second prompt, stronger judge
python -m genrecheck.robustness.annotation --help                            # second annotator, third reader
```

## Evaluate your own verifier

1. Subclass `Verifier` in [`genrecheck/verifiers/base.py`](genrecheck/verifiers/base.py): `load()` prepares the model and
   `score(items)` returns one score per item, higher meaning better supported. An item holds `source`, `sources`
   and `summary` (the target), and never its label, dataset or genre.
2. Register it in [`genrecheck/verifiers/registry.py`](genrecheck/verifiers/registry.py) and add its display name and method
   to `NAMES` and `METHODS` in [`genrecheck/analysis/common.py`](genrecheck/analysis/common.py).
3. Run it with `scripts/run_verifiers.sh` and repeat step 6. Latency is comparable only between verifiers timed on the
   same hardware.

## Repository layout

```text
genrecheck/
  construction/   twelve releases -> one sentence-level task
  annotation/     source sentences of every target (prompts and batches)
  dimensions/     density, dispersion, abstractiveness, context dependence, numerical reasoning
  edits/          controlled edits: padding and moving
  verifiers/      all verifiers, timing and cost records
  analysis/       RQ1-RQ4
  robustness/     repeated runs, second prompts, annotation quality
  figures/        figures of the paper
scripts/          downloads and end-to-end runs
data/             description of the data and its licenses
results/tables/   released tables (no text)
results/paper/    outputs behind the paper
tests/            python -m pytest tests
```

## License

The code is released under the [MIT License](LICENSE). The datasets and the verifiers keep their own licenses, listed in
[data/README.md](data/README.md); this repository contains no text of the datasets. One file,
[`quantity_segmenter.py`](genrecheck/dimensions/quantity_segmenter.py), is adapted from QuanTemp and stays under
CC BY-NC 4.0. Bespoke-MiniCheck-7B is licensed for
non-commercial use only (CC BY-NC 4.0).

## Acknowledgements

GenreCheck builds on the human annotations of RAGTruth, UniSumEval, MSumBench, DiverseSumm, LongSum, zero-shot factuality,
ExpertQA, TofuEval, DiaSumFact, circumstantial inference, StorySumm and ScreenEval, and on the released code or models of
[SummaC](https://github.com/tingofurro/summac), [MiniCheck](https://github.com/Liyan06/MiniCheck),
[FactCG](https://github.com/derenlei/FactCG), [AlignScore](https://github.com/yuh-zha/AlignScore),
[InFusE](https://github.com/HJZnlp/Infuse), [HHEM](https://huggingface.co/vectara/hallucination_evaluation_model),
[FactCC](https://huggingface.co/manueldeprada/FactCC) and [Qwen3.5](https://huggingface.co/Qwen). The quantity segmenter
comes from [QuanTemp](https://github.com/factiverse/QuanTemp). We thank their authors. Please cite the datasets and
verifiers you use along with GenreCheck.

## Citation

```bibtex
@misc{genrecheck,
  title  = {GenreCheck: Does Hallucination Verifier Efficiency Transfer Across Genres?},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```
