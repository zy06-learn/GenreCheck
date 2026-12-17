"""Score ECSP outputs on the Choi et al. 2021 test examples against the paper's six metrics.

SARI follows Xu et al. 2016 as implemented in HF evaluate's `sari` (sacrebleu 13a tokenisation, lower-cased,
1-4 grams, keep F1 + deletion precision + addition F1, averaged; reported on a 0-1 scale like the paper).
ChrF and BLEU: sacrebleu corpus scores against all references. RougeL: rouge-score F, max over references.
METEOR: nltk, multi-reference. BERTScore: bert-score with the local roberta-large (its English default),
F1, max over references. Extra packages live in envs/evalpkgs, appended to sys.path so envs/main wins.

  envs/main/bin/python scripts/eval_ecsp_choi.py results/ecsp_20261014/choi/*/
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.append("~/projects/summary-verification-benchmark/envs/evalpkgs")
import numpy as np  # noqa: E402


def ngrams(toks, n):
    return [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def sari_ngram(sgrams, cgrams, rgramslist, numref):
    rgramcounter = Counter(g for rgrams in rgramslist for g in rgrams)
    s_rep = Counter({g: c * numref for g, c in Counter(sgrams).items()})
    c_rep = Counter({g: c * numref for g, c in Counter(cgrams).items()})
    keep = s_rep & c_rep
    keep_good = keep & rgramcounter
    keep_all = s_rep & rgramcounter
    kp = sum(keep_good[g] / keep[g] for g in keep) / len(keep) if keep else 1
    kr = sum(keep_good.values()) / sum(keep_all.values()) if keep_all else 1
    keep_f = 2 * kp * kr / (kp + kr) if kp + kr > 0 else 0
    dele = s_rep - c_rep
    dele_good = dele - rgramcounter
    dp = sum(dele_good[g] / dele[g] for g in dele) / len(dele) if dele else 1
    add = set(cgrams) - set(sgrams)
    add_good = add & set(rgramcounter)
    add_all = set(rgramcounter) - set(sgrams)
    ap = len(add_good) / len(add) if add else 1
    ar = len(add_good) / len(add_all) if add_all else 1
    add_f = 2 * ap * ar / (ap + ar) if ap + ar > 0 else 0
    return keep_f, dp, add_f


def sari_sent(src, pred, refs, tok):
    s, c, rs = tok(src.lower()).split(), tok(pred.lower()).split(), [tok(r.lower()).split() for r in refs]
    parts = [sari_ngram(ngrams(s, n), ngrams(c, n), [ngrams(r, n) for r in rs], len(rs)) for n in range(1, 5)]
    return sum(sum(p[i] for p in parts) / 4 for i in range(3)) / 3


def main(dirs):
    import sacrebleu
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a
    from rouge_score import rouge_scorer
    from nltk.translate.meteor_score import meteor_score
    from bert_score import BERTScorer
    sys.path.insert(0, "~/projects/summary-verification-benchmark/src")
    from svb.common import model_dir
    tok13a = Tokenizer13a()
    rouge = rouge_scorer.RougeScorer(["rougeL"])
    scorer = BERTScorer(model_type=model_dir("FacebookAI/roberta-large"), num_layers=17, lang="en")
    rows = []
    for d in dirs:
        d = Path(d)
        samples = [json.loads(line) for line in open(d / "samples.jsonl")]
        meta = json.loads((d / "meta.json").read_text())
        preds = [s["Explicated_sentence"] for s in samples]
        refs = [s["references"] for s in samples]
        srcs = [s["sentence"] for s in samples]
        k = max(map(len, refs))
        ref_streams = [[r[i] if i < len(r) else r[0] for r in refs] for i in range(k)]
        bs = []
        for i in range(k):  # max BERTScore F1 over references
            bs.append(scorer.score(preds, ref_streams[i])[2].numpy())
        row = dict(run=d.name, llm=meta["llm"], n=len(samples),
                   SARI=float(np.mean([sari_sent(a, b, c, tok13a) for a, b, c in zip(srcs, preds, refs)])),
                   BERTScore=float(np.max(np.stack(bs), 0).mean()),
                   ChrF=sacrebleu.corpus_chrf(preds, ref_streams).score / 100,
                   RougeL=float(np.mean([max(rouge.score(r, p)["rougeL"].fmeasure for r in rs) for p, rs in zip(preds, refs)])),
                   BLEU=sacrebleu.corpus_bleu(preds, ref_streams).score / 100,
                   METEOR=float(np.mean([meteor_score([r.split() for r in rs], p.split()) for p, rs in zip(preds, refs)])),
                   changed=meta["changed"] / len(samples), with_ambiguous=meta["with_ambiguous"] / len(samples),
                   step4_unparsed=meta["step4_unparsed"], run_s=meta["run_s"], s_per_sample=meta["run_s"] / len(samples),
                   llm_stats=meta["llm_stats"])
        rows.append(row)
        print(json.dumps(row))
    out = Path(dirs[0]).parent / "choi_metrics.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
