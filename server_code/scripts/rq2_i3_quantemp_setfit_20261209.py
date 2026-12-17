"""QuanTemp numerical-claim taxonomy classifier (2026-12-09), a replication of QuanTemp (Venktesh et al., SIGIR 2024,
Sec. 4.3) code/data_processing/setfit_taxonomy_training.py: the released categorised subset (309 claims, labels
statistical / temporal / interval / comparison) is split 80/20 then 80/20 again with random_state 42, 20 examples per
label are sampled for training, and SetFit (sentence-transformers/paraphrase-mpnet-base-v2, CosineSimilarityLoss,
20 iterations, batch 16, 1 epoch, lr 2e-5 = the SetFitTrainer defaults of the original) is trained. The original
script uses the deprecated SetFitTrainer; the same settings are passed to the current Trainer. Evaluated on the
held-out split and on the 9,935 released training claims, whose taxonomy_label field the authors produced with
this classifier. CPU only (the GPU runs the RQ2 verifier queue).

Usage: CUDA_VISIBLE_DEVICES="" envs/i3/bin/python scripts/rq2_i3_quantemp_setfit_20261209.py QUANTEMP_DATA_DIR OUT_DIR
"""
import json, sys
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import Dataset
from sentence_transformers.losses import CosineSimilarityLoss
from setfit import SetFitModel, Trainer, TrainingArguments, sample_dataset
from sklearn.model_selection import train_test_split

QD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=False)
rows = [l.rstrip("\n").rsplit("@", 1) for l in open(QD / "complex_num_facts_categorized_subset.csv", encoding="utf-8")][1:]
data = pd.DataFrame([{"claim": c, "taxonomy_labels": t.strip()} for c, t in rows if c.strip()])
train, val = train_test_split(data, test_size=0.2, random_state=42)
train, test = train_test_split(train, test_size=0.2, random_state=42)
labels = sorted(set(train.taxonomy_labels))
enc = {l: i for i, l in enumerate(labels)}
to_ds = lambda d: Dataset.from_dict({"text": list(d.claim), "label": [enc[l] for l in d.taxonomy_labels]})
train_ds = sample_dataset(to_ds(train), label_column="label", num_samples=20)
model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-mpnet-base-v2", labels=labels)
args = TrainingArguments(batch_size=16, num_epochs=1, num_iterations=20, body_learning_rate=2e-5,
                         loss=CosineSimilarityLoss, seed=42)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=to_ds(val))
trainer.train()
model.save_pretrained(str(OUT / "taxonomy_classifier"))


def acc(texts, gold):
    pred = list(model.predict(list(texts)))
    pred = [labels[p] if not isinstance(p, str) else p for p in pred]
    return sum(p == g for p, g in zip(pred, gold)) / len(gold), Counter(pred)


rep = {"labels": labels, "train_sampled": len(train_ds), "split_sizes": [len(train), len(val), len(test)]}
for name, d in (("val", val), ("test", test)):
    a, c = acc(d.claim, list(d.taxonomy_labels))
    rep[name] = {"n": len(d), "accuracy": round(a, 4)}
tr = json.load(open(QD / "train_claims_quantemp.json", encoding="utf-8"))
gold = [x["taxonomy_label"].strip() for x in tr]
a, c = acc([x["claim"] for x in tr], gold)
rep["released_train_claims"] = {"n": len(tr), "agreement_with_released_labels": round(a, 4), "pred": dict(c), "gold": dict(Counter(gold))}
(OUT / "report.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep))
