"""Restore CoGenSumm sources using only already-cached CNN/DM; keep native labels."""
import json
import sys
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

root = Path(sys.argv[1])
archive = root / "raw/official/CoGenSumm/summary-correctness-v1.0.zip"
rows = []
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        if not name.endswith(".json"):
            continue
        data = json.loads(z.read(name))
        if "sentence_pairs" in name:
            for i, item in enumerate(data):
                for kind in ("correct_sent", "incorrect_sent"):
                    rows.append(dict(id=f"{name}:{i}:{kind}", source_id=item["article_id"],
                        summary=item[kind], native_label=kind, annotation_unit="sentence_pair", release_file=name))
        else:
            for aid, item in data.items():
                variants = item.items() if "val_reranking" in name else [("0", item)]
                for key, value in variants:
                    rows.append(dict(id=f"{name}:{aid}:{key}", source_id=aid,
                        summary=" ".join(value["sents"][str(i)]["text"] for i in range(len(value["sents"]))),
                        native_label=value["label"], sentence_annotations=value["sents"],
                        annotation_unit="summary", release_file=name))
project = root.parent.parent
paths = list((project / "data/files/cnn_dailymail").rglob("*.parquet"))
cache = Path("~/.cache/huggingface/hub/datasets--cnn_dailymail/snapshots")
paths += [p for p in cache.rglob("*.parquet") if any(s in str(p).lower() for s in ("test-", "validation-")) and "3.0.0" in str(p)]
wanted = {r["source_id"] for r in rows}
found = {}
for path in paths:
    for batch in pq.ParquetFile(path).iter_batches(columns=["id", "article"], batch_size=512):
        for item in batch.to_pylist():
            if item["id"] in wanted:
                found[item["id"]] = item["article"]
output = root / "views/cogensumm_native_triples.jsonl"
output.parent.mkdir(exist_ok=True)
# Resume safely: only create a missing artifact, or validate an existing one byte for byte.
content = "".join(json.dumps(dict(r, source=found.get(r["source_id"])), ensure_ascii=False) + "\n" for r in rows)
if output.exists():
    assert output.read_text() == content, "Existing reconstruction differs; preserve it for investigation"
else:
    output.write_text(content)
print(json.dumps(dict(records=len(rows), full_triples=sum(r["source_id"] in found for r in rows),
    source_ids=len(wanted), recovered_sources=len(found), missing=sorted(wanted - set(found)))))
