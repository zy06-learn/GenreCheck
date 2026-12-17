"""Human audit pack: 60 random summary sentences with their accepted evidence, and 30 accepted decontextualising
rewrites, as a CSV to fill in (evidence_ok: sufficient and minimal? rewrite_ok: same facts?)."""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, read_jsonl  # noqa: E402


def main():
    rng = random.Random(20261103)
    sample = {r["parent_id"]: r for r in read_jsonl(DATA / "sample.jsonl")}
    dmin = read_jsonl(DATA / "dmin.jsonl")
    sents = [(e, j) for e in dmin for j in range(len(e["evidence"]))]
    rows = []
    for e, j in rng.sample(sents, min(60, len(sents))):
        t = sample[e["parent_id"]]["targets"][j]
        ev = e["evidence"][j]
        rows.append(dict(kind="evidence", parent_id=e["parent_id"], dataset=e["dataset"], sentence=j,
                         gold=t["gold"], claim=t["text"], evidence_kind=ev["kind"],
                         evidence=" || ".join(e["dmin_text"][str(i)] for i in ev["evidence"]),
                         judge_note="", evidence_ok=""))
    log = read_jsonl(DATA / "dmin_log.jsonl")
    rew = [x for x in log if x["step"] == "gemma_equiv" and x["ok"]]
    for x in rng.sample(rew, min(30, len(rew))):
        rows.append(dict(kind="rewrite", parent_id=x["parent_id"], dataset="", sentence=x["sent"], gold="",
                         claim=x["orig"], evidence_kind="", evidence=x["new"], judge_note="", evidence_ok=""))
    path = DATA / "human_audit_pack.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
