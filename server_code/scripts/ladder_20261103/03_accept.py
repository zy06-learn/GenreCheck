"""Build E_j from the judges; labels always come from the human sentence gold, judges only locate evidence.
- gold Supported: accepted if at least one judge says SUPPORTED with evidence; E_j = union of the evidence of the
  judges that said SUPPORTED (sufficiency is checked in 04).
- gold Unsupported: always accepted; E_j = union of every sentence any judge cited (contradicting, related, or the
  sentences a judge wrongly took as support, which are the closest near-misses), kind = related.
A parent is kept only if every sentence is accepted. Writes evidence.jsonl and prints judge-vs-gold agreement,
evidence Jaccard (both judges SUPPORTED on a Supported sentence) and acceptance rates per dataset."""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, read_jsonl, write_jsonl  # noqa: E402


def verdict_class(v):
    if v is None:
        return None
    return "Supported" if v["verdict"] == "SUPPORTED" else "Unsupported"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="haiku,gemma")
    args = ap.parse_args()
    judges = args.judges.split(",")
    sample = {r["parent_id"]: r for r in read_jsonl(DATA / "sample.jsonl")}
    labels = {j: {r["parent_id"]: r for r in read_jsonl(DATA / f"labels_{j}.jsonl")} for j in judges}

    agree = defaultdict(Counter)       # (dataset, judge) -> agree / total by gold
    jacc = defaultdict(list)
    kept, stats = [], defaultdict(Counter)
    for pid, r in sample.items():
        ds = r["dataset"]
        src = labels[judges[0]][pid]["source_sents"]
        ok_parent, evid = True, []
        for k, t in enumerate(r["targets"]):
            ls = [labels[j][pid]["labels"][k] for j in judges]
            for j, l in zip(judges, ls):
                agree[(ds, j)][(t["gold"], verdict_class(l) == t["gold"])] += 1
            if t["gold"] == "Supported":
                sup = [set(l["evidence"]) for l in ls if l is not None and l["verdict"] == "SUPPORTED" and l["evidence"]]
                accepted = bool(sup)
                if len(sup) == 2:
                    jacc[ds].append(len(sup[0] & sup[1]) / len(sup[0] | sup[1]))
                ev, kind = (sorted(set().union(*sup)) if sup else []), "supporting"
            else:
                cited = [set(l["evidence"]) for l in ls if l is not None]
                ev = sorted(set().union(*cited)) if cited else []
                accepted, kind = True, "related"
            if accepted:
                evid.append(dict(kind=kind, evidence=ev, per_judge={j: l for j, l in zip(judges, ls)}))
            else:
                ok_parent = False
                evid.append(None)
            stats[ds]["sent_total"] += 1
            stats[ds]["sent_accepted"] += accepted
        stats[ds]["parent_total"] += 1
        if ok_parent:
            stats[ds]["parent_kept"] += 1
            stats[ds][f"kept_{r['gold']}"] += 1
            kept.append(dict(parent_id=pid, dataset=ds, gold=r["gold"], source_sents=src, evidence=evid))

    write_jsonl(DATA / "evidence.jsonl", kept)
    print("judge verdict vs human gold (sentence level):")
    for (ds, j), c in sorted(agree.items()):
        sup = c[("Supported", True)] / max(1, c[("Supported", True)] + c[("Supported", False)])
        uns = c[("Unsupported", True)] / max(1, c[("Unsupported", True)] + c[("Unsupported", False)])
        print(f"  {ds:18s} {j:6s} Supported recall {sup:.2f}  Unsupported recall {uns:.2f}  "
              f"(n={sum(c.values())})")
    print("acceptance:")
    for ds, c in stats.items():
        print(f"  {ds:18s} sentences {c['sent_accepted']}/{c['sent_total']}  parents {c['parent_kept']}/"
              f"{c['parent_total']} (S {c['kept_Supported']} / U {c['kept_Unsupported']})  "
              f"evidence Jaccard mean {sum(jacc[ds]) / max(1, len(jacc[ds])):.2f}")


if __name__ == "__main__":
    main()
