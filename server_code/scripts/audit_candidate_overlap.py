"""Compare candidate sources against frozen v1 without modifying either."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def whitespace(text):
    return " ".join(text.split())


def alnum(text):
    return re.sub(r"[^\w]", "", text.lower())


def shingles(text):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i+5]) for i in range(len(words)-4)}


def main():
    data_dir, candidate_path, output_path = map(Path, sys.argv[1:])
    paths = [data_dir / (s + ".jsonl") for s in ("dev", "test")]
    before = {p.name: digest(p) for p in paths}
    manifest = json.loads((data_dir / "MANIFEST.json").read_text())
    assert before == manifest["outputs_sha256"], "Frozen manifest mismatch"
    candidates = json.loads(candidate_path.read_text())
    exact, compact, index, sizes = defaultdict(list), defaultdict(list), defaultdict(set), {}
    for i, r in enumerate(candidates):
        exact[whitespace(r["source"])].append(i)
        compact[alnum(r["source"])].append(i)
        ss = shingles(r["source"])
        sizes[i] = len(ss)
        for shingle in ss:
            index[shingle].add(i)
    occurrences = defaultdict(list)
    counts = Counter()
    for path in paths:
        for line in path.open():
            r = json.loads(line)
            counts[r["split"]] += 1
            for member, source in enumerate(r["sources"]):
                occurrences[source].append(dict(split=r["split"], dataset=r["dataset"],
                                                source_group=r["source_group"], record_id=r["id"],
                                                member_index=member))
    matches = []
    for source, instances in occurrences.items():
        exact_i = set(exact.get(whitespace(source), []))
        compact_i = set(compact.get(alnum(source), []))
        shared = Counter()
        ss = shingles(source)
        for shingle in ss:
            shared.update(index.get(shingle, ()))
        for i in exact_i | compact_i | set(shared):
            n = shared[i]
            union = sizes[i] + len(ss) - n
            minimum = min(sizes[i], len(ss))
            jaccard = n / union if union else 0
            containment = n / minimum if minimum else 0
            flag = minimum >= 50 and (jaccard >= .8 or containment >= .85)
            if i in exact_i or i in compact_i or flag:
                matches.append(dict(candidate_dataset=candidates[i]["dataset"],
                                    candidate_group=candidates[i]["source_group"],
                                    whitespace_exact=i in exact_i, alnum_exact=i in compact_i,
                                    five_word_jaccard=round(jaccard, 5),
                                    five_word_overlap_coefficient=round(containment, 5),
                                    candidate_shingles=sizes[i], frozen_shingles=len(ss),
                                    instances=instances))
    after = {p.name: digest(p) for p in paths}
    assert before == after
    report = dict(candidate_file_sha256=digest(candidate_path), frozen_hashes_before=before,
                  frozen_hashes_after=after, frozen_rows=dict(counts),
                  candidate_source_groups=len(candidates), frozen_unique_member_texts=len(occurrences),
                  scope="Candidate source to v1 source members; lexical flags require human review; not a semantic no-overlap proof",
                  rule="5-word lowercased word shingles; Jaccard>=0.8 OR overlap coefficient>=0.85; smaller set>=50",
                  matches=matches)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "matches"},ensure_ascii=False))
    print(json.dumps({"matches":len(matches),"candidate_groups_flagged":len({(r['candidate_dataset'],r['candidate_group']) for r in matches})}))


if __name__ == "__main__":
    main()
