"""v3 (2026-12-06): same as the e1v2 pipeline, but the targets come from the quote-lenient E2 set (user decision
2026-12-06: a rewrite that changed only quotes or spaces counts as passing), and the scan cache of the e1v2 run is
reused, so only base items not scanned before cost money. Does not wait for any log; needs v5_e2all_lenient.

RQ2 E1 at the E2 scale (user rule 2026-12-06): per genre, as many E1 base items as E2 keeps (all E2 + E1 eligible
items shared first); same flow as v4: program build, ONE Sonnet 5.5 NoLiMa scan of the filler (cached scans of the
2026-12-04 build are reused), flagged filler documents replaced by program, no rescan.
Spend cap USD_CAP (default 150 in v3) for the scan.
Usage (project root, ANTHROPIC_API_KEY set): python3 scripts/rq2_build_pipeline_e1v2_20261206.py ROOT
"""
import json, os, shutil, subprocess, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
PY = "envs/main/bin/python"
E2_ITEMS = ROOT / "v5_e2all_lenient/e2d_items.jsonl"
OLD_ITEMS, OLD_CACHE = ROOT / "v4_e1/e1_items.jsonl", ROOT / "e1v2_20261206/check/cache_e1scan.jsonl"
W = ROOT / "e1v3_lenient_20261206"
W.mkdir(parents=True, exist_ok=True)


def sh(*a, env=None):
    print(">>", " ".join(map(str, a)), flush=True)
    return subprocess.run([str(x) for x in a], env=env).returncode


assert E2_ITEMS.exists() and (ROOT / "v5_e2all_lenient/e2d_summary.json").exists()

# targets = E2 kept base items per genre (any moved condition), prefer = those base ids
kept = {}
for l in open(E2_ITEMS, encoding="utf-8"):
    y = json.loads(l)
    if y["e2"]["condition"] == "d_orig":
        kept[y["e2"]["base_id"]] = y["genre"]
targets = dict(sorted(Counter(kept.values()).items()))
(W / "targets.json").write_text(json.dumps(targets, indent=1))
(W / "prefer_ids.txt").write_text("\n".join(sorted(kept)) + "\n")
print("targets", targets, flush=True)

build = ["scripts/rq2_build_e1_v2_20261206.py"]
if not (W / "r1/e1_items.jsonl").exists():
    assert sh(PY, *build, W / "r1", W / "targets.json", W / "prefer_ids.txt", OLD_ITEMS) == 0
C = W / "check"
C.mkdir(exist_ok=True)
if not (C / "cache_e1scan.jsonl").exists():
    shutil.copyfile(OLD_CACHE, C / "cache_e1scan.jsonl")
if not (C / "summary_e1scan.json").exists():
    rc = sh(PY, "scripts/rq2_llm_steps_v4_20261206.py", "e1scan", W / "r1/e1_items.jsonl", C,
            env={**os.environ, "USD_CAP": os.environ.get("USD_CAP", "150")})
    if rc == 3:
        print("PIPELINE E1V3 CAPPED", flush=True); sys.exit(3)
    assert rc == 0
# exclusions only for this build's base items
bases = {json.loads(l)["e1"]["base_id"] for l in open(W / "r1/e1_items.jsonl", encoding="utf-8")}
ex = [l for l in open(C / "exclude.jsonl") if json.loads(l)["base_id"] in bases]
(W / "exclude.jsonl").write_text("".join(ex))
if not (W / "final/e1_items.jsonl").exists():
    assert sh(PY, *build, W / "final", W / "targets.json", W / "prefer_ids.txt", OLD_ITEMS, W / "exclude.jsonl") == 0

old = {}
for l in open(OLD_ITEMS, encoding="utf-8"):
    old[json.loads(l)["id"]] = l
same = diff = 0
new_ids = []
for l in open(W / "final/e1_items.jsonl", encoding="utf-8"):
    i = json.loads(l)["id"]
    if i in old:
        same += old[i] == l; diff += old[i] != l
    else:
        new_ids.append(i)
v2 = {json.loads(l)["e1"]["base_id"] for l in open(ROOT / "e1v2_20261206/final/e1_items.jsonl", encoding="utf-8") if json.loads(l)["e1"]["level"] == "orig"}
v3 = {json.loads(l)["e1"]["base_id"] for l in open(W / "final/e1_items.jsonl", encoding="utf-8") if json.loads(l)["e1"]["level"] == "orig"}
scan = json.loads((C / "summary_e1scan.json").read_text())
summ = {"targets": targets, "build": json.loads((W / "final/e1_summary.json").read_text()),
        "scan_usd_this_run": scan.get("usd_this_run"), "bases_with_replaced_filler": len({json.loads(l)["base_id"] for l in ex}),
        "old_items_identical": same, "old_items_changed": diff, "old_items_not_in_new": len(set(old) - set(json.loads(l)["id"] for l in open(W / "final/e1_items.jsonl", encoding="utf-8"))),
        "new_items": len(new_ids), "bases_also_in_e1v2": len(v2 & v3), "bases_only_in_v3": len(v3 - v2)}
(W / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
print("PIPELINE E1V3 DONE", flush=True)
