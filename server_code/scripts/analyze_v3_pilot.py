"""Read-only summary of a v3 evidence run (pilot or full) and its comparison with v1.

Usage (project root, server): python3 scripts/analyze_v3_pilot.py RUN_DIR [--audit N]
Writes RUN_DIR/pilot_report.json and, with --audit, RUN_DIR/audit_pack.csv (never overwrites).
"""
import argparse, csv, json, math, random, sqlite3, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results/evidence_annotation_full_20261114_v1/run.sqlite"
NAT = ROOT / "data/benchmark_v1/natural_20261114.jsonl"
FULL_TARGETS = 82096

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path)
ap.add_argument("--audit", type=int, default=0)
args = ap.parse_args()
run = args.run_dir
db = sqlite3.connect(f"file:{run}/run.sqlite?mode=ro", uri=True)
plan = sqlite3.connect(f"file:{run}/plan.sqlite?mode=ro", uri=True)

nat = {}
for line in open(NAT):
    r = json.loads(line)
    nat[r["id"]] = r
items = {sid: json.loads(js) for sid, js in plan.execute("SELECT sample_id, item_json FROM items")}
units = {}
def source_units(source_id):
    if source_id not in units:
        units[source_id] = {u["id"]: u for u in json.loads(
            plan.execute("SELECT units_json FROM sources WHERE source_id=?", (source_id,)).fetchone()[0])}
    return units[source_id]
src_of = dict(plan.execute("SELECT sample_id, source_id FROM items"))

v1 = {}
if V1.exists():
    v1db = sqlite3.connect(f"file:{V1}?mode=ro", uri=True)
    for sid, res in v1db.execute("SELECT sample_id, result FROM annotations"):
        v1[sid] = json.loads(res)["reference_status"]

res = {}
for sid, payload in db.execute("SELECT sample_id, result FROM annotations"):
    res[sid] = json.loads(payload)
natural = {k: v for k, v in res.items() if v.get("control") is None}

def coarse(sid, row):
    return nat[sid]["genre"] if sid in nat else row["genre"]

# status by genre x label
table = defaultdict(Counter)
for sid, r in natural.items():
    table[(coarse(sid, r), r["binary_label"])][r["reference_status"]] += 1

# v1 vs v3 on the same supported targets
paired = Counter()
for sid, r in natural.items():
    if r["binary_label"] == 0 and sid in v1:
        paired[(v1[sid] == "confirmed", r["reference_status"] == "supported")] += 1

# raw partial verdicts that named no uncovered proposition (turned into support)
partial_raw = Counter()
for r in natural.values():
    for c in r["reviewed"]:
        for model, d in c.get("verdict_details", {}).items():
            partial_raw[(d["raw"], bool(d["uncovered"]))] += 1

# missingness: P(supported | supported label) ~ genre + log source tokens + best unit coverage
import re
TOK = re.compile(r"\w+")
def cov(target, text):
    t = Counter(TOK.findall(target.lower())); e = Counter(TOK.findall(text.lower()))
    return sum((t & e).values()) / max(sum(t.values()), 1)
feats = []
for sid, r in natural.items():
    if r["binary_label"] != 0:
        continue
    item = items[sid]
    us = source_units(src_of[sid]).values()
    best = max((cov(item["target_text"], u["text"]) for u in us), default=0)
    feats.append(dict(sid=sid, genre=coarse(sid, r), y3=int(r["reference_status"] == "supported"),
                      y1=int(v1.get(sid) == "confirmed") if sid in v1 else None,
                      logtok=math.log(max(item.get("source_tokens", 1), 1)), cov=best))

def logit(rows, ycol):
    """Tiny logistic regression by Newton steps: y ~ 1 + cov + logtok (genre-demeaned)."""
    rows = [r for r in rows if r[ycol] is not None]
    if len(rows) < 30:
        return None
    gm = defaultdict(list)
    for r in rows:
        gm[r["genre"]].append(r)
    X, Y = [], []
    for g, rs in gm.items():
        mc = sum(r["cov"] for r in rs) / len(rs); ml = sum(r["logtok"] for r in rs) / len(rs)
        for r in rs:
            X.append([1.0, r["cov"] - mc, r["logtok"] - ml]); Y.append(r[ycol])
    w = [0.0, 0.0, 0.0]
    for _ in range(25):
        g = [0.0] * 3; H = [[0.0] * 3 for _ in range(3)]
        for x, y in zip(X, Y):
            p = 1 / (1 + math.exp(-sum(a * b for a, b in zip(w, x))))
            for i in range(3):
                g[i] += (y - p) * x[i]
                for j in range(3):
                    H[i][j] += p * (1 - p) * x[i] * x[j]
        # solve H d = g (3x3)
        import copy
        A = copy.deepcopy(H); b = g[:]
        for i in range(3):
            A[i][i] += 1e-6
        for i in range(3):
            piv = A[i][i]
            for j in range(i, 3):
                A[i][j] /= piv
            b[i] /= piv
            for k in range(3):
                if k != i:
                    f = A[k][i]
                    for j in range(i, 3):
                        A[k][j] -= f * A[i][j]
                    b[k] -= f * b[i]
        w = [wi + di for wi, di in zip(w, b)]
    return {"n": len(Y), "rate": sum(Y) / len(Y), "coef_coverage": w[1], "coef_log_source_tokens": w[2]}

cost = db.execute("SELECT COALESCE(SUM(charged),0), COUNT(*) FROM requests WHERE status='complete'").fetchone()
by_model = db.execute("SELECT model, COUNT(*), COALESCE(SUM(charged),0) FROM requests WHERE status='complete' GROUP BY model").fetchall()
n_nat = len(natural)
d7 = json.loads((run / "d7.report.json").read_text()) if (run / "d7.report.json").exists() else None
report = {
    "targets": n_nat, "controls": len(res) - n_nat,
    "status_by_genre_label": {f"{g}|{l}": dict(c) for (g, l), c in sorted(table.items())},
    "supported_label_v1_confirmed_vs_v3_supported": {f"v1={a}|v3={b}": n for (a, b), n in paired.items()},
    "judge_raw_verdicts": {f"{raw}|uncovered={u}": n for (raw, u), n in partial_raw.items()},
    "missingness_v3": logit(feats, "y3"), "missingness_v1_same_items": logit(feats, "y1"),
    "cost_usd": cost[0], "requests": cost[1], "by_model": by_model,
    "cost_per_target": cost[0] / max(n_nat, 1),
    "projected_full_usd": cost[0] / max(n_nat, 1) * FULL_TARGETS,
    "d7_passed": None if d7 is None else sum(c["passed"] for c in d7["controls"]),
    "d7_total": None if d7 is None else len(d7["controls"]),
    "d7_candidate_cover": None if d7 is None else sum(bool(c["candidate_cover"]) for c in d7["controls"] if c["candidate_cover"] is not None),
}
out = run / "pilot_report.json"
if not out.exists():
    out.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

if args.audit:
    path = run / "audit_pack.csv"
    if path.exists():
        sys.exit(f"refusing to overwrite {path}")
    strata = defaultdict(list)
    for sid, r in natural.items():
        strata[(coarse(sid, r), r["binary_label"], r["reference_status"])].append(sid)
    rng = random.Random(20261114)
    per = max(1, args.audit // max(len(strata), 1))
    chosen = []
    for key in sorted(strata):
        pool = sorted(strata[key]); rng.shuffle(pool); chosen += pool[:per]
    rest = sorted(set(natural) - set(chosen)); rng.shuffle(rest)
    chosen += rest[:max(0, args.audit - len(chosen))]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "genre", "human_label", "v3_status", "v1_status", "question_or_topic", "target",
                    "evidence_units", "uncovered_propositions",
                    "AUDIT_set_sufficient(Y/N)", "AUDIT_status_correct(Y/N)", "AUDIT_label_plausible(Y/N)", "AUDIT_notes"])
        for sid in chosen:
            r = natural[sid]; item = items[sid]; us = source_units(src_of[sid])
            group = r.get("primary_set") or r.get("anchor_set")
            if group is None and r["reviewed"]:
                group = r["reviewed"][0]
            ev = []
            if group:
                for m in group["members"]:
                    u = us[m["id"]]
                    who = f'[{u["speaker"]}] ' if u.get("speaker") else ""
                    ev.append(f'{m["id"]}: {who}{u["text"]}')
            unc = ""
            if r.get("anchor_set"):
                unc = json.dumps(r["anchor_set"]["uncovered"], ensure_ascii=False)
            elif group and group.get("verdict_details"):
                unc = json.dumps({k: d["uncovered"] for k, d in group["verdict_details"].items()}, ensure_ascii=False)
            w.writerow([sid, coarse(sid, r), "unsupported" if r["binary_label"] == 1 else "supported",
                        r["reference_status"], v1.get(sid, ""), item.get("question") or item.get("topic") or "",
                        item["target_text"], "\n".join(ev), unc, "", "", "", ""])
    print(f"audit pack: {len(chosen)} rows -> {path}")
