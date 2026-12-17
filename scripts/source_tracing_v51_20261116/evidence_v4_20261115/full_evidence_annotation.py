#!/usr/bin/env python3
"""Prepare and run the six-dataset evidence annotation queue on Claude Message Batches."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from urllib.parse import urlparse

import pilot_evidence_annotation as pilot

POPULATION = """
WITH inputs AS (
    SELECT t.sample_id, t.target_text, t.native_binary_label AS native_label,
           p.source_id, p.source_cluster_id, p.question, p.topic, p.original_split,
           m.task, m.genre, m.scenario, m.release_id, s.context_scope,
           CASE WHEN t.sample_id IN (SELECT sample_id FROM deduplicated_binary_targets)
                THEN 0 ELSE 1 END AS main_priority
    FROM target_sentence t JOIN parent_output p USING(parent_id)
    JOIN dataset_metadata m USING(dataset_id) JOIN source_context s USING(source_id)
)
SELECT *, FIRST_VALUE(sample_id) OVER ranked AS annotation_id,
          MIN(native_label) OVER input_key AS label_min,
          MAX(native_label) OVER input_key AS label_max
FROM inputs
WINDOW input_key AS (PARTITION BY task,source_id,question,topic,target_text),
       ranked AS (input_key ORDER BY main_priority, native_label IS NULL,
          CASE WHEN original_split IN ('test','rand_test') THEN 0
               WHEN original_split IN ('dev','validation') THEN 1
               WHEN original_split='train' THEN 2 ELSE 3 END, sample_id)
ORDER BY source_id, sample_id
"""
PLAN_SCHEMA = """
CREATE TABLE sources (source_id TEXT PRIMARY KEY, units_json TEXT NOT NULL);
CREATE TABLE items (sample_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                    release_id TEXT NOT NULL, item_json TEXT NOT NULL);
CREATE INDEX items_by_source ON items(source_id);
CREATE TABLE target_map (sample_id TEXT PRIMARY KEY, annotation_id TEXT NOT NULL,
                         release_id TEXT NOT NULL, native_label INTEGER, original_split TEXT);
"""
RUN_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL, phase TEXT NOT NULL,
    model TEXT NOT NULL, params TEXT NOT NULL, status TEXT NOT NULL,
    batch_id TEXT, reserve REAL, charged REAL, response TEXT, usage TEXT,
    attempts INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS waiting ON requests(status, batch_id, request_id);
CREATE TABLE IF NOT EXISTS batches (
    local_id TEXT PRIMARY KEY, remote_id TEXT, status TEXT NOT NULL, count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS annotations (sample_id TEXT PRIMARY KEY, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
SHARD_REQUESTS = 2000
SHARD_BYTES = 35 * 1024 * 1024
MAX_INFLIGHT = 16
COUNT_THREADS = 6
POLL_SECONDS = 45


def read_only(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def file_hash(path):
    with path.open("rb") as handle:
        return sha256_stream(handle)


def sha256_stream(handle):
    h = sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def log(event, **fields):
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(timestamp, event, pilot.encode(fields), flush=True)


def blind_ids(rows):
    """A fixed audit sample independent of retrieval results."""
    strata = defaultdict(list)
    for row in rows:
        if row["sample_id"] == row["annotation_id"]:
            label = "conflict" if row["label_min"] != row["label_max"] else row["label_min"]
            strata[row["release_id"], row["genre"], label].append(row)
    result = set()
    for group in strata.values():
        sources = set()
        ranked = sorted(group, key=lambda r: sha256(
            f"{pilot.SEED}/{r['sample_id']}".encode()).digest())
        for row in ranked:
            if row["source_cluster_id"] not in sources:
                result.add(row["sample_id"])
                sources.add(row["source_cluster_id"])
            if len(sources) == 3:
                break
    return result


def prepare(source_db, run_dir):
    run_dir.mkdir()
    temp = run_dir / "plan.incomplete.sqlite"
    original_hash = file_hash(source_db)
    with read_only(source_db) as base, sqlite3.connect(temp) as plan:
        base.row_factory = sqlite3.Row
        plan.executescript(PLAN_SCHEMA)
        rows = list(base.execute(POPULATION))
        blind = blind_ids(rows)
        counts = Counter()
        max_prompt_bytes = 0
        unavailable = Counter()
        source_groups = defaultdict(list)
        pilot_rows = {row["sample_id"]: row for row in json.loads(
            (run_dir.parent / "evidence_annotation_pilot_20261113_v1" / "pilot.json").read_text()
        ) if row.get("expected") is None}
        blind.update(row["sample_id"] for row in pilot_rows.values() if row["blind"])
        for row in rows:
            if row["sample_id"] == row["annotation_id"]:
                source_groups[row["source_id"]].append(dict(row))
        plan.executemany("INSERT INTO target_map VALUES (?,?,?,?,?)", (
            (r["sample_id"], r["annotation_id"], r["release_id"], r["native_label"], r["original_split"])
            for r in rows
        ))
        retriever = pilot.DenseRetriever()
        for end, (source_id, group) in enumerate(source_groups.items(), start=1):
            units = pilot.read_source(base, source_id,
                                      allow_empty=group[0]["context_scope"] == "citation_passages_only")
            plan.execute("INSERT INTO sources VALUES (?,?)", (source_id, pilot.encode(units)))
            dense = [None] * len(group)
            if units and not pilot.full_candidate_source(units):
                dense = retriever.rank_queries(
                    [pilot.retrieval_query(row) for row in group],
                    retriever.embed([unit["text"] for unit in units]),
                )
            for row, rank in zip(group, dense):
                row["blind"] = bool(units) and row["sample_id"] in blind
                conflict = row["label_min"] != row["label_max"]
                row["binary_label"] = None if conflict else row["label_min"]
                row["label_origin"] = "conflict" if conflict else (
                    "original_binary" if row["label_min"] is not None else "not_available"
                )
                row["candidates"] = pilot.candidates(base, row, units, retriever, dense_ranks=rank)
                if row["sample_id"] in pilot_rows:
                    row["candidates"] = pilot_rows[row["sample_id"]]["candidates"]
                selected = set().union(*row["candidates"].values())
                proposal = pilot.prompt(row, [u for u in units if u["id"] in selected], pilot.FIND)
                max_prompt_bytes = max(max_prompt_bytes, len(pilot.encode(proposal).encode()))
                plan.execute("INSERT INTO items VALUES (?,?,?,?)", (
                    row["sample_id"], source_id, row["release_id"], pilot.encode(row),
                ))
                counts[row["release_id"]] += 1
                if not units:
                    unavailable[row["release_id"]] += 1
                    blind.discard(row["sample_id"])
            if end % 100 == 0:
                log("prepared_sources", count=end, total=len(source_groups), items=sum(counts.values()))
        plan.commit()
        assert sum(counts.values()) == plan.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        assert not plan.execute("""
            SELECT 1 FROM target_map t LEFT JOIN items i ON t.annotation_id=i.sample_id
            WHERE i.sample_id IS NULL LIMIT 1
        """).fetchone()
        assert plan.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    if file_hash(source_db) != original_hash:
        raise ValueError("The input database changed during preparation.")
    final = run_dir / "plan.sqlite"
    temp.rename(final)
    pilot.write_new(run_dir / "plan.complete.json", {
        "input_db": str(source_db.resolve()), "input_sha256": original_hash,
        "plan_sha256": file_hash(final), "original_targets": len(rows),
        "by_release": counts, "unique_targets": sum(counts.values()), "blind_targets": len(blind),
        "max_proposal_prompt_bytes": max_prompt_bytes,
        "source_unavailable_by_release": unavailable,
        "seed": pilot.SEED, "retriever": pilot.RETRIEVER, "retriever_revision": retriever.revision,
        "prepare_script_sha256": file_hash(Path(__file__)),
        "pilot_script_sha256": file_hash(Path(pilot.__file__)),
    })
    log("plan_complete", unique_targets=sum(counts.values()), blind_targets=len(blind))


class Pending(Exception):
    """An annotation may proceed once the persisted batch response is available."""


class Replay:
    def __init__(self, db, cached):
        self.db = db
        self.cached = cached

    def call(self, sample_id, phase, model, messages, max_tokens, extra=None):
        # extra: further request parameters (v5 passes output_config with a JSON schema); part of the key.
        params = {"model": model, "messages": messages, "system": pilot.SYSTEM,
                  "max_tokens": max_tokens, **pilot.REASONING[model], **(extra or {})}
        key = sha256(pilot.encode([sample_id, phase, {
            "model": model, "system": pilot.SYSTEM, "messages": messages, **({"extra": extra} if extra else {})
        }, max_tokens]).encode()).hexdigest()
        row = self.db.execute("SELECT status,response FROM requests WHERE request_id=?", (key,)).fetchone()
        if row:
            if row[0] == "complete":
                return row[1]
            if row[0] == "error":
                raise RuntimeError(f"Unresolved batch result for request {key}. See the requests table.")
            raise Pending
        if key in self.cached:
            return self.cached[key]
        self.db.execute("INSERT INTO requests(request_id,sample_id,phase,model,params,status) VALUES (?,?,?,?,?,'queued')",
                        (key, sample_id, phase, model, pilot.encode(params)))
        raise Pending


def annotation_stage(plan, state, previous, *, reuse=False, only=None, annotate=pilot.annotate_row):
    cached = {}
    if previous is not None:
        with read_only(previous) as ledger:
            cached = dict(ledger.execute("SELECT id,response_text FROM calls WHERE status='complete'"))
    replay = Replay(state, cached)
    done = {row[0] for row in state.execute("SELECT sample_id FROM annotations")}
    if reuse:
        reused = 0
        for f in (previous.parent / "annotations").glob("*.json"):
            record = json.loads(f.read_text())
            if record["expected"] is not None:
                continue
            sid = record["sample_id"]
            item = plan.execute("SELECT item_json FROM items WHERE sample_id=?", (sid,)).fetchone()
            if item is None or sid in done:
                continue
            data = json.loads(item[0])
            if (data["blind"] and not record["blind_search_ids"]
                    or data["binary_label"] != record["binary_label"]
                    or set().union(*data["candidates"].values()) != set(record["candidate_ids"])):
                continue
            record.update(release_id=data["release_id"], context_scope=data["context_scope"],
                          label_origin=data["label_origin"], reused_pilot=True)
            state.execute("INSERT INTO annotations VALUES (?,?)", (sid, pilot.encode(record)))
            done.add(sid)
            reused += 1
        state.commit()
        log("reused_trial_annotations", count=reused)
    working_source, units = None, None
    completed = 0
    for sid, source, release, payload in plan.execute(
        "SELECT sample_id,source_id,release_id,item_json FROM items ORDER BY source_id,sample_id"
    ):
        if sid in done or (only is not None and sid not in only):
            continue
        if source != working_source:
            units = json.loads(plan.execute("SELECT units_json FROM sources WHERE source_id=?",
                                            (source,)).fetchone()[0])
            working_source = source
        row = json.loads(payload)
        row["units"] = units
        if units:
            try:
                result = annotate(replay, row)
            except Pending:
                continue
        else:
            result = {"sample_id": sid, "genre": row["genre"], "scenario": row["scenario"],
                      "binary_label": row["binary_label"], "candidate_ids": [], "blind_search_ids": [],
                      "reviewed": [], "blind_reviewed": [], "reference_status": "source_unavailable"}
        result.update(release_id=release, context_scope=row["context_scope"],
                      label_origin=row["label_origin"])
        state.execute("INSERT INTO annotations VALUES (?,?)", (sid, pilot.encode(result)))
        completed += 1
    state.commit()
    log("annotation_stage", completed=len(done)+completed, added=completed,
        queued=state.execute("SELECT COUNT(*) FROM requests WHERE status='queued'").fetchone()[0])
    return len(done)+completed


def batch_smoke_items(plan, previous):
    old = {json.loads(f.read_text())["sample_id"] for f in (previous.parent / "annotations").glob("*.json")}
    selected = {}
    for sid, payload, source in plan.execute("""
        SELECT i.sample_id, i.item_json, s.units_json FROM items i
        JOIN sources s USING(source_id) WHERE i.release_id='ragtruth' ORDER BY i.sample_id
    """):
        row = json.loads(payload)
        if row["task"] in selected or sid in old or row["blind"] or row["binary_label"] != 0:
            continue
        units = json.loads(source)
        candidate_ids = set().union(*row["candidates"].values())
        if any(unit["id"] in candidate_ids and unit["text"].strip() == row["target_text"].strip()
               for unit in units):
            selected[row["task"]] = sid
        if set(selected) == {"summary", "qa"}:
            return set(selected.values())
    for sid, payload in plan.execute("""
        SELECT sample_id,item_json FROM items WHERE release_id='ragtruth' ORDER BY sample_id
    """):
        row = json.loads(payload)
        if (row["task"] not in selected and sid not in old and not row["blind"] and row["binary_label"] == 0
                and row["candidates"].get("full_source") and len(row["target_text"].split()) >= 5):
            selected[row["task"]] = sid
            if set(selected) == {"summary", "qa"}:
                return set(selected.values())
    raise ValueError("Could not find both a summary and a QA target for the Batch smoke check.")


MAX_REQUEST_TOKENS = 60_000  # v5 reads whole sources up to the window size (was 18,000 for retrieved candidates)


def cost_for(model, count, output):
    pin, pout = pilot.PRICES[model]
    return (pin * count + pout * output) / 2_000_000


def shard_queue(db):
    shard, size = [], 0
    for key, params in db.execute("SELECT request_id,params FROM requests WHERE status='queued' ORDER BY request_id"):
        size_this = len(params.encode()) + 110
        if size_this > SHARD_BYTES:
            raise ValueError(f"Request {key} exceeds batch byte limit")
        if shard and (len(shard) == SHARD_REQUESTS or size + size_this > SHARD_BYTES):
            yield shard
            shard, size = [], 0
        shard.append({"custom_id": key, "params": json.loads(params)})
        size += size_this
    if shard:
        yield shard


def reserve_tokens(client, request):
    p = request["params"]
    usage = read_api(client.messages.count_tokens, model=p["model"], system=p["system"],
                     messages=p["messages"]).input_tokens
    upper = int(usage * 1.15) + 128
    if upper > MAX_REQUEST_TOKENS:
        raise ValueError(f"Input exceeds the allowed window for {request['custom_id']}")
    return cost_for(p["model"], upper, p["max_tokens"])


def upper_prompt_tokens(request):
    return int(len(pilot.encode(request["params"]).encode()) * 1.15) + 128


def read_api(method, *args, **kwargs):
    from anthropic import APIConnectionError, APIStatusError

    for attempt in range(4):
        try:
            return method(*args, **kwargs)
        except (APIConnectionError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            if attempt == 3 or (status is not None and status != 429 and status < 500):
                raise
            time.sleep(5 * 2 ** attempt)


def submit_batch(client, db, shard, budget):
    ids = [request["custom_id"] for request in shard]
    spent = estimated_spend(db)
    reserves = [cost_for(r["params"]["model"], upper_prompt_tokens(r), r["params"]["max_tokens"])
                for r in shard]
    # For this text-only payload the UTF-8 byte count is conservative. Count exact model
    # tokens near the spend limit so a conservative reservation does not strand work.
    if spent + sum(reserves) > budget or any(upper_prompt_tokens(r) > MAX_REQUEST_TOKENS for r in shard):
        with ThreadPoolExecutor(max_workers=COUNT_THREADS) as pool:
            reserves = list(pool.map(lambda request: reserve_tokens(client, request), shard))
    # Complete a smaller final shard if there is room for only part of the queue.
    total, count = spent, 0
    for reserve in reserves:
        if total + reserve > budget:
            break
        total += reserve
        count += 1
    if not count:
        return False
    ids, reserves, shard = ids[:count], reserves[:count], shard[:count]
    attempt = db.execute("SELECT COUNT(*)+1 FROM batches").fetchone()[0]
    local_id = f"batch-{attempt:05d}"
    with db:
        db.execute("INSERT INTO batches VALUES (?,NULL,'submitting',?)", (local_id, count))
        db.executemany("""
            UPDATE requests SET status='submitting',batch_id=?,reserve=?,attempts=attempts+1
            WHERE request_id=? AND status='queued'
        """, ((local_id, reserve, key) for key, reserve in zip(ids, reserves)))
    log("submitting", batch=local_id, count=count, accounted_upper_usd=round(total, 4))
    try:
        batch = client.messages.batches.create(requests=shard)
    except Exception as exc:
        status_code = getattr(exc, "status_code", None)
        if status_code in {400, 401, 402, 403, 404, 413, 429}:
            with db:
                db.execute("UPDATE requests SET status='queued',reserve=NULL,attempts=attempts-1 WHERE batch_id=?", (local_id,))
                db.execute("UPDATE batches SET status='rejected' WHERE local_id=?", (local_id,))
        if status_code == 429:
            log("rate_limited", batch=local_id, retry_after_seconds=POLL_SECONDS)
            time.sleep(POLL_SECONDS)
            return None
        raise
    with db:
        db.execute("UPDATE batches SET remote_id=?,status='submitted' WHERE local_id=?", (batch.id, local_id))
        db.execute("UPDATE requests SET status='submitted' WHERE batch_id=?", (local_id,))
    log("submitted", batch=local_id, remote_id=batch.id, count=count)
    return True


def estimated_spend(db):
    return db.execute("""
        SELECT COALESCE(SUM(COALESCE(charged,reserve)),0)
        FROM requests WHERE status IN ('submitting','submitted','complete')
    """).fetchone()[0]


def collect_batch(client, db, local_id, remote_id, payload):
    updates = {}
    for event in read_api(client.messages.batches.results, remote_id):
        result = event.result
        if result.type == "succeeded":
            message = result.message
            usage = message.usage.model_dump()
            cost = cost_for(message.model, usage["input_tokens"], usage["output_tokens"])
            reply = "".join(block.text for block in message.content if block.type == "text")
            updates[event.custom_id] = ("complete", cost, reply, pilot.encode(usage), message.model)
        else:
            updates[event.custom_id] = (result.type, 0.0, pilot.encode(result.model_dump(mode="json")), None, None)
    pending = dict(db.execute("SELECT request_id,attempts FROM requests WHERE batch_id=?", (local_id,)))
    if set(updates) != set(pending):
        raise RuntimeError(f"Result IDs differ from submitted IDs for {remote_id}")
    capped = db.execute("SELECT request_id,reserve,model FROM requests WHERE batch_id=?", (local_id,)).fetchall()
    by_id = {request_id: (reserve, model) for request_id, reserve, model in capped}
    over = False
    with db:
        for key, (status, charged, reply, usage, model) in updates.items():
            if status == "complete":
                over |= charged > by_id[key][0] or model != by_id[key][1]
            elif status in ("expired", "canceled") and pending[key] < 2:
                status, charged = "queued", None
            else:
                status = "error"
            db.execute("UPDATE requests SET status=?,charged=?,response=?,usage=? WHERE request_id=?",
                       (status, charged, reply, usage, key))
        db.execute("UPDATE batches SET status='ended' WHERE local_id=?", (local_id,))
    log("batch_ended", batch=local_id, remote_id=remote_id, counts=payload.request_counts.model_dump())
    if over:
        raise RuntimeError(f"Actual usage exceeded a request reservation in {remote_id}")


def run(run_dir, previous, budget, *, annotate=pilot.annotate_row, smoke_selector=batch_smoke_items,
        protocol_files=(), summarize=None, smoke_check=None):
    import anthropic

    if not 0 < budget < float("inf"):
        raise ValueError("Pass a finite, positive approved budget.")
    manifest = json.loads((run_dir / "plan.complete.json").read_text())
    for name, file in (
        ("plan_sha256", run_dir / "plan.sqlite"),
        ("pilot_script_sha256", Path(pilot.__file__)),
        *protocol_files,
    ):
        if file_hash(file) != manifest[name]:
            raise ValueError(f"Prepared file changed: {file}")
    with (run_dir / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (run_dir / "worker.pid").write_text(f"{os.getpid()}\n")
        log("start", pid=os.getpid(), budget_usd=budget, service="Claude Message Batches")
        with read_only(run_dir / "plan.sqlite") as plan, sqlite3.connect(run_dir / "run.sqlite") as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(RUN_SCHEMA)
            contract = pilot.encode({"budget": budget, "pilot_calls": str(previous.resolve()) if previous else None,
                                     "pilot_hash": file_hash(previous) if previous else None,
                                     "run_script_sha256": file_hash(Path(__file__))})
            stored = db.execute("SELECT value FROM settings WHERE key='contract'").fetchone()
            if stored and stored[0] != contract:
                raise RuntimeError("The run contract or the referenced pilot ledger changed.")
            db.execute("INSERT OR IGNORE INTO settings VALUES ('contract',?)", (contract,))
            db.commit()
            client = anthropic.Anthropic(max_retries=0, timeout=90)
            if urlparse(str(client.base_url)).hostname != "api.anthropic.com":
                raise ValueError("The USD cap uses official Anthropic Batch pricing.")
            if db.execute("SELECT 1 FROM batches WHERE status='submitting'").fetchone():
                raise RuntimeError("Submission acknowledgement is unresolved. Inspect the Claude workspace before resuming.")
            smoke_marker = run_dir / "smoke.complete.json"
            smoke = None if smoke_marker.exists() else smoke_selector(plan, previous)
            while True:
                if db.execute("SELECT 1 FROM requests WHERE status='error' LIMIT 1").fetchone():
                    raise RuntimeError("Some batch requests failed. Inspect run.sqlite before resuming.")
                replay_safe = db.execute("SELECT 1 FROM annotations LIMIT 1").fetchone() is None
                completed = annotation_stage(plan, db, previous, reuse=replay_safe and previous is not None,
                                             only=smoke, annotate=annotate)
                if smoke is not None:
                    seen = {row[0] for row in db.execute("SELECT sample_id FROM annotations")}
                    if smoke <= seen:
                        if smoke_check is not None:
                            smoke_check(db, smoke)
                        models = {row[0] for row in db.execute(
                            "SELECT DISTINCT model FROM requests WHERE status='complete'"
                        )}
                        if models != set(pilot.PRICES):
                            raise RuntimeError("Batch smoke check did not obtain both models' responses.")
                        pilot.write_new(smoke_marker, {"sample_ids": sorted(smoke), "models": sorted(models)})
                        log("batch_smoke_complete", targets=len(smoke), models=sorted(models))
                        smoke = None
                        continue
                if completed == manifest["unique_targets"]:
                    if summarize is not None:
                        summarize(db, run_dir)
                    export_summary(db, run_dir, completed)
                    break
                while True:
                    active = db.execute("SELECT local_id,remote_id FROM batches WHERE status='submitted'").fetchall()
                    while len(active) < MAX_INFLIGHT:
                        shard = next(shard_queue(db), None)
                        if not shard:
                            break
                        submitted = submit_batch(client, db, shard, budget)
                        if submitted is None:
                            if active:
                                break
                            continue
                        if not submitted:
                            if not active:
                                raise RuntimeError("Approved budget exhausted. Completed work and queue are saved.")
                            break
                        active = db.execute("SELECT local_id,remote_id FROM batches WHERE status='submitted'").fetchall()
                    if not active:
                        break
                    for local_id, remote_id in active:
                        batch = read_api(client.messages.batches.retrieve, remote_id)
                        if batch.processing_status == "ended":
                            collect_batch(client, db, local_id, remote_id, batch)
                    if db.execute("SELECT 1 FROM batches WHERE status='submitted' LIMIT 1").fetchone():
                        time.sleep(POLL_SECONDS)


def export_summary(db, run_dir, total):
    statuses = defaultdict(Counter)
    for (payload,) in db.execute("SELECT result FROM annotations"):
        row = json.loads(payload)
        statuses[row["release_id"]][row["reference_status"]] += 1
    paid, cost = db.execute("SELECT COUNT(*), COALESCE(SUM(charged),0) FROM requests WHERE status='complete'").fetchone()
    marker = run_dir / "complete.json"
    if not marker.exists():
        report = {"unique_targets": total, "paid_requests": paid, "metered_usd": cost,
                  "status_by_release": statuses}
        temp = marker.with_suffix(".tmp")
        temp.write_text(pilot.encode(report) + "\n")
        temp.replace(marker)
    log("complete", unique_targets=total, metered_usd=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("prepare")
    plan.add_argument("source_db", type=Path)
    plan.add_argument("run_dir", type=Path)
    paid = sub.add_parser("run")
    paid.add_argument("run_dir", type=Path)
    paid.add_argument("pilot_ledger", type=Path)
    paid.add_argument("--budget-usd", required=True, type=float)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source_db, args.run_dir)
    else:
        run(args.run_dir, args.pilot_ledger, args.budget_usd)


if __name__ == "__main__":
    main()
