#!/usr/bin/env python3
"""Source-sentence tracing, protocol v4 (2026-11-15).

For each target sentence: (1) split it into atomic facts without seeing the source; (2) for each fact,
locate the source units its information comes from, with the relation of each group to the fact;
(3) compose the source set S(t) by picking one group per fact so that S(t) has the fewest blocks, then
the fewest tokens. No truth judgment is made: the dataset labels already give truth values.

Prompt design follows published annotation pipelines:
- source sentences = input sentences that contribute the information of an output sentence
  (SourceSum, Suhara & Alikaniotis, EACL 2024: "contribute to summary" vs. "could be written without");
- relation types quotation / compression / inference / other(conflict) (TROVE, Zhu et al., ACL 2025);
- one listwise call with a relation description plus examples (ABCD-LINK, Basch et al., EACL 2026:
  best prompt variant); numbered units and "no relevant information" handling (LongCite, Zhang et al., 2024);
- every mention of a piece of information is listed (Ernst et al., Findings ACL 2024);
- atomic facts (FActScore, Min et al., EMNLP 2023: "Please breakdown the following sentence into
  independent facts"); claim-level sets as the union of per-subclaim evidence (WiCE, Kamoi et al., 2023).
Retrieval candidates and source units come from the frozen v3 plan (unified_evidence_annotation_v3.py,
unchanged), reused through reuse_plan_v4.py.
"""

import argparse
import itertools
import re
import json
import math
from pathlib import Path

import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot
import unified_evidence_annotation_v3 as v3

MODEL = pilot.PROPOSER
MODELS = (MODEL,)
PROTOCOL = "source-tracing-v4"
MAX_FACTS = 12
MAX_GROUP_UNITS = 8
MAX_GROUPS = 3
MAX_COMBINATIONS = 4096
CHUNK_LIMIT = 40000
SPLIT_TOKENS = 400
TRACE_TOKENS = 1500
RELATIONS = ("quotation", "compression", "inference", "conflict")
STATUSES = {"traced", "partly_traced", "untraced", "no_facts", "no_candidates", "unknown"}

SPLIT = (
    'Please break down the target sentence into independent facts. Each fact is one short, '
    'self-contained statement that can be checked on its own. Keep qualifiers, attribution (who said or '
    'did it), modality, negation, time and quantities inside the fact they belong to. Resolve pronouns '
    'with the query when it is given. Do not add or drop information. Items coordinated under one '
    'predicate ("A, B or C") stay in one fact; separate actions, events or claims become separate facts. '
    'A sentence with one piece of information yields one fact; a sentence with no checkable content '
    '(a heading, an instruction, a list number) yields none.\n'
    'Example target: "The council approved the $2 million budget on Tuesday, Mayor Lee said."\n'
    'Example answer: {"facts":["Mayor Lee said the council approved the budget.",'
    '"Mayor Lee said the budget was $2 million.","Mayor Lee said the approval was on Tuesday."]}\n'
    'Example target: "The report says estimates are incomplete, unreliable, or understated, and it '
    'recommends new guidance."\n'
    'Example answer: {"facts":["The report says estimates are incomplete, unreliable, or understated.",'
    '"The report recommends new guidance."]}\n'
    'Return {"facts":["..."]}.'
)
TRACE = (
    'You will receive a target sentence, the atomic facts it contains, and numbered source units '
    '(sentences or speaker turns). For each fact, identify its source sentences: the source units its '
    'information comes from, that is, the units a reader would use to write or to check that fact.\n'
    'Relation of a group of units to the fact: "quotation" = the fact repeats the units\' wording '
    'verbatim or almost verbatim; "compression" = the fact paraphrases, shortens or summarizes the '
    'units; "inference" = the fact follows from the units by reasoning, calculation, generalization or '
    'specification; "conflict" = the units state the same attribute of the same thing as the fact (the '
    'same number, name, date, polarity, status or speaker) but with a different value. A unit about a '
    'different attribute of the same thing is not a source of the fact.\n'
    'Rules: give the smallest group of units the fact\'s information comes from, at most eight units; '
    'put units in one group only when the fact needs them together because the information is spread '
    'over them. If one unit alone carries all of the information, it forms its own group. If the same '
    'information appears in several places (for example a restatement later in the text), give each '
    'place as a separate group, at most three groups. If no unit carries the '
    'information, give no group. A unit that only names the speaker or repeats the question is not a '
    'source unless it carries the fact\'s content. Judge by meaning, not by word overlap or topic. Units '
    'are listed in retrieval order; use the doc, turn and speaker fields for position. Copy a short '
    'verbatim quote from each unit.\n'
    'Example facts: 1 "The district issued 40 permits in total." 2 "The permits were issued in 2021." '
    'Example units: c1 "The district issued 25 residential permits." c2 "It also issued 15 commercial '
    'permits." c3 "Permit fees rose in 2022."\n'
    'Example answer: {"facts":[{"fact":1,"groups":[{"relation":"inference","members":[{"id":"c1",'
    '"quote":"25 residential permits"},{"id":"c2","quote":"15 commercial permits"}]}]},'
    '{"fact":2,"groups":[]}]}\n'
    'Example facts: 1 "Jane suggested meeting at 5." Example units: c1 speaker Jane "let\'s meet at 4 30 '
    'instead of 5, ok?"\n'
    'Example answer: {"facts":[{"fact":1,"groups":[{"relation":"conflict","members":[{"id":"c1",'
    '"quote":"meet at 4 30 instead of 5"}]}]}]}\n'
    'Example facts: 1 "Audits found weak controls." Example units: c1 "Audits found weak controls in '
    'three agencies." c2 "As noted above, audits found weak controls."\n'
    'Example answer: {"facts":[{"fact":1,"groups":[{"relation":"compression","members":[{"id":"c1",'
    '"quote":"Audits found weak controls"}]},{"relation":"quotation","members":[{"id":"c2",'
    '"quote":"audits found weak controls"}]}]}]}\n'
    'Return {"facts":[{"fact":1,"groups":[{"relation":"quotation|compression|inference|conflict",'
    '"members":[{"id":"c1","quote":"..."}]}]}]} with one entry per fact, in order.'
)


def reply_object(text):
    """The JSON object of a reply; tolerates text before the object."""
    value = pilot.object_reply(text)
    if value:
        return value
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(text) if ch == "{"):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def locate(member, by_id):
    """Span of a quote in its unit, matched on its word sequence: case, whitespace and punctuation spacing
    may differ (units keep line breaks and tokenized commas). The first occurrence is used, since only the
    unit's position is annotated."""
    unit, quote = by_id[member["id"]], member["quote"]
    tokens = re.findall(r"\w+", quote) if isinstance(quote, str) else []
    if not tokens:
        raise ValueError("Empty or malformed quote")
    found = re.search(r"\W+".join(map(re.escape, tokens)), unit["text"], re.IGNORECASE)
    if found is None:
        raise ValueError("Quote not found in unit")
    start = unit.get("start", 0) + found.start()
    return {"id": unit["id"], "quote": quote, "start": start, "end": start + len(found.group())}


def parse_facts(text):
    facts = reply_object(text).get("facts")
    if not isinstance(facts, list):
        return None
    return [f.strip() for f in facts if isinstance(f, str) and f.strip()][:MAX_FACTS]


def parse_trace(text, units, n_facts):
    """Groups per fact (1-based). A malformed group is dropped and counted; valid groups are kept."""
    by_id = {u["id"]: u for u in units}
    traces, malformed = {i: [] for i in range(1, n_facts + 1)}, 0
    entries = reply_object(text).get("facts")
    if not isinstance(entries, list):
        return traces, 1, False
    for entry in entries:
        try:
            fact, groups = int(entry["fact"]), entry.get("groups", [])
            if fact not in traces or not isinstance(groups, list):
                raise ValueError("Unknown fact")
        except (ValueError, KeyError, TypeError, AttributeError):
            malformed += 1
            continue
        for group in groups[:MAX_GROUPS]:
            try:
                relation, members = group["relation"], group["members"]
                if relation not in RELATIONS or not 1 <= len(members) <= MAX_GROUP_UNITS:
                    raise ValueError("Invalid group shape")
                spans = [locate(m, by_id) for m in members]
                if len({s["id"] for s in spans}) != len(spans):
                    raise ValueError("Duplicate unit")
                traces[fact].append({"relation": relation, "members": spans})
            except (ValueError, KeyError, TypeError):
                malformed += 1
    return traces, malformed, True


def chunks(units):
    if sum(pilot.unit_size([u]) for u in units) <= CHUNK_LIMIT:
        return [units]
    return list(pilot.groups_of_units(units, limit=CHUNK_LIMIT))


def compose(traces, by_id):
    """Pick one group per traced fact: fewest blocks, then fewest tokens, then unit ids."""
    options = [groups for groups in traces.values() if groups]
    if not options:
        return []
    if math.prod(len(g) for g in options) > MAX_COMBINATIONS:
        options = [[min(g, key=lambda x: (len(x["members"]), sorted(m["id"] for m in x["members"])))]
                   for g in options]
    best = None
    for combination in itertools.product(*options):
        ids = sorted({m["id"] for group in combination for m in group["members"]})
        key = (v3.blocks([{"id": i} for i in ids], by_id), sum(by_id[i]["tokens"] for i in ids), ids)
        if best is None or key < best:
            best = key
    return sorted(best[2], key=lambda i: (by_id[i]["doc"], by_id[i]["order"]))


def annotate(client, row):
    by_id = {u["id"]: u for u in row["units"]}
    query = row["question"] or row["topic"]
    split = client.call(row["sample_id"], "v4/split", MODEL, [{"role": "user", "content": SPLIT + "\n" + pilot.encode(
        {"target": row["target_text"], "query": query})}], SPLIT_TOKENS)
    facts = parse_facts(split)
    units = v3.candidate_units(row, set())
    traces, malformed, invalid = {}, 0, facts is None
    if facts:
        traces = {i: [] for i in range(1, len(facts) + 1)}
        listed = [{"fact": i, "text": f} for i, f in enumerate(facts, 1)]
        for part, chunk in enumerate(chunks(units) if units else []):
            blinded = v3.blind_units(chunk)
            message = [{"role": "user", "content": TRACE + "\n" + pilot.encode({
                "target": row["target_text"], "query": query, "facts": listed,
                "source": [pilot.display(u) for u in blinded]})}]
            reply = client.call(row["sample_id"], f"v4/trace/{part}", MODEL, message, TRACE_TOKENS)
            found, bad, ok = parse_trace(reply, blinded, len(facts))
            malformed += bad
            invalid = invalid or not ok
            original = {b["id"]: u["id"] for b, u in zip(blinded, chunk, strict=True)}
            for fact, groups in found.items():
                for group in groups:
                    for m in group["members"]:
                        m["id"] = original[m["id"]]
                    key = sorted((m["id"], m["start"], m["end"]) for m in group["members"])
                    if all(sorted((m["id"], m["start"], m["end"]) for m in g["members"]) != key
                           for g in traces[fact]):
                        traces[fact].append(group)
    source_set = compose(traces, by_id)
    traced = sum(bool(g) for g in traces.values())
    if invalid:
        status = "unknown"
    elif not facts:
        status = "no_facts"
    elif not units:
        status = "no_candidates"
    else:
        status = "traced" if traced == len(facts) else "partly_traced" if traced else "untraced"
    return {
        "sample_id": row["sample_id"], "genre": row["genre"], "scenario": row["scenario"],
        "binary_label": row["binary_label"], "control": row.get("control"), "status": status,
        "release_id": row["release_id"], "reference_status": status,  # fields read by batch.export_summary
        "facts": [{"fact": i, "text": f, "groups": traces.get(i, [])} for i, f in enumerate(facts or [], 1)],
        "source_set": source_set, "blocks": v3.blocks([{"id": i} for i in source_set], by_id),
        "source_tokens": sum(by_id[i]["tokens"] for i in source_set),
        "document_tokens": sum(u["tokens"] for u in row["units"]),
        "n_facts": len(facts or []), "n_absent": len(facts or []) - traced,
        "diffuse": any(len(g["members"]) == MAX_GROUP_UNITS for gs in traces.values() for g in gs),
        "malformed_groups": malformed, "candidate_ids": [u["id"] for u in units],
    }


def control_matches(row):
    known = set(row["control"]["expected_ids"])
    return set(row["source_set"]) == known


def check_smoke(db, ids):
    """Mechanical gate: the model answered both steps, the replies parsed, the record is complete."""
    for sid in ids:
        row = json.loads(db.execute("SELECT result FROM annotations WHERE sample_id=?", (sid,)).fetchone()[0])
        if row["status"] not in STATUSES - {"unknown"}:
            raise RuntimeError(f"Unexpected status for smoke target {sid}: {row['status']}")
        if row["malformed_groups"]:
            raise RuntimeError(f"Smoke target {sid} had malformed groups")
        batch.log("smoke_control", sample_id=sid, matches_known_sources=control_matches(row), status=row["status"])


def summarize(db, run_dir):
    controls = []
    for (payload,) in db.execute("SELECT result FROM annotations WHERE sample_id LIKE 'd7/%' ORDER BY sample_id"):
        row = json.loads(payload)
        known = set(row["control"]["expected_ids"])
        controls.append(dict(sample_id=row["sample_id"], genre=row["genre"], expected=row["control"],
                             source_set=row["source_set"], status=row["status"],
                             candidate_cover=known <= set(row["candidate_ids"]) if known else None,
                             passed=control_matches(row)))
    marker = run_dir / "d7.report.json"
    if not marker.exists():
        pilot.write_new(marker, {"passed": sum(c["passed"] for c in controls), "total": len(controls),
                                 "controls": controls})
    export = run_dir / "target_sources.jsonl"
    if not export.exists():
        temp = export.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for (payload,) in db.execute("SELECT result FROM annotations ORDER BY sample_id"):
                row = json.loads(payload)
                if row["control"] is not None:
                    continue
                chosen = set(row["source_set"])
                for fact in row["facts"]:
                    for number, group in enumerate(fact["groups"], 1):
                        for m in group["members"]:
                            stream.write(pilot.encode({
                                "target_id": row["sample_id"], "fact": fact["fact"], "group": number,
                                "relation": group["relation"], "unit_id": m["id"],
                                "char_span": [m["start"], m["end"]], "quote": m["quote"],
                                "in_source_set": m["id"] in chosen, "status": row["status"],
                            }) + "\n")
        temp.replace(export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run"])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budget-usd", type=float, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "plan.complete.json").read_text())
    if manifest.get("protocol") != PROTOCOL or manifest["preparation_limit"] is not None:
        raise ValueError("Run v4 only on a plan made by reuse_plan_v4.py from a full (unlimited) preparation.")
    batch.run(args.run_dir, None, args.budget_usd, annotate=annotate, smoke_selector=v3.smoke_items,
              protocol_files=(
                  ("annotation_script_sha256", Path(__file__)),
                  ("prepare_script_sha256", Path(v3.__file__)),
                  ("relational_script_sha256", Path(v3.source_units.__code__.co_filename)),
                  ("input_adapter_sha256", Path(v3.read_rows.__code__.co_filename)),
              ), summarize=summarize, smoke_check=check_smoke)


if __name__ == "__main__":
    main()
