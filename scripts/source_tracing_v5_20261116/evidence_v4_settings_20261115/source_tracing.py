"""Setting-aware source tracing using the frozen v4 models and batch runner."""
import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

BASELINE = Path(__file__).resolve().parent.parent / "evidence_v4_20261115"
sys.path.insert(0, str(BASELINE))
import source_tracing_v4 as v4

PROTOCOL = "source-tracing-v4-settings"
TASK_RULES = {
    "summary": "Resolve references only from the supplied material. Mark remaining ambiguity explicitly.",
    "topic_summary": "Use the topic to interpret relevance and ellipsis. Only source units can ground a fact.",
    "qa": (
        'Read "Yes", "No", and other short answers with their question. For "Can I return it?" / '
        '"Yes, within 30 days", do not extract a separate claim from the question. Ignore standalone '
        'source preambles. Extract the substantive claims in a sentence that begins with a preamble. '
        "Use only the supplied passage texts, even if the answer is true in the world."
    ),
    "data_to_text": "Use the named fields as premises. Mark conclusions drawn from values as inference.",
}
SOURCE_RULES = {
    "document": "A fact may combine information from distant sections; preserve the individual units.",
    "documents": "Keep repeated information in separate alternative groups, including across documents.",
    "passages": (
        "Each doc is a separate retrieved or cited passage. Combine passages only if they carry "
        "different necessary premises. The source list defines the full permitted passage scope."
    ),
    "transcript": (
        "Speaker identity and whether a turn asks, proposes or reports something are part of the fact. "
        "An interviewer turn used only to interpret an elliptical reply goes in context_units. "
        "If it supplies a premise used to establish the fact, put it in the evidence group."
    ),
    "narrative": (
        "Track character identity, chronology and scene boundaries. Stage directions are source units. "
        "An antecedent used only to identify a referent goes in context_units. A scene that establishes "
        "part of a composite event belongs in the corresponding evidence group."
    ),
    "fields": "A field name and its value form one source unit. Use only the fields needed for the fact.",
}
SPLIT = v4.SPLIT.rsplit("Return ", 1)[0] + (
    "The question, topic and output_prefix entries, when supplied, are for interpretation only. "
    "Never extract an independent fact from them or invent a referent. Keep unresolved factual "
    'references and set unresolved_context true. Return {"facts":["..."],"unresolved_context":false}.'
)
TRACE = v4.TRACE.rsplit("Return ", 1)[0] + (
    "The examples illustrate evidence groups. Additionally, for every fact return context_units: "
    "units needed only to interpret a reference, ellipsis or speaker, each with an id and quote. "
    "These may be numbered source units or entries from interpretation_context. Only numbered source "
    "units can be evidence group members. A unit that establishes a proposition or premise is "
    "evidence, even if it also clarifies the referent. If an interview reply says 'Yes, two of them' "
    "and the previous turn identifies 'permits', cite the reply for the count and record the previous "
    "turn as context if it only resolves what 'them' refers to. If no unit is needed just for "
    'interpretation, return an empty list. Return {"facts":[{"fact":1,"groups":[{"relation":'
    '"quotation|compression|inference|conflict","members":[{"id":"c1","quote":"..."}]}],'
    '"context_units":[{"id":"question","quote":"..."}]}]}, once for each fact.'
)


def interpretation_context(row):
    return [
        {"id": kind, "text": row[kind]}
        for kind in ("question", "topic", "output_prefix")
        if row.get(kind)
    ]


def split_result(response):
    obj = v4.reply_object(response)
    facts = obj.get("facts")
    unresolved = obj.get("unresolved_context")
    if (not isinstance(facts, list) or not isinstance(unresolved, bool)
            or len(facts) > v4.MAX_FACTS
            or any(not isinstance(fact, str) or not fact.strip() for fact in facts)):
        return None, False
    return [fact.strip() for fact in facts], unresolved


def trace_result(response, blinded, original_ids, contexts, n_facts):
    entries = v4.reply_object(response).get("facts")
    expected = set(range(1, n_facts + 1))
    if (not isinstance(entries, list) or len(entries) != n_facts
            or any(not isinstance(e, dict) or type(e.get("fact")) is not int
                   or not isinstance(e.get("groups"), list)
                   or len(e["groups"]) > v4.MAX_GROUPS
                   or not isinstance(e.get("context_units"), list) for e in entries)
            or {e["fact"] for e in entries} != expected):
        return {}, {}, 1, 0

    groups, bad_groups, _ = v4.parse_trace(response, blinded, n_facts)
    by_context_id = {u["id"]: u for u in [*contexts, *blinded]}
    dependencies, bad_context = {}, 0
    for entry in entries:
        fact = entry["fact"]
        dependencies[fact] = []
        for group in groups[fact]:
            for member in group["members"]:
                member["id"] = original_ids[member["id"]]
        for member in entry["context_units"]:
            try:
                dependency = v4.locate(member, by_context_id)
                scope = "source" if dependency["id"] in original_ids else "target_context"
                stable_id = original_ids.get(dependency["id"], dependency["id"])
                dependencies[fact].append({**dependency, "id": stable_id, "scope": scope})
            except (AttributeError, KeyError, TypeError, ValueError):
                bad_context += 1
    return groups, dependencies, bad_groups, bad_context


def annotate(client, row, *, prompt_mode="setting"):
    setting = row["setting"]
    contexts = interpretation_context(row)
    target = {"target": row["target_text"], "interpretation_context": contexts}
    task_rule = TASK_RULES[setting["task"]] if prompt_mode == "setting" else ""
    trace_rules = " ".join(SOURCE_RULES[kind] for kind in setting["source_forms"]) if prompt_mode == "setting" else ""
    phase = f"{PROTOCOL}/{prompt_mode}/{row['input_condition']}"

    def request(stage, prompt, payload, tokens):
        message = {"role": "user", "content": f"{prompt}\n{v4.pilot.encode(payload)}"}
        return client.call(row["sample_id"], f"{phase}/{stage}", v4.MODEL, [message], tokens)

    facts, unresolved = split_result(request("split", f"{SPLIT}\n{task_rule}", target, v4.SPLIT_TOKENS))
    units = v4.v3.candidate_units(row, set())
    by_id = {u["id"]: u for u in row["units"]}
    fact_payload = [{"fact": i, "text": text} for i, text in enumerate(facts or [], 1)]
    groups = {f["fact"]: {} for f in fact_payload}
    dependencies = {f["fact"]: {} for f in fact_payload}
    bad_groups = bad_context = 0
    oversize = bool(facts) and any(v4.pilot.unit_size([u]) > v4.CHUNK_LIMIT - 2 for u in units)
    windows = v4.chunks(units) if facts and units and not oversize else []
    for i, window in enumerate(windows):
        blinded = v4.v3.blind_units(window)
        original_ids = {b["id"]: u["id"] for b, u in zip(blinded, window, strict=True)}
        result = request(f"trace/{i}", f"{TRACE}\n{task_rule}\n{trace_rules}", {
            **target, "facts": fact_payload,
            "source": [{**v4.pilot.display(u), "order": u["order"]} for u in blinded],
        }, v4.TRACE_TOKENS)
        found, context, bad, invalid_context = trace_result(result, blinded, original_ids, contexts, len(facts))
        bad_groups += bad
        bad_context += invalid_context
        for fact, alternatives in found.items():
            for group in alternatives:
                members = tuple(sorted(m["id"] for m in group["members"]))
                groups[fact].setdefault((group["relation"], members), group)
            for dep in context[fact]:
                dependencies[fact].setdefault((dep["scope"], dep["id"]), dep)

    traces = {fact: list(alternatives.values()) for fact, alternatives in groups.items()}
    for entry in fact_payload:
        fact = entry["fact"]
        evidence_ids = {m["id"] for g in traces[fact] for m in g["members"]}
        context_only = [
            dep for (scope, unit_id), dep in dependencies[fact].items()
            if scope != "source" or unit_id not in evidence_ids
        ]
        bad_context += len(dependencies[fact]) - len(context_only)
        entry.update(groups=traces[fact], context_units=context_only)

    source_set = v4.compose(traces, by_id)
    traced = sum(bool(alternatives) for alternatives in traces.values())
    if facts is None or bad_groups or bad_context or oversize:
        status = "unknown"
    elif unresolved:
        status = "unresolved_context"
    elif not facts:
        status = "no_facts"
    elif not units:
        status = "no_candidates"
    else:
        status = "traced" if traced == len(facts) else "partly_traced" if traced else "untraced"
    return {
        "sample_id": row["sample_id"], "genre": row["genre"], "scenario": row["scenario"],
        "release_id": row["release_id"], "binary_label": row["binary_label"],
        "setting": setting, "input_condition": row["input_condition"],
        "control": row.get("control"), "status": status, "reference_status": status,
        "facts": fact_payload, "source_set": source_set,
        "blocks": v4.v3.blocks([{"id": unit_id} for unit_id in source_set], by_id),
        "source_tokens": sum(by_id[unit_id]["tokens"] for unit_id in source_set),
        "document_tokens": row["source_tokens"],
        "candidate_ids": [u["id"] for u in units], "candidate_windows": len(windows),
        "n_facts": len(facts or []), "n_unlocated": len(facts or []) - traced,
        "malformed_groups": bad_groups, "malformed_context": bad_context,
        "oversize_candidate": oversize,
        "diffuse": any(len(g["members"]) == v4.MAX_GROUP_UNITS for gs in traces.values() for g in gs),
        "compose_exact": math.prod(len(gs) for gs in traces.values() if gs) <= v4.MAX_COMBINATIONS,
    }


def control_matches(row):
    control = row["control"]
    deps = {(dep["scope"], dep["id"]) for fact in row["facts"] for dep in fact["context_units"]}
    if "expected_context" in control:
        expected = {(dep["scope"], dep["id"]) for dep in control["expected_context"]}
        if deps != expected:
            return False
    return (row["status"] == control["expected_status"]
            and set(row["source_set"]) == set(control["expected_ids"]))


def smoke_items(plan, _previous):
    ids = {sid for (sid,) in plan.execute(
        "SELECT sample_id FROM items WHERE release_id='d7' ORDER BY sample_id LIMIT 6"
    )}
    if not ids:
        raise ValueError("The paid run requires at least one D7 control.")
    return ids


def check_smoke(db, ids):
    for sid in sorted(ids):
        row = json.loads(db.execute("SELECT result FROM annotations WHERE sample_id=?", (sid,)).fetchone()[0])
        if row["status"] == "unknown":
            raise ValueError(f"Source tracing returned an invalid smoke response: {sid}")
        v4.batch.log("smoke_control", sample_id=sid, matches=control_matches(row), status=row["status"])


def summarize(db, run_dir):
    source_path = run_dir / "target_sources.jsonl"
    context_path = run_dir / "target_context_units.jsonl"
    report = run_dir / "d7.report.json"
    if all(path.exists() for path in (source_path, context_path, report)):
        return
    controls = []
    with (
        NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, prefix=".sources-", delete=False) as sources,
        NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, prefix=".contexts-", delete=False) as context,
    ):
        for (payload,) in db.execute("SELECT result FROM annotations ORDER BY sample_id"):
            row = json.loads(payload)
            if row["control"] is not None:
                controls.append({
                    "sample_id": row["sample_id"], "expected": row["control"],
                    "source_set": row["source_set"], "status": row["status"],
                    "passed": control_matches(row), "candidate_ids": row["candidate_ids"],
                })
                continue
            for fact in row["facts"]:
                base = {"target_id": row["sample_id"], "fact": fact["fact"], "status": row["status"]}
                for number, group in enumerate(fact["groups"], 1):
                    for member in group["members"]:
                        sources.write(v4.pilot.encode({
                            **base, "group": number, "relation": group["relation"],
                            "unit_id": member["id"], "quote": member["quote"],
                            "char_span": [member["start"], member["end"]],
                            "in_source_set": member["id"] in row["source_set"],
                        }) + "\n")
                for dep in fact["context_units"]:
                    context.write(v4.pilot.encode({
                        **base, "scope": dep["scope"], "unit_id": dep["id"], "quote": dep["quote"],
                        "char_span": [dep["start"], dep["end"]],
                    }) + "\n")
    for stream, destination in ((sources, source_path), (context, context_path)):
        if not destination.exists():
            Path(stream.name).rename(destination)
    if not report.exists():
        v4.pilot.write_new(report, {
            "passed": sum(control["passed"] for control in controls), "total": len(controls), "controls": controls,
        })


def protocol_files():
    return (
        ("annotation_script_sha256", Path(__file__)),
        ("table_plan_script_sha256", Path(__file__).with_name("table_plan.py")),
        ("v4_trace_sha256", Path(v4.__file__)),
        ("retrieval_script_sha256", Path(v4.v3.__file__)),
        ("relational_script_sha256", Path(v4.v3.source_units.__code__.co_filename)),
        ("input_adapter_sha256", Path(v4.v3.read_rows.__code__.co_filename)),
        ("batch_script_sha256", Path(v4.batch.__file__)),
        ("d7_script_sha256", Path(__file__).with_name("d7_controls.py")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run"])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budget-usd", type=float, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "plan.complete.json").read_text(encoding="utf-8"))
    if manifest.get("protocol") != PROTOCOL or manifest.get("candidate_mode") != "v4":
        raise ValueError("A paid run needs a setting-aware v4 table plan with production candidates.")
    from anthropic import APIError

    mode = manifest.get("prompt_mode", "setting")
    try:
        v4.batch.run(args.run_dir, None, args.budget_usd, annotate=partial(annotate, prompt_mode=mode),
                     smoke_selector=smoke_items, protocol_files=protocol_files(),
                     summarize=summarize, smoke_check=check_smoke)
    except APIError as error:
        raise SystemExit(f"Claude API error: {type(error).__name__}, HTTP {getattr(error, 'status_code', None)}") from None


if __name__ == "__main__":
    main()
