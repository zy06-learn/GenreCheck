"""Source tracing v5 (2026-11-16): find all, check omissions, then minimize. One model, Claude Sonnet 5.5.

Per target: (1) split into atomic facts, recording references that need context (no status is decided here);
(2) find all: for every fact, list every source unit carrying any of its information, with relation and
coverage (full: the unit alone carries the whole fact; part: some of it); (3) omission check over the same
source with the already listed units shown; (4) minimize: for facts with only partial units, ask for minimal
groups from which the whole fact can be written; (5) compose S(t) by program.

Design follows published pipelines: exhaustive per-candidate judgments before selection (ABCD-LINK, EACL
2026; SourceSum, EACL 2024), an omission pass in place of human gap filling (TROVE, ACL 2025), the
reconstructability question for the minimal set (SourceSum), all mentions of an item (Ernst et al., Findings
ACL 2024), relation types (TROVE). Whole sources are read when they fit one window (no retrieval cap);
longer sources are split into windows whose results are merged. Replies use JSON-schema structured output.
Setting rules and interpretation context come from the v4 settings module (source_tracing.py).
"""
import argparse
from functools import partial
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import source_tracing as st

v4 = st.v4
pilot, batch, v3 = v4.pilot, v4.batch, v4.v3
PROTOCOL = "source-tracing-v5"
MODEL = pilot.PROPOSER
MODELS = (MODEL,)
TASK_RULES, SOURCE_RULES = st.TASK_RULES, st.SOURCE_RULES  # validated by the plan builder (setting names)
# v5 rules: adapted from the v4 settings module so that every instruction maps to a schema field and none asks
# for a minimal or grouped answer during find-all (2026-11-16: "Mark remaining ambiguity explicitly", appended
# after the examples, made Sonnet write markers such as "placeholder" into fact text).
SPLIT_RULES = {
    "summary": "",
    "topic_summary": "The topic says what the summary is about. Use it to interpret ellipsis; never extract a fact from it.",
    "qa": ('Read "Yes", "No" and other short answers together with the question and state the claim they make: for '
           '"Can I return it?" / "Yes, within 30 days", the fact is "It can be returned within 30 days." Do not extract a '
           'separate claim from the question itself. A standalone preamble such as "Based on the passages above:" '
           'yields no facts; a sentence that begins with a preamble keeps its substantive claims.'),
    "data_to_text": "",
}
FIND_TASK_RULES = {
    "summary": "",
    "topic_summary": "Use the topic to interpret relevance and ellipsis. The topic itself is never a source unit.",
    "qa": ("Read short answers together with the question. Use only the supplied passage texts, even if the answer is "
           "true in the world."),
    "data_to_text": "",
}
FIND_SOURCE_RULES = {
    "document": "A fact may combine information from distant sections; list every unit that carries part of it.",
    "documents": "The same information is often repeated across documents; list every mention in every document.",
    "passages": "Each doc is a separate retrieved or cited passage; list mentions in every passage.",
    "transcript": SOURCE_RULES["transcript"],
    "narrative": SOURCE_RULES["narrative"],
    "fields": ("A field name and its value form one unit. A fact drawn from field values by reasoning has relation "
               "inference."),
}
MAX_FACTS = 12
MAX_PART_UNITS = 24
MAX_GROUPS = 3
MAX_GROUP_UNITS = 8
WINDOW_BYTES = 120_000
TOKENS = {"split": 800, "find": 4000, "omission": 2000, "minimize": 1500}
RELATIONS = ["quotation", "compression", "inference", "conflict"]


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def arr(items):
    return {"type": "array", "items": items}


STR, INT, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
UNIT = obj({"id": STR, "quote": STR, "relation": {"type": "string", "enum": RELATIONS},
            "coverage": {"type": "string", "enum": ["full", "part"]}})
QUOTED = obj({"id": STR, "quote": STR})
SCHEMAS = {
    "split": obj({"facts": arr(obj({"text": STR, "needs_context": arr(STR)}))}),
    "find": obj({"facts": arr(obj({"fact": INT, "units": arr(UNIT), "context_units": arr(QUOTED),
                                   "unresolved": BOOL}))}),
    "omission": obj({"facts": arr(obj({"fact": INT, "units": arr(UNIT)}))}),
    "minimize": obj({"facts": arr(obj({"fact": INT, "groups": arr(obj({"members": arr(STR)}))}))}),
}

DEFINITIONS = (
    'For each listed unit give "relation": "quotation" = the fact repeats the unit\'s wording verbatim or '
    'almost verbatim; "compression" = the fact paraphrases, shortens or summarizes it; "inference" = the fact '
    'follows from it by reasoning, calculation, generalization or specification, alone or with other units; '
    '"conflict" = the unit states the same attribute of the same thing as the fact (the same number, name, '
    'date, polarity, status or speaker) with a different value. Give "coverage": "full" if this unit alone '
    'carries all of the fact\'s information, "part" if it carries only some of it. A unit about a different '
    'attribute, or only on the same topic, is not listed. Judge by meaning, not word overlap. Use the doc, '
    'order, turn and speaker fields for position. Copy a short verbatim quote from each unit.\n'
)
SPLIT = (
    'Please break down the target sentence into independent facts. Each fact is one short, self-contained '
    'statement that can be checked on its own. Keep qualifiers, attribution (who said or did it), modality, '
    'negation, time and quantities inside the fact they belong to. Items coordinated under one predicate '
    '("A, B or C") stay in one fact; separate actions, events or claims become separate facts. Do not add or '
    'drop information. A sentence with no checkable content (a heading, an instruction, a list number, a '
    'preamble) yields no facts.\n'
    'The question, topic and output_prefix entries, when supplied, are for interpretation only. Never extract '
    'an independent fact from them or invent a referent. For each fact, list in needs_context the words whose '
    'referent cannot be determined from the target and its interpretation context alone; leave it empty '
    'otherwise. Keep such facts: they are resolved later against the source.\n'
)
SPLIT_EXAMPLES = (
    'Example target: "The council approved the $2 million budget on Tuesday, Mayor Lee said."\n'
    'Example answer: {"facts":[{"text":"Mayor Lee said the council approved the budget.","needs_context":[]},'
    '{"text":"Mayor Lee said the budget was $2 million.","needs_context":[]},{"text":"Mayor Lee said the '
    'approval was on Tuesday.","needs_context":[]}]}\n'
    'Example target: "He later handed the key to her."\n'
    'Example answer: {"facts":[{"text":"He later handed the key to her.","needs_context":["He","her",'
    '"the key"]}]}'
)
FIND = (
    'You will receive a target sentence, its atomic facts, and numbered source units (sentences or speaker '
    'turns). For each fact, list EVERY source unit that carries any of the fact\'s information: every place '
    'where it is stated, restated, partly stated or contradicted, including repeated mentions in other parts '
    'or documents. Do not stop at the first match and do not choose a minimal set; listing all of them is the '
    'goal.\n' + DEFINITIONS +
    'Separately, list context_units: source units or interpretation_context entries needed only to interpret '
    'a reference, ellipsis or speaker in the fact, not to establish it. A unit that establishes any part of '
    'the fact is listed among the units, not as context. Set "unresolved" to true only if, after reading the '
    'source, you still cannot tell what the fact refers to.\n'
)
FIND_EXAMPLES = (
    'Example facts: 1 "The district issued 40 permits in total." Example units: c1 "The district issued 25 '
    'residential permits." c2 "It also issued 15 commercial permits." c3 "Permit fees rose in 2022." c4 "In '
    'total, 40 permits were issued."\n'
    'Example answer: {"facts":[{"fact":1,"units":[{"id":"c1","quote":"25 residential permits","relation":'
    '"inference","coverage":"part"},{"id":"c2","quote":"15 commercial permits","relation":"inference",'
    '"coverage":"part"},{"id":"c4","quote":"40 permits were issued","relation":"quotation","coverage":"full"}],'
    '"context_units":[],"unresolved":false}]}\n'
    'Example facts: 1 "Jane suggested meeting at 5." Example units: c1 speaker Jane "let\'s meet at 4 30 '
    'instead of 5, ok?"\n'
    'Example answer: {"facts":[{"fact":1,"units":[{"id":"c1","quote":"meet at 4 30 instead of 5","relation":'
    '"conflict","coverage":"full"}],"context_units":[],"unresolved":false}]}\n'
    'Return one entry per fact, in order.'
)
OMISSION = (
    'You will receive a target sentence, its atomic facts, numbered source units, and for each fact the units '
    'already listed as carrying its information (already_listed). Read the source again and list every OTHER '
    'unit that also carries any of the fact\'s information and was missed: a restatement elsewhere, a mention '
    'in another document or passage, a unit holding one part of a composite fact, or a unit contradicting the '
    'same attribute. Do not repeat units in already_listed. If nothing was missed, return an empty list for '
    'the fact.\n' + DEFINITIONS
)
OMISSION_RETURN = 'Return one entry per fact, in order.'
MINIMIZE = (
    'You will receive atomic facts and, for each fact, source units that each carry only part of its '
    'information. For each fact, give up to three minimal groups of these units. A group is sufficient if a '
    'careful reader could write the whole fact from those units alone; it is minimal if removing any unit '
    'would make it insufficient. Each group must be sufficient on its own. Give no group if even all listed '
    'units together do not carry the whole fact. Use only the listed unit ids; at most eight units per '
    'group. Return one entry per listed fact.'
)


def compose_prompt(body, rules="", examples=""):
    """Instructions, then setting rules, then examples; the JSON payload follows on the next line."""
    return body + (f"Setting rules: {rules}\n" if rules else "") + examples


def gather(calls):
    """Issue every independent request of a round before waiting, so they share one batch round."""
    replies, pending = [], False
    for call in calls:
        try:
            replies.append(call())
        except batch.Pending:
            pending = True
            replies.append(None)
    if pending:
        raise batch.Pending
    return replies


def windows(units):
    if not units:
        return []
    if pilot.unit_size(units) <= WINDOW_BYTES:
        return [units]
    return list(pilot.groups_of_units(units, limit=WINDOW_BYTES))


def parse_split(text):
    facts = v4.reply_object(text).get("facts")
    if not isinstance(facts, list) or len(facts) > MAX_FACTS:
        return None
    out = []
    for f in facts:
        if not isinstance(f, dict) or not isinstance(f.get("text"), str) or not f["text"].strip():
            return None
        needs = f.get("needs_context")
        out.append({"text": f["text"].strip(),
                    "needs_context": [x for x in needs if isinstance(x, str)] if isinstance(needs, list) else []})
    return out


def parse_units(entry_units, by_blind, original):
    """Valid units of one fact as {unit_id: record}; returns (units, malformed count)."""
    found, bad = {}, 0
    for u in entry_units if isinstance(entry_units, list) else []:
        try:
            if u["relation"] not in RELATIONS or u["coverage"] not in ("full", "part"):
                raise ValueError("Invalid relation or coverage")
            span = v4.locate(u, by_blind)
        except (KeyError, TypeError, ValueError, AttributeError):
            bad += 1
            continue
        uid = original[span["id"]]
        found.setdefault(uid, {"id": uid, "quote": span["quote"], "start": span["start"], "end": span["end"],
                               "relation": u["relation"], "coverage": u["coverage"]})
    return found, bad


def entries_by_fact(text, n_facts):
    entries = v4.reply_object(text).get("facts")
    if not isinstance(entries, list):
        return None
    out = {}
    for e in entries:
        if isinstance(e, dict) and type(e.get("fact")) is int and 1 <= e["fact"] <= n_facts:
            out.setdefault(e["fact"], e)
    return out


def annotate(client, row, *, prompt_mode="setting"):
    setting = row["setting"]
    contexts = st.interpretation_context(row)
    use_rules = prompt_mode == "setting"
    split_rule = SPLIT_RULES[setting["task"]] if use_rules else ""
    find_rules = " ".join(filter(None, [FIND_TASK_RULES[setting["task"]]]
                                 + [FIND_SOURCE_RULES[k] for k in setting["source_forms"]])) if use_rules else ""
    phase = f"{PROTOCOL}/{prompt_mode}/{row['input_condition']}"
    target = {"target": row["target_text"], "interpretation_context": contexts}

    def request(stage, prompt, payload):
        message = [{"role": "user", "content": f"{prompt}\n{pilot.encode(payload)}"}]
        kind = stage.split("/")[0]
        return client.call(row["sample_id"], f"{phase}/{stage}", MODEL, message, TOKENS[kind],
                           extra={"output_config": {"format": {"type": "json_schema", "schema": SCHEMAS[kind]}}})

    facts = parse_split(request("split", compose_prompt(SPLIT, split_rule, SPLIT_EXAMPLES), target))
    units = v3.candidate_units(row, set())
    by_id = {u["id"]: u for u in row["units"]}
    oversize = any(pilot.unit_size([u]) > WINDOW_BYTES - 2 for u in units)
    parts = windows(units) if facts and not oversize else []
    blinded = [v3.blind_units(w) for w in parts]
    originals = [{b["id"]: u["id"] for b, u in zip(bw, w, strict=True)} for bw, w in zip(blinded, parts)]
    listed = [{"fact": i, "text": f["text"]} for i, f in enumerate(facts or [], 1)]
    malformed, invalid = 0, facts is None
    found = {f["fact"]: {} for f in listed}
    context = {f["fact"]: {} for f in listed}
    unresolved = {f["fact"]: [] for f in listed}

    def source(bw):
        return [{**pilot.display(u), "order": u["order"]} for u in bw]

    # (2) find all, every window in the same round
    replies = gather([partial(request, f"find/{i}", compose_prompt(FIND, find_rules, FIND_EXAMPLES),
                              {**target, "facts": listed, "source": source(bw)}) for i, bw in enumerate(blinded)])
    by_context = {c["id"]: c for c in contexts}
    for bw, original, reply in zip(blinded, originals, replies):
        entries = entries_by_fact(reply, len(listed))
        if entries is None:
            invalid = True
            continue
        by_blind = {u["id"]: u for u in bw}
        for fact, e in entries.items():
            got, bad = parse_units(e.get("units"), by_blind, original)
            malformed += bad
            for uid, rec in got.items():
                found[fact].setdefault(uid, {**rec, "found_by": "find"})
            unresolved[fact].append(bool(e.get("unresolved")))
            for c in e.get("context_units") or []:
                try:
                    if c["id"] in by_blind:
                        span = v4.locate(c, by_blind)
                        context[fact].setdefault(("source", original[span["id"]]),
                                                 {**span, "id": original[span["id"]], "scope": "source"})
                    else:
                        span = v4.locate(c, by_context)
                        context[fact].setdefault(("target_context", span["id"]), {**span, "scope": "target_context"})
                except (KeyError, TypeError, ValueError, AttributeError):
                    malformed += 1

    # (3) omission check over the same windows, with the already listed units shown
    if listed and parts and not invalid:
        def already(original, fact):
            back = {v: k for k, v in original.items()}
            return [back[uid] for uid in found[fact] if uid in back]
        replies = gather([partial(request, f"omission/{i}", compose_prompt(OMISSION, find_rules, OMISSION_RETURN), {
            **target, "source": source(bw),
            "facts": [{**f, "already_listed": already(original, f["fact"])} for f in listed]})
            for i, (bw, original) in enumerate(zip(blinded, originals))])
        for bw, original, reply in zip(blinded, originals, replies):
            entries = entries_by_fact(reply, len(listed))
            if entries is None:
                invalid = True
                continue
            by_blind = {u["id"]: u for u in bw}
            for fact, e in entries.items():
                got, bad = parse_units(e.get("units"), by_blind, original)
                malformed += bad
                for uid, rec in got.items():
                    found[fact].setdefault(uid, {**rec, "found_by": "omission"})

    # (4) minimize facts that have only partial units
    def order_key(uid):
        return (by_id[uid]["doc"], by_id[uid]["order"])

    needing = {f["fact"]: sorted((uid for uid, r in found[f["fact"]].items() if r["coverage"] == "part"), key=order_key)
               for f in listed if found[f["fact"]]
               and all(r["coverage"] == "part" for r in found[f["fact"]].values())}
    minimized = {}
    if needing and not invalid:
        labels, back = {}, {}
        for fact, uids in needing.items():
            for uid in uids[:MAX_PART_UNITS]:
                if uid not in labels:
                    labels[uid] = f"m{len(labels) + 1}"
                    back[labels[uid]] = uid
        payload = {"facts": [{"fact": fact, "text": listed[fact - 1]["text"], "units": [
            {"id": labels[uid], **{k: by_id[uid][k] for k in ("doc", "order", "turn", "speaker", "text")}}
            for uid in uids[:MAX_PART_UNITS]]} for fact, uids in needing.items()]}
        entries = entries_by_fact(request("minimize", MINIMIZE, payload), len(listed))
        if entries is None:
            invalid = True
        else:
            for fact, e in entries.items():
                allowed = {labels[uid] for uid in needing.get(fact, [])[:MAX_PART_UNITS]}
                for g in (e.get("groups") or [])[:MAX_GROUPS]:
                    members = g.get("members") if isinstance(g, dict) else None
                    if (not isinstance(members, list) or not 1 <= len(members) <= MAX_GROUP_UNITS
                            or len(set(members)) != len(members) or not set(members) <= allowed):
                        malformed += 1
                        continue
                    minimized.setdefault(fact, []).append(sorted((back[m] for m in members), key=order_key))

    # (5) groups per fact and the source set
    traces, statuses = {}, {}
    for f in listed:
        fact, recs = f["fact"], found[f["fact"]]
        groups = [{"relation": r["relation"], "members": [r], "kind": "full"}
                  for r in sorted(recs.values(), key=lambda r: order_key(r["id"])) if r["coverage"] == "full"]
        for members in minimized.get(fact, []):
            rels = {recs[uid]["relation"] for uid in members}
            groups.append({"relation": rels.pop() if len(rels) == 1 else "inference",
                           "members": [recs[uid] for uid in members], "kind": "minimized"})
        if groups:
            statuses[fact] = "located"
        elif recs:
            part = sorted(recs, key=order_key)[:MAX_GROUP_UNITS]
            groups = [{"relation": "inference", "members": [recs[uid] for uid in part], "kind": "insufficient"}]
            statuses[fact] = "partial"
        else:
            statuses[fact] = "absent"
        traces[fact] = groups
        f.update(needs_context=facts[fact - 1]["needs_context"],
                 unresolved_after_source=bool(unresolved[fact]) and all(unresolved[fact]),
                 status=statuses[fact], units=sorted(recs.values(), key=lambda r: order_key(r["id"])),
                 groups=groups, context_units=list(context[fact].values()))
    source_set = v4.compose(traces, by_id)
    located = sum(s == "located" for s in statuses.values())
    if invalid or oversize:
        status = "unknown"
    elif not listed:
        status = "no_facts"
    elif not units:
        status = "no_candidates"
    elif located == len(listed):
        status = "traced"
    elif any(s != "absent" for s in statuses.values()):
        status = "partly_traced"
    else:
        status = "untraced"
    return {
        "sample_id": row["sample_id"], "genre": row["genre"], "scenario": row["scenario"],
        "release_id": row["release_id"], "binary_label": row["binary_label"], "setting": setting,
        "input_condition": row["input_condition"], "control": row.get("control"),
        "status": status, "reference_status": status, "facts": listed, "source_set": source_set,
        "blocks": v3.blocks([{"id": uid} for uid in source_set], by_id),
        "source_tokens": sum(by_id[uid]["tokens"] for uid in source_set),
        "document_tokens": row["source_tokens"], "candidate_ids": [u["id"] for u in units],
        "windows": len(parts), "n_facts": len(listed),
        "n_located": located, "n_partial": sum(s == "partial" for s in statuses.values()),
        "n_absent": sum(s == "absent" for s in statuses.values()),
        "n_found_by_omission": sum(r["found_by"] == "omission" for f in listed for r in f["units"]),
        "n_unresolved_after_source": sum(f["unresolved_after_source"] for f in listed),
        "malformed": malformed, "oversize_candidate": oversize,
        "redundant_facts": sum(len([g for g in f["groups"] if g["kind"] != "insufficient"]) > 1 for f in listed),
    }


def check_smoke(db, ids):
    for sid in sorted(ids):
        row = json.loads(db.execute("SELECT result FROM annotations WHERE sample_id=?", (sid,)).fetchone()[0])
        if row["status"] == "unknown":
            raise ValueError(f"Source tracing returned an invalid smoke response: {sid}")
        batch.log("smoke_control", sample_id=sid, matches=st.control_matches(row), status=row["status"])


def summarize(db, run_dir):
    paths = {name: run_dir / f"target_{name}.jsonl" for name in ("units", "groups", "context_units")}
    report = run_dir / "d7.report.json"
    if report.exists() and all(p.exists() for p in paths.values()):
        return
    controls, temps = [], {}
    for name, path in paths.items():
        temps[name] = NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, prefix=f".{name}-", delete=False)
    with temps["units"] as units, temps["groups"] as groups, temps["context_units"] as context:
        for (payload,) in db.execute("SELECT result FROM annotations ORDER BY sample_id"):
            row = json.loads(payload)
            if row["control"] is not None:
                controls.append({"sample_id": row["sample_id"], "expected": row["control"],
                                 "source_set": row["source_set"], "status": row["status"],
                                 "passed": st.control_matches(row)})
                continue
            chosen = set(row["source_set"])
            for f in row["facts"]:
                base = {"target_id": row["sample_id"], "fact": f["fact"], "fact_status": f["status"],
                        "target_status": row["status"]}
                for r in f["units"]:
                    units.write(pilot.encode({**base, "unit_id": r["id"], "relation": r["relation"],
                                              "coverage": r["coverage"], "found_by": r["found_by"],
                                              "quote": r["quote"], "char_span": [r["start"], r["end"]],
                                              "in_source_set": r["id"] in chosen}) + "\n")
                for number, g in enumerate(f["groups"], 1):
                    groups.write(pilot.encode({**base, "group": number, "kind": g["kind"], "relation": g["relation"],
                                               "unit_ids": [m["id"] for m in g["members"]]}) + "\n")
                for c in f["context_units"]:
                    context.write(pilot.encode({**base, "scope": c["scope"], "unit_id": c["id"], "quote": c["quote"],
                                                "char_span": [c["start"], c["end"]]}) + "\n")
    for name, path in paths.items():
        if not path.exists():
            Path(temps[name].name).rename(path)
    if not report.exists():
        pilot.write_new(report, {"passed": sum(c["passed"] for c in controls), "total": len(controls),
                                 "controls": controls})


def protocol_files():
    here = Path(__file__)
    return (
        ("annotation_script_sha256", here),
        ("table_plan_script_sha256", here.with_name("table_plan_v5.py")),
        ("settings_script_sha256", Path(st.__file__)),
        ("v4_trace_sha256", Path(v4.__file__)),
        ("retrieval_script_sha256", Path(v3.__file__)),
        ("relational_script_sha256", Path(v3.source_units.__code__.co_filename)),
        ("input_adapter_sha256", Path(v3.read_rows.__code__.co_filename)),
        ("batch_script_sha256", Path(batch.__file__)),
        ("d7_script_sha256", here.with_name("d7_controls.py")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run"])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budget-usd", type=float, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "plan.complete.json").read_text(encoding="utf-8"))
    if manifest.get("protocol") != PROTOCOL or manifest.get("candidate_mode") != "full":
        raise ValueError("A v5 run needs a v5 table plan with full-source candidates.")
    from anthropic import APIError

    try:
        batch.run(args.run_dir, None, args.budget_usd,
                  annotate=partial(annotate, prompt_mode=manifest.get("prompt_mode", "setting")),
                  smoke_selector=st.smoke_items, protocol_files=protocol_files(),
                  summarize=summarize, smoke_check=check_smoke)
    except APIError as error:
        raise SystemExit(f"Claude API error: {type(error).__name__}, HTTP {getattr(error, 'status_code', None)}") from None


if __name__ == "__main__":
    main()
