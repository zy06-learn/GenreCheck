#!/usr/bin/env python3
"""Prepare and execute the unified sentence-evidence protocol, version 3, standard variant (2026-11-15:
Haiku 5.5 + Sonnet 5.5, thinking off; judges apply the standard textual-entailment criterion).

Changes from v2 (see docs/EVIDENCE_V3_AND_VERIFIER_ROUND1_PLAN_20261114_ZH.md):
- groups of up to eight units, up to three groups per proposal;
- both reviewers read full evidence units plus context (query, speaker, passage index,
  preceding unit), not only quoted spans;
- a "partial" verdict must name the uncovered propositions, otherwise it counts as support;
- unsupported targets without a refuting set receive an anchor set (a group both models judge partial);
- prepare accepts --sample-file to build a pilot plan.
"""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import sqlite3

import full_evidence_annotation as batch
import pilot_evidence_annotation as pilot
from build_relational_verification_data import TOKEN, retrieve_candidates, source_units, stable_id
from organize_verifier_efficiency_datasets import normalize, read_rows

SHORT_SOURCE = 2048
K = 20
MAX_GROUPS = 3
MAX_GROUP_UNITS = 8
ALTERNATIVE_MIN_CANDIDATES = 20
AUDIT_PER_STRATUM = 3
BM25_RESERVE = K + (MAX_GROUPS - 1) * MAX_GROUP_UNITS
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
DENSE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
NUMBERS = re.compile(r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?%?(?!\w)")
OPERATORS = re.compile(
    r"\b(?:no|not|never|none|neither|without|except|only|unless|if|may|might|must|"
    r"could|should|allegedly|approximately|before|after|at least|at most)\b|n['’]t\b", re.I
)
CONTEXT_REFERENCE = re.compile(
    r"\b(?:I|we|you|me|my|our|your|us|he|she|they|it|his|her|their|this|that|those|"
    r"these|here|there|today|tomorrow|yesterday)\b", re.I
)
MODELS = (pilot.PROPOSER, pilot.REVIEWER)
GENRES = {
    "news": "news", "research_papers": "papers", "biomedical_research": "papers",
    "government_reports": "reports", "municipal_meetings": "meetings",
    "broadcast_interviews": "interviews", "everyday_dialogue": "dialogue",
    "web_passages": "qa", "mixed_cited_passages": "qa",
}
# Definitions follow established annotation standards (see docs/EVIDENCE_PROTOCOL_VS_PRIOR_WORK_20261115_ZH.md):
# rationale = SciFact (Wadden et al., 2020) minimal sufficient sentence set, alternatives allowed (FEVER, SciFact);
# support = AIS "According to P, s" test (Rashkin et al., 2023) with the RTE criterion (Dagan et al., 2005);
# context resolves meaning only (AIS explicatures); partial support with unsupported content listed (WiCE, Kamoi et al., 2023).
FIND = (
    'Find up to three evidence sets (rationales) for the target. An evidence set is a minimal collection '
    'of source units which, taken together as premises, a careful reader would judge as implying the entire '
    'target (affirming "According to these units, <target>"), or as showing that a material part of it is '
    'false. Minimal means that removing any unit would make the set insufficient. Each set must be '
    'sufficient on its own; give alternative sets separately, with at most eight units per set. Interpret '
    'the target in context: the query resolves references but is not evidence. A missing fact is not a '
    'contradiction. Judge semantic support, not topical relevance or word overlap. '
    'Include a short verbatim substring from each unit, or its entire text. Return '
    '{"sets":[{"stance":"support|refute","members":[{"id":"c1","quote":"..."}]}],'
    '"search":"located|partial|not_located|ambiguous"}.'
    " Source unit order is a retrieval order, so use wording and speaker metadata for chronology."
)
FIND_LEADS = (
    FIND + ' Also flag up to eight directly useful partial premises that could combine with unseen '
    'units. Add "leads":[{"id":"c1","quote":"..."}] even if no set is sufficient in this chunk.'
)
JUDGE = (
    'Decide whether the evidence units attribute the target to the source. First interpret the target in '
    'its context: resolve pronouns, speakers, times and the question using the query and the units with '
    'role "context"; context units resolve meaning only and are not evidence. Then ask whether a careful '
    'reader would affirm "According to the evidence units, <target>", that is, would infer from the '
    'evidence units alone that all of the information in the target is most likely true. Paraphrase, '
    'synonyms, resolved references, combining units and commonsense inference count as support; names, '
    'numbers, attributions, causes, or certainty that the evidence neither states nor implies do not. '
    'Labels: "support" = all information in the target is supported; "refute" = the evidence states or '
    'implies that a material part of the target is false (a missing fact or different wording is not a '
    'refutation); "partial" = some but not all of the information is supported; "insufficient" = none of '
    'the target-specific information is supported; "ambiguous" = the target cannot be interpreted, or the '
    'evidence allows conflicting readings. Units are presented in retrieval order, not narrative order. '
    'An empty source is insufficient for factual claims. For "partial" or "insufficient", list each piece '
    'of target information that is not supported. Return '
    '{"verdict":"support|refute|partial|insufficient|ambiguous","uncovered":["..."]}.'
)
JUDGE_TOKENS = 300
PROPOSE_TOKENS = 700


def words(text):
    return TOKEN.findall(text.casefold())


def slots(text, entities):
    return {
        "numbers": sorted(NUMBERS.findall(text)),
        "entities": sorted((name.lower(), kind) for name, kind in entities if kind not in {"DATE", "TIME"}),
        "dates": sorted((name.lower(), kind) for name, kind in entities if kind in {"DATE", "TIME"}),
        "operators": sorted(m[0].lower() for m in OPERATORS.finditer(text)),
    }


def coverage(target_words, evidence_words):
    target = Counter(target_words)
    return sum((target & Counter(evidence_words)).values()) / max(sum(target.values()), 1)


def direct_support(target, unit):
    """Direct confirmation uses a surface identity that preserves the complete assertion."""
    text = unit["text"]
    cleaned = normalize(text)
    if (unit["slots"] != target["slots"] or not target["words"]
            or coverage(target["words"], unit["words"]) < 0.8):
        return False
    # Same slots and high overlap alone permit swaps of agent and patient.
    if CONTEXT_REFERENCE.search(target["text"]) or unit["turn"] is not None:
        return False
    # Preserve punctuation and case to avoid changing scope or proper names.
    return cleaned.removesuffix(".") == normalize(target["text"]).removesuffix(".") and "?" not in cleaned


def candidate_units(row, masked):
    if row["short_source"]:
        ids = set(row["candidate_order"]) - masked
    else:
        ids = set(row["candidates"]["priority"]) - masked
        for channel in ("bm25", "dense"):
            ids.update([u for u in row["candidates"][channel] if u not in masked][:K])
    by_id = {u["id"]: u for u in row["units"]}
    return [by_id[u] for u in row["candidate_order"] if u in ids]


def proposed(text, units):
    """pilot.proposed with v3 limits (1..MAX_GROUP_UNITS members, MAX_GROUPS groups, 8 leads)."""
    response = pilot.object_reply(text)
    by_id = {u["id"]: u for u in units}
    groups, malformed = [], 0
    sets = response.get("sets")
    if not isinstance(sets, list):
        return [], 1, [], "invalid"
    for group in sets:
        try:
            stance, members = group["stance"], group["members"]
            if stance not in ("support", "refute") or not 1 <= len(members) <= MAX_GROUP_UNITS:
                raise ValueError("Invalid group shape")
            spans = [pilot.locate_member(member, by_id) for member in members]
            if len({m["id"] for m in spans}) != len(spans):
                raise ValueError("Duplicate unit")
            groups.append({"stance": stance, "members": spans})
        except (ValueError, KeyError, TypeError):
            malformed += 1
    leads = []
    if isinstance(response.get("leads"), list):
        for lead in response["leads"][:MAX_GROUP_UNITS]:
            try:
                leads.append(pilot.locate_member(lead, by_id))
            except (ValueError, KeyError, TypeError):
                malformed += 1
    search = response.get("search")
    if search not in ("located", "partial", "not_located", "ambiguous"):
        search = "invalid"
    return groups[:MAX_GROUPS], malformed, leads, search


def blind_units(units):
    return [{**unit, "id": f"c{i}"} for i, unit in enumerate(units, 1)]


VERDICTS = {"support", "refute", "partial", "insufficient", "ambiguous"}


def judge_units(row, members):
    """Full evidence units in retrieval order, each preceded by its source-preceding unit as context."""
    by_id = {u["id"]: u for u in row["units"]}
    by_pos = {(u["doc"], u["order"]): u for u in row["units"]}
    member_ids = {m["id"] for m in members}
    order = [u for u in row["candidate_order"] if u in member_ids]
    order += sorted(member_ids - set(order))
    shown, seen = [], set()
    for uid in order:
        unit = by_id[uid]
        prev = by_pos.get((unit["doc"], unit["order"] - 1))
        if prev is not None and prev["id"] not in member_ids and prev["id"] not in seen:
            shown.append({**prev, "role": "context"})
            seen.add(prev["id"])
        shown.append({**unit, "role": "evidence"})
        seen.add(uid)
    return [{"id": f"c{i}", "role": u["role"], "doc": u["doc"], "turn": u["turn"],
             "speaker": u["speaker"], "text": u["text"]} for i, u in enumerate(shown, 1)]


def parse_verdict(text):
    reply = pilot.object_reply(text)
    raw = reply.get("verdict", "parse_error")
    raw = raw if raw in VERDICTS else "parse_error"
    uncovered = [x for x in reply.get("uncovered", []) if isinstance(x, str) and x.strip()] \
        if isinstance(reply.get("uncovered"), list) else []
    # A partial verdict that names no uncovered proposition is treated as support (protocol v3).
    verdict = "support" if raw == "partial" and not uncovered else raw
    return verdict, {"raw": raw, "uncovered": uncovered}


def judge(client, row, members, phase):
    if not members:
        return ["insufficient"] * len(MODELS), [{"raw": "empty", "uncovered": []}] * len(MODELS)
    units = judge_units(row, members)
    message = [{"role": "user", "content": JUDGE + "\n" + pilot.encode({
        "target": row["target_text"], "query": row["question"] or row["topic"], "source": units})}]
    out = [parse_verdict(client.call(row["sample_id"], phase, model, message, JUDGE_TOKENS)) for model in MODELS]
    return [v for v, _ in out], [d for _, d in out]


def blocks(members, by_id):
    ordered = sorted((by_id[m["id"]]["doc"], by_id[m["id"]]["order"]) for m in members)
    return sum(i == 0 or doc != ordered[i - 1][0] or order != ordered[i - 1][1] + 1
               for i, (doc, order) in enumerate(ordered))


def evaluate_group(client, row, group, phase):
    stance = group["stance"]
    members = group["members"][:]
    ids = {m["id"] for m in members}
    verdicts, details = judge(client, row, members, phase)
    checks = []
    confirmed = None
    # Both models assess the full set and each deletion on the same blinded prompt.
    while verdicts == [stance] * len(MODELS):
        step = [(m, judge(client, row, [other for other in members if other is not m], phase + "/delete")[0])
                for m in members]
        checks.extend({"remaining": sorted(ids - {m["id"]}), "removed": m["id"],
                       "verdicts": dict(zip(MODELS, v))} for m, v in step)
        removable = next((m for m, v in step if v == [stance] * len(MODELS)), None)
        if removable is not None:
            members.remove(removable)
            ids.remove(removable["id"])
            continue
        if all(all(x in {"support", "refute", "partial", "insufficient"} and x != stance for x in v)
               for _, v in step):
            confirmed = dict(stance=stance, members=members, method="two_llms",
                             models=list(MODELS))
        break
    return dict(group, verdicts=dict(zip(MODELS, verdicts)), verdict_details=dict(zip(MODELS, details)),
                deletion_checks=checks,
                confirmed_group=confirmed, status="confirmed" if confirmed else "disagreement")


def member_quote(unit):
    return {"id": unit["id"], "quote": unit["text"], "start": unit["start"], "end": unit["end"]}


def ranking_key(group, by_id):
    members = group["members"]
    return (sum(by_id[m["id"]]["tokens"] for m in members), blocks(members, by_id),
            stable_id(sorted(by_id[m["id"]]["fingerprint"] for m in members)))


def propose(client, row, units, phase):
    proposals, logs = {}, []
    def search(model, part, chunk, instruction):
        blinded = blind_units(chunk)
        reply = client.call(row["sample_id"], f"{phase}/proposal/{part}", model,
                            pilot.prompt(row, blinded, instruction), PROPOSE_TOKENS)
        groups, invalid, leads, status = proposed(reply, blinded)
        original = {anon["id"]: unit["id"] for anon, unit in zip(blinded, chunk, strict=True)}
        for m in [m for g in groups for m in g["members"]] + leads:
            m["id"] = original[m["id"]]
        logs.append(dict(model=model, part=part, invalid=invalid, search=status))
        for group in groups:
            key = (group["stance"], tuple(sorted((m["id"], m["start"], m["end"]) for m in group["members"])))
            proposals.setdefault(key, group)
        return {m["id"] for g in groups for m in g["members"]} | {m["id"] for m in leads}

    if any(pilot.unit_size([u]) > 39998 for u in units):
        return [], [dict(model=None, part=None, invalid=1, search="oversize")]
    chunks = list(pilot.groups_of_units(units, limit=40000))
    for model in MODELS:
        if len(chunks) == 1:
            search(model, 0, chunks[0], FIND)
            continue
        lead_ids = set()
        for part, chunk in enumerate(chunks):
            lead_ids.update(search(model, part, chunk, FIND_LEADS))
        shortlist = [u for u in units if u["id"] in lead_ids]
        if shortlist and pilot.unit_size(shortlist) <= 40000:
            search(model, "merge", shortlist, FIND)
    return list(proposals.values()), logs


def annotate(client, row):
    by_id = {u["id"]: u for u in row["units"]}
    sets, rounds, audited = [], [], []
    masked = set()
    initial_size = len(candidate_units(row, masked))
    extra = row.get("force_llm", False)
    for number in range(MAX_GROUPS if initial_size >= ALTERNATIVE_MIN_CANDIDATES else 1):
        phase = f"unified/{number}"
        units = candidate_units(row, masked)
        if not units:
            break
        rule_sets = [
            dict(stance="support", members=[member_quote(u)], method="exact_slots", models=[])
            for u in units if u["id"] in row["rule_support_ids"]
        ]
        checks, searches = [], []
        if rule_sets and not extra:
            candidates = rule_sets
        else:
            proposals, searches = propose(client, row, units, phase)
            checks = [evaluate_group(client, row, group, f"{phase}/check/{i}")
                      for i, group in enumerate(proposals)]
            candidates = rule_sets + [c["confirmed_group"] for c in checks if c["confirmed_group"]]
        audited.extend(checks)
        rounds.append({"ids": [u["id"] for u in units], "searches": searches,
                       "rules": [g["members"][0]["id"] for g in rule_sets]})
        if not candidates:
            break
        if {g["stance"] for g in candidates + sets} == {"support", "refute"}:
            for stance in ("support", "refute"):
                if not any(g["stance"] == stance for g in sets):
                    group = min((g for g in candidates if g["stance"] == stance),
                                key=lambda g: ranking_key(g, by_id))
                    if len(sets) == MAX_GROUPS:
                        sets[-1] = group
                    else:
                        sets.append(group)
            break
        chosen = min(candidates, key=lambda g: ranking_key(g, by_id))
        sets.append(chosen)
        masked.update(m["id"] for m in chosen["members"])
    stances = {g["stance"] for g in sets}
    native = row["binary_label"]
    label_disagreement = len(stances) > 1 or {0: "refute", 1: "support"}.get(native) in stances
    logs = [s for rnd in rounds for s in rnd["searches"]]
    if label_disagreement:
        status = "unknown"
    elif stances:
        status = "supported" if stances == {"support"} else "refuted"
    elif (audited or not logs
          or any(x["invalid"] or x["search"] in {"ambiguous", "invalid", "located"} for x in logs)):
        status = "unknown"
    elif any(x["search"] == "partial" for x in logs):
        status = "partial"
    else:
        status = "not_found"
    verdicts = {v for c in audited for v in c["verdicts"].values()}
    if not stances and "partial" in verdicts and verdicts <= {"partial", "insufficient"}:
        status = "partial"
    anchor = None
    if native == 1 and not stances:
        partial_groups = [c for c in audited if c["stance"] == "support"
                          and set(c["verdicts"].values()) == {"partial"}]
        if partial_groups:
            best = min(partial_groups, key=lambda g: ranking_key(g, by_id))
            anchor = dict(stance="anchor", members=best["members"], method="two_llms_partial",
                          models=list(MODELS), minimal=False,
                          uncovered={m: d["uncovered"] for m, d in best["verdict_details"].items()})
            status = "anchored"
    rule_audits = []
    if row.get("audit_rules"):
        rule_group = next((g for g in sets if g["method"] == "exact_slots"), None)
        if rule_group is not None:
            member = rule_group["members"][0]
            verdicts = judge(client, row, [member], "unified/rule_audit")[0]
            rule_audits.append({"id": member["id"], "verdicts": dict(zip(MODELS, verdicts))})
    return {
        "sample_id": row["sample_id"], "genre": row["genre"], "scenario": row["scenario"],
        "binary_label": native, "label_conflict": label_disagreement, "reference_status": status,
        "evidence_sets": sets, "primary_set": min(sets, key=lambda g: ranking_key(g, by_id))
        if sets and not label_disagreement else None, "anchor_set": anchor,
        "reviewed": audited, "rounds": rounds, "control": row.get("control"), "rule_audits": rule_audits,
    }


class Retrieval:
    def __init__(self):
        import en_core_web_sm
        import tiktoken
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.dense = pilot.DenseRetriever()
        if self.dense.revision != DENSE_REVISION:
            raise ValueError(f"Unexpected dense model revision: {self.dense.revision}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            RERANKER, revision=RERANKER_REVISION, local_files_only=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RERANKER, revision=RERANKER_REVISION, local_files_only=True
        ).eval()
        self.ner = en_core_web_sm.load(disable=["parser", "tagger", "attribute_ruler", "lemmatizer"])
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def signatures(self, texts):
        return [slots(d.text, [(e.text, e.label_) for e in d.ents]) for d in self.ner.pipe(texts)]

    def rerank(self, query, units):
        scores = {}
        with self.dense.torch.inference_mode():
            for start in range(0, len(units), 32):
                group = units[start:start + 32]
                data = self.tokenizer([query] * len(group), [u["text"] for u in group],
                                      padding=True, truncation=True, max_length=512,
                                      return_tensors="pt")
                values = self.model(**data).logits[:, 0].tolist()
                scores.update((u["id"], v) for u, v in zip(group, values, strict=True))
        return scores

    def source(self, units, short):
        postings, lengths = defaultdict(list), {}
        for u, signature in zip(units, self.signatures([u["text"] for u in units]), strict=True):
            u.update(slots=signature, words=words(u["text"]),
                     tokens=len(self.encoding.encode_ordinary(u["text"])),
                     fingerprint=stable_id([u["text"], u["speaker"]]))
            if not short:
                lengths[u["fingerprint"] + ":" + u["id"]] = len(u["words"])
                for term, frequency in Counter(u["words"]).items():
                    postings[term].append((u["fingerprint"] + ":" + u["id"], frequency))
        if not units or short:
            return None, None
        return (postings, lengths, sum(lengths.values()) / len(lengths)), self.dense.embed(
            [u["text"] for u in units]
        )

    def prepare_rows(self, units, rows, source_tokens):
        short = source_tokens <= SHORT_SOURCE
        bm25, vectors = self.source(units, short)
        queries = [" ".join(filter(None, (r["question"], r["topic"], r["target_text"]))) for r in rows]
        if vectors is not None:
            q_vec = self.dense.embed(["Represent this sentence for searching relevant passages: " + q
                                      for q in queries])
            dense = (q_vec @ vectors.T).tolist()
        else:
            dense = [[] for _ in rows]
        for row, query, emb, sig in zip(rows, queries, dense,
                                        self.signatures([normalize(r["target_text"]) for r in rows]), strict=True):
            clean = normalize(row["target_text"])
            target = dict(text=clean, words=words(clean), slots=sig)
            priority = set(row.pop("citation_ids", []))
            route = {"bm25": [], "dense": [], "priority": []}
            all_ids = {u["id"] for u in units}
            if not short and units:
                slot_tokens = sig["numbers"] + sig["entities"] + sig["dates"]
                for u in units:
                    signature = u["slots"]
                    matched = set(signature["numbers"] + signature["entities"] + signature["dates"])
                    if (normalize(u["text"]) == clean or
                            (slot_tokens and set(slot_tokens) <= matched
                             and coverage(target["words"], u["words"]) >= 0.30)):
                        priority.add(u["id"])
                route["bm25"] = [item.split(":", 1)[1] for item, _ in
                                 retrieve_candidates(query, bm25, set(), limit=BM25_RESERVE)]
                ranking = sorted(zip(emb, units), key=lambda x: (-x[0], x[1]["fingerprint"], x[1]["id"]))
                route["dense"] = [u["id"] for _, u in ranking[:BM25_RESERVE]]
                route["priority"] = sorted(priority)
                all_ids = priority.union(route["bm25"], route["dense"])
            selected = [u for u in units if u["id"] in all_ids]
            scores = self.rerank(query, selected)
            selected.sort(key=lambda u: (-scores[u["id"]], u["fingerprint"], u["id"]))
            rule_ids = [u["id"] for u in selected if not (row["question"] or row["topic"])
                        and direct_support(target, u)]
            row.update(candidates=route, candidate_order=[u["id"] for u in selected],
                       short_source=short, source_tokens=source_tokens,
                       rule_support_ids=rule_ids)


def read_supplement(directory):
    sources = {r["source_id"]: r for _, r in read_rows(directory / "sources.jsonl")}
    outputs = {r["parent_id"]: r for _, r in read_rows(directory / "outputs.jsonl")}
    for _, target in read_rows(directory / "targets.jsonl"):
        output = outputs[target["parent_id"]]
        src = sources[target["source_id"]]
        if output["source_id"] != target["source_id"]:
            raise ValueError(f"Source key mismatch for {target['sample_id']}")
        start, end = target["start"], target["end"]
        if not 0 <= start < end <= len(output["output"]):
            raise ValueError(f"Invalid target offsets for {target['sample_id']}")
        if "".join(output["output"][start:end].split()) != "".join(target["text"].split()):
            raise ValueError(f"Output does not reproduce {target['sample_id']}")
        label = target["label"]
        if label not in {0, 1}:
            raise ValueError(f"Invalid binary label for {target['sample_id']}")
        release = target["dataset"]
        genre = target["genre"]
        dialogue = GENRES[genre] in {"meetings", "interviews", "dialogue"}
        subset = output["subset"]
        scenario = ("meeting_topic_excerpt" if subset == "QMSum" else
                    "reservation_dialogue" if target["scope"] == "reservation_dialogue" else
                    "transcript_summary" if dialogue else "single_document_summary")
        documents = [
            dict(document_order=i, document_id=f"d{i}", text=d)
            for i, d in enumerate(src["documents"])
        ]
        if not documents or any(not d["text"].strip() for d in documents):
            raise ValueError(f"Missing source text for {target['sample_id']}")
        source_id = stable_id(["source_documents", dialogue, documents])
        yield dict(
            sample_id=target["sample_id"], parent_id=target["parent_id"], source_id=source_id,
            source_cluster_id=src["source_cluster_id"],
            target_text=target["text"], target_span=[start, end], release_id=release, subset=subset,
            original_split=output.get("split"), label_origin=target["label_origin"], binary_label=label,
            question=None, topic=output["query"], genre=genre, scenario=scenario, task="summary",
            context_scope="source_documents", source_corpus=output.get("source_corpus", subset),
            raw_path=output["raw_path"], raw_line=output["raw_line"], raw_id=output["raw_id"],
        ), documents, dialogue


def base_rows(base):
    sql = """
    SELECT d.sample_id,d.binary_label,t.label_origin,t.target_text,t.start_offset,t.end_offset,
           p.parent_id,p.source_id,p.source_cluster_id,p.question,p.topic,p.original_split,
           p.raw_path,p.raw_line,p.raw_record_id AS raw_id,m.release_id,m.task,m.genre,m.scenario,
           m.source_corpus,c.context_scope
    FROM deduplicated_binary_targets d JOIN target_sentence t USING(sample_id)
    JOIN parent_output p USING(parent_id) JOIN dataset_metadata m USING(dataset_id)
    JOIN source_context c USING(source_id)
    """
    base.row_factory = sqlite3.Row
    return [dict(row) for row in base.execute(sql)]


def input_key(row):
    return (row["task"], row["source_id"], row["question"], row["topic"], normalize(row["target_text"]))


def collect(base, supplement, scope):
    baseline = base_rows(base)
    grouped = defaultdict(list)
    source_data = {}
    base_keys = defaultdict(list)
    for row in baseline:
        base_keys[input_key(row)].append(row)
    if scope == "core_and_supplement":
        for row in baseline:
            row["target_span"] = [row.pop("start_offset"), row.pop("end_offset")]
            grouped[row["source_id"]].append(row)
    aliases = []
    skipped = Counter()
    supplemental = {}
    for row, documents, dialogue in read_supplement(supplement):
        key = input_key(row)
        matches = base_keys.get(key, [])
        if any(r["binary_label"] != row["binary_label"] for r in matches):
            raise ValueError(f"Binary label conflict for {row['sample_id']}")
        existing_base = matches[0] if matches else None
        incumbent = existing_base or supplemental.get(key)
        if incumbent:
            if incumbent["binary_label"] != row["binary_label"]:
                raise ValueError(f"Binary label conflict for {row['sample_id']}")
            skipped[row["release_id"]] += 1
            if scope == "core_and_supplement" or not existing_base:
                aliases.append((row, incumbent["sample_id"]))
            continue
        supplemental[key] = row
        source_data[row["source_id"]] = documents, dialogue
        grouped[row["source_id"]].append(row)
    return grouped, source_data, aliases, skipped


def annotation_counts(grouped):
    by_release, by_genre = Counter(), Counter()
    for rows in grouped.values():
        for row in rows:
            by_release[row["release_id"]] += 1
            by_genre[GENRES[row["genre"]]] += 1
    return by_release, by_genre


def units_for(base, source_id, source_data, tokenizer):
    if source_id in source_data:
        documents, dialogue = source_data[source_id]
        units = []
        for doc in documents:
            for order, paragraph, turn, speaker, text, left, right in source_units(doc, dialogue, tokenizer):
                units.append(dict(id=f"u{len(units)+1}", doc=doc["document_order"], order=order,
                                  paragraph=paragraph, turn=turn, speaker=speaker, text=text,
                                  start=left, end=right))
        if not units or any(documents[u["doc"]]["text"][u["start"]:u["end"]] != u["text"] for u in units):
            raise ValueError(f"Source offsets do not resolve for {source_id}")
        return documents, units
    row = base.execute("SELECT documents_json FROM source_context WHERE source_id=?", (source_id,)).fetchone()
    documents = json.loads(row[0])
    units = pilot.read_source(base, source_id)
    orders = Counter()
    for u in units:
        u["order"] = orders[u["doc"]]
        orders[u["doc"]] += 1
    return documents, units


def controls():
    """Small known-evidence cases for smoke and diagnostic recall."""
    cases = [
        ("dialogue", "summary", None, "The deadline moved by three months.",
         ["Motion K extends the deadline by three months.", "Motion K passed."], (1, 2), "support", 0),
        ("meetings", "summary", None, "The committee passed Motion K unanimously.",
         ["The committee rejected Motion K by a 4–3 vote."], (1,), "refute", 1),
        ("news", "summary", None, "The council voted on Tuesday.",
         ["The council voted on Tuesday."], (1,), "support", 0),
        ("papers", "summary", None, "Both cohorts contained forty participants.",
         ["Cohort A enrolled forty participants.", "Cohort B enrolled forty participants."], (1, 2), "support", 0),
        ("reports", "summary", None, "The district issued a total of 40 permits.",
         ["The district issued 25 residential permits.", "It also issued 15 commercial permits."],
         (1, 2), "support", 0),
        ("interviews", "summary", None, "Maya left before the vote.",
         ["Maya left after the vote."], (1,), "refute", 1),
        ("qa", "qa", "Where did the art exhibit open?", "It opened in Leeds.",
         ["The art exhibit opened in Leeds."], (1,), "support", 0),
        ("qa", "qa", "When did the art exhibit open?", "It opened on Monday.",
         ["The art exhibit opened on a Thursday, the 14th."], (1,), "refute", 1),
        ("qa", "qa", "When did the fixture take place?", "It took place on Saturday.",
         ["The fixture was televised on three networks."], (), None, 1),
    ]
    for i, (genre, task, query, text, factual, evidence, stance, label) in enumerate(cases):
        for long in (False, True):
            sid = f"d7/{i}/{'long' if long else 'short'}"
            content = list(factual)
            indices = {e: e - 1 for e in evidence}
            if long:
                filler = [
                    f"Record {n}: The archive lists stage equipment, admission policies and updated indoor "
                    "schedules for visitors. Staff record the material during routine weekly inventory checks."
                    for n in range(80)
                ]
                # Put known units at different positions so the controls include dispersed evidence.
                content = filler[:23] + list(factual[:1]) + filler[23:69] + list(factual[1:]) + filler[69:]
                indices = {e: 23 if e == 1 else 68 + e for e in evidence}
            body = "\n\n".join(content)
            doc = dict(document_order=0, document_id="d0", text=body)
            yield dict(sample_id=sid, source_id=sid, source_cluster_id=sid, target_text=text,
                       release_id="d7", question=query, topic=None, genre=genre, task=task,
                       scenario="program_control", context_scope="source_documents", binary_label=label,
                       label_origin="program_control",
                       force_llm=i in {0, 6} and not long,
                       control=dict(expected_stance=stance, expected_paragraphs=[indices[e] for e in evidence],
                                    length="long" if long else "short")), doc


def smoke_items(plan, previous):
    return {"d7/0/short", "d7/6/short"}


def control_group_matches(row):
    expected = row["control"]
    known = set(expected["expected_ids"])
    if not known:
        return not row["evidence_sets"] and row["reference_status"] not in {"supported", "refuted"}
    return row["primary_set"] is not None and any(
        g["stance"] == expected["expected_stance"] and {m["id"] for m in g["members"]} == known
        for g in row["evidence_sets"]
    )


def check_smoke(db, ids):
    """Mechanical gate (v3): both models answered and every group resolved. Control accuracy is a
    measured quality metric reported in d7.report.json, not a gate (see the plan document)."""
    for sid in ids:
        row = json.loads(db.execute("SELECT result FROM annotations WHERE sample_id=?", (sid,)).fetchone()[0])
        if row["reference_status"] not in {"supported", "refuted", "anchored", "partial", "not_found", "unknown"}:
            raise RuntimeError(f"Unexpected status for smoke target {sid}")
        if not any(set(c["verdicts"]) == set(MODELS) for c in row["reviewed"]):
            raise RuntimeError(f"Smoke target {sid} lacks verdicts from both models")
        if any(x["invalid"] for rnd in row["rounds"] for x in rnd["searches"]):
            raise RuntimeError(f"Smoke target {sid} had malformed proposals")
        batch.log("smoke_control", sample_id=sid, matches_known_evidence=control_group_matches(row),
                  status=row["reference_status"])


def summarize(db, run_dir):
    results = []
    counts = defaultdict(Counter)
    for (payload,) in db.execute("SELECT result FROM annotations WHERE sample_id LIKE 'd7/%'"):
        row = json.loads(payload)
        expected = row["control"]
        known = set(expected["expected_ids"])
        observed = {u for rnd in row["rounds"][:1] for u in rnd["ids"]}
        hit = control_group_matches(row)
        cell = counts[(row["genre"], expected["length"])]
        cell.update({"total": 1, "expected_group_exact_or_no_false_group": int(hit)})
        if known:
            cell.update({"has_evidence": 1, "all_known_units_recalled": int(known <= observed),
                         "known_units": len(known), "recalled_known_units": len(known & observed)})
        results.append(dict(sample_id=row["sample_id"], genre=row["genre"], expected=expected,
                            candidate_cover=(known <= observed if known else None), passed=hit,
                            reference_status=row["reference_status"]))
    rule_counts = defaultdict(Counter)
    for (payload,) in db.execute("SELECT result FROM annotations WHERE json_array_length(result, '$.rule_audits') > 0"):
        row = json.loads(payload)
        if row["control"] is not None:
            continue
        for audit in row["rule_audits"]:
            rule_counts[row["genre"]].update({"reviewed": 1, "both_support": int(
                set(audit["verdicts"].values()) == {"support"})})
    marker = run_dir / "d7.report.json"
    if not marker.exists():
        pilot.write_new(marker, {"by_genre_and_length": {"/".join(k): v for k, v in counts.items()},
                                 "controls": sorted(results, key=lambda x: x["sample_id"]),
                                 "rule_blind_audit_by_genre": rule_counts})

    export = run_dir / "target_evidence.jsonl"
    if not export.exists():
        temp = export.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for (payload,) in db.execute("SELECT result FROM annotations ORDER BY sample_id"):
                row = json.loads(payload)
                if row["control"] is not None:
                    continue
                groups = row["evidence_sets"] + ([row["anchor_set"]] if row.get("anchor_set") else [])
                for number, group in enumerate(groups, 1):
                    for member in group["members"]:
                        stream.write(pilot.encode({
                            "target_id": row["sample_id"], "unit_id": member["id"], "set_id": number,
                            "role": group["stance"], "char_span": [member["start"], member["end"]],
                            "quote": member["quote"], "method": group["method"], "models": group["models"],
                            "status": row["reference_status"], "primary": group == row["primary_set"],
                        }) + "\n")
        temp.replace(export)


def select_rule_audits(plan):
    strata = defaultdict(list)
    for sid, payload in plan.execute("""
        SELECT sample_id, item_json FROM items
        WHERE release_id <> 'd7' AND json_array_length(item_json, '$.rule_support_ids') > 0
    """):
        row = json.loads(payload)
        strata[row["release_id"], row["genre"], row["binary_label"]].append((sid, row))
    selected = 0
    for group in strata.values():
        seen = set()
        for sid, row in sorted(group, key=lambda x: stable_id([pilot.SEED, x[0]])):
            cluster = row["source_cluster_id"]
            if cluster in seen:
                continue
            row["audit_rules"] = True
            plan.execute("UPDATE items SET item_json=? WHERE sample_id=?", (pilot.encode(row), sid))
            seen.add(cluster)
            selected += 1
            if len(seen) >= AUDIT_PER_STRATUM:
                break
    return selected


def prepare(source_db, supplement, run_dir, scope, *, inventory_only=False, limit=None, sample_file=None):
    from nltk.tokenize import PunktTokenizer

    tokenizer = PunktTokenizer("english")
    with batch.read_only(source_db) as base:
        grouped, source_data, aliases, skipped = collect(base, supplement, scope)
        if sample_file is not None:
            wanted = {line for line in sample_file.read_text().splitlines() if line.strip()}
            grouped = {k: [r for r in v if r["sample_id"] in wanted] for k, v in grouped.items()}
            grouped = {k: v for k, v in grouped.items() if v}
            aliases = [(r, rep) for r, rep in aliases if rep in wanted]
            missing = wanted - {r["sample_id"] for v in grouped.values() for r in v}
            if missing:
                raise ValueError(f"{len(missing)} sample ids not found, e.g. {sorted(missing)[:3]}")
        counts, genre_counts = annotation_counts(grouped)
        if inventory_only:
            print(pilot.encode({"unique_targets": sum(counts.values()), "by_release": counts,
                                "by_genre": genre_counts, "duplicates_removed": skipped}))
            return
        manifest = {
            "scope": scope, "protocol": "unified-evidence-v3-standard", "input_sha256": batch.file_hash(source_db),
            "supplement_hashes": {f: batch.file_hash(supplement / f) for f in
                                  ("sources.jsonl", "outputs.jsonl", "targets.jsonl")},
            "tokenizer": "cl100k_base", "nltk": version("nltk"), "ner": version("en-core-web-sm"),
            "retriever": pilot.RETRIEVER, "retriever_revision": DENSE_REVISION,
            "reranker": RERANKER, "reranker_revision": RERANKER_REVISION,
            "models": list(MODELS), "k": K, "short_source_tokens": SHORT_SOURCE,
            "max_groups": MAX_GROUPS, "max_group_units": MAX_GROUP_UNITS, "alternative_min_candidates": ALTERNATIVE_MIN_CANDIDATES,
            "scope_counts": genre_counts, "audit_samples_per_stratum": AUDIT_PER_STRATUM,
            "prepare_script_sha256": batch.file_hash(Path(__file__)),
            "pilot_script_sha256": batch.file_hash(Path(pilot.__file__)),
            "relational_script_sha256": batch.file_hash(Path(source_units.__code__.co_filename)),
            "input_adapter_sha256": batch.file_hash(Path(read_rows.__code__.co_filename)),
            "sample_file_sha256": batch.file_hash(sample_file) if sample_file is not None else None,
        }
        if limit is not None:
            grouped = dict(sorted(grouped.items(), key=lambda x: (GENRES[x[1][0]["genre"]], x[0]))[:limit])
        chosen = Counter()
        preparation = Counter()
        retrieval = Retrieval()
        run_dir.mkdir()
        with sqlite3.connect(run_dir / "plan.incomplete.sqlite") as plan:
            plan.executescript(batch.PLAN_SCHEMA)

            def save(source_id, documents, units, rows):
                source_tokens = sum(len(retrieval.encoding.encode_ordinary(d["text"])) for d in documents)
                for row in rows:
                    row["source_genre"] = row["genre"]
                    row["genre"] = GENRES.get(row["genre"], row["genre"])
                    row["citation_ids"] = []
                if source_id not in source_data and not rows[0].get("control"):
                    by_evidence = {u["evidence_id"]: u["id"] for u in units}
                    for row in rows:
                        row["citation_ids"] = [
                            by_evidence[k] for k, in base.execute(
                                "SELECT evidence_id FROM target_evidence_relation WHERE sample_id=? "
                                "AND status='citation_candidate'", (row["sample_id"],)
                            )
                        ]
                retrieval.prepare_rows(units, rows, source_tokens)
                if not units:
                    raise ValueError(f"No source units for {source_id}")
                for row in rows:
                    preparation["short_source"] += row["short_source"]
                    preparation["rule_eligible"] += bool(row["rule_support_ids"])
                    cnt = len(candidate_units({**row, "units": units}, set()))
                    preparation["alternative_eligible"] += cnt >= ALTERNATIVE_MIN_CANDIDATES
                    preparation["candidate_units"] += cnt
                for u in units:
                    del u["slots"], u["words"]
                plan.execute("INSERT INTO sources VALUES (?,?)", (source_id, pilot.encode(units)))
                for row in rows:
                    sid, release = row["sample_id"], row["release_id"]
                    plan.execute("INSERT INTO items VALUES (?,?,?,?)",
                                 (sid, source_id, release, pilot.encode(row)))
                    plan.execute("INSERT INTO target_map VALUES (?,?,?,?,?)",
                                 (sid, sid, release, row["binary_label"], row.get("original_split")))
                    chosen[release] += 1

            for i, (source_id, rows) in enumerate(sorted(grouped.items()), 1):
                documents, units = units_for(base, source_id, source_data, tokenizer)
                save(source_id, documents, units, rows)
                if i % 50 == 0:
                    batch.log("prepared_sources", sources=i, targets=sum(chosen.values()))
            for row, doc in controls():
                units = [dict(id=f"u{i+1}", doc=0, order=order, paragraph=paragraph,
                              turn=turn, speaker=speaker, text=text, start=left, end=right)
                         for i, (order, paragraph, turn, speaker, text, left, right) in
                         enumerate(source_units(doc, False, tokenizer))]
                expected = row["control"].pop("expected_paragraphs")
                row["control"]["expected_ids"] = [u["id"] for u in units if u["paragraph"] in expected]
                if len(row["control"]["expected_ids"]) != len(expected):
                    raise ValueError(f"Control offsets changed: {row['sample_id']}")
                save(row["source_id"], [doc], units, [row])
            for row, representative in aliases:
                if plan.execute("SELECT 1 FROM items WHERE sample_id=?", (representative,)).fetchone():
                    plan.execute("INSERT INTO target_map VALUES (?,?,?,?,?)",
                                 (row["sample_id"], representative, row["release_id"], row["binary_label"],
                                  row.get("original_split")))
            preparation["rule_audit_eligible"] = select_rule_audits(plan)
            if plan.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Invalid annotation plan")
            if plan.execute("""
                SELECT 1 FROM target_map t LEFT JOIN items i ON t.annotation_id = i.sample_id
                WHERE i.sample_id IS NULL LIMIT 1
            """).fetchone():
                raise ValueError("A target does not map to its annotation representative")
        (run_dir / "plan.incomplete.sqlite").rename(run_dir / "plan.sqlite")
        manifest.update(plan_sha256=batch.file_hash(run_dir / "plan.sqlite"), by_release=chosen,
                        unique_targets=sum(chosen.values()), d7_controls=chosen["d7"],
                        duplicates_removed=skipped, preparation_limit=limit, preparation=preparation)
        pilot.write_new(run_dir / "plan.complete.json", manifest)
        batch.log("plan_complete", unique_targets=manifest["unique_targets"], by_release=chosen)


def add_rule_audits(previous, run_dir):
    """Reuse unchanged retrieval output while stratifying the rule-audit subset."""
    manifest = json.loads((previous / "plan.complete.json").read_text())
    original = previous / "plan.sqlite"
    if (manifest["protocol"] != "unified-evidence-v2" or (previous / "run.sqlite").exists()
            or batch.file_hash(original) != manifest["plan_sha256"]):
        raise ValueError("Expected a frozen, unused unified plan")
    run_dir.mkdir()
    temp = run_dir / "plan.incomplete.sqlite"
    shutil.copyfile(original, temp)
    with sqlite3.connect(temp) as plan:
        n = select_rule_audits(plan)
    final = run_dir / "plan.sqlite"
    temp.rename(final)
    manifest["preparation"]["rule_audit_eligible"] = n
    manifest.update(plan_sha256=batch.file_hash(final), prepare_script_sha256=batch.file_hash(Path(__file__)),
                    reused_retrieval_plan_sha256=batch.file_hash(original))
    pilot.write_new(run_dir / "plan.complete.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    pre = modes.add_parser("prepare")
    pre.add_argument("source_db", type=Path)
    pre.add_argument("supplement", type=Path)
    pre.add_argument("run_dir", type=Path)
    pre.add_argument("--scope", choices=["supplement", "core_and_supplement"], required=True)
    pre.add_argument("--inventory-only", action="store_true")
    pre.add_argument("--limit-sources", type=int)
    pre.add_argument("--sample-file", type=Path, help="pilot: one sample id per line")
    revise = modes.add_parser("add-rule-audits")
    revise.add_argument("previous", type=Path)
    revise.add_argument("run_dir", type=Path)
    paid = modes.add_parser("run")
    paid.add_argument("run_dir", type=Path)
    paid.add_argument("--budget-usd", type=float, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source_db, args.supplement, args.run_dir, args.scope,
                inventory_only=args.inventory_only, limit=args.limit_sources, sample_file=args.sample_file)
    elif args.action == "add-rule-audits":
        add_rule_audits(args.previous, args.run_dir)
    else:
        manifest = json.loads((args.run_dir / "plan.complete.json").read_text())
        if manifest["preparation_limit"] is not None:
            raise ValueError("A limited preparation is for offline validation only.")
        batch.run(args.run_dir, None, args.budget_usd, annotate=annotate, smoke_selector=smoke_items,
                  protocol_files=(
                      ("prepare_script_sha256", Path(__file__)),
                      ("relational_script_sha256", Path(source_units.__code__.co_filename)),
                      ("input_adapter_sha256", Path(read_rows.__code__.co_filename)),
                  ), summarize=summarize, smoke_check=check_smoke)


if __name__ == "__main__":
    main()
