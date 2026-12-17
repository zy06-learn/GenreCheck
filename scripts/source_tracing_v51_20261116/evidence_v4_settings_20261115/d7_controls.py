"""Deterministic D7 cases for source groups, context roles and passage boundaries."""
from nltk.tokenize import PunktTokenizer

from source_tracing import v4


def spec(case, target, texts, *, task="summary", form="document", query=None, expected=(),
         context=(), status="traced", label=0):
    units = []
    by_doc = {}
    for i, (doc, text, speaker) in enumerate(texts):
        previous = by_doc.get(doc, 0)
        by_doc[doc] = previous + 1
        units.append(dict(id=f"u{i}", doc=doc, order=previous, paragraph=previous,
                          text=text, speaker=speaker, turn=i if speaker else None,
                          start=0, end=len(text)))
    return f"d7/new/{case}", target, task, [form], query, units, {
        "expected_ids": [f"u{i}" for i in expected],
        "expected_status": status,
        "expected_context": [{"scope": scope, "id": uid} for scope, uid in context],
    }, label


def cases():
    tokenizer = PunktTokenizer("english")
    for row, doc in v4.v3.controls():
        uid = row["sample_id"]
        units = [
            dict(id=f"u{i}", doc=0, order=order, paragraph=paragraph, turn=turn, speaker=speaker,
                 text=text, start=a, end=b)
            for i, (order, paragraph, turn, speaker, text, a, b)
            in enumerate(v4.v3.source_units(doc, False, tokenizer))
        ]
        known = set(row["control"]["expected_paragraphs"])
        expected = [u["id"] for u in units if u["paragraph"] in known]
        if len(expected) != len(known):
            raise ValueError(f"D7 offsets changed for {uid}")
        control = {
            "expected_ids": expected, "expected_status": "traced" if expected else "untraced",
            "expected_stance": row["control"]["expected_stance"],
        }
        forms = ["passages"] if row["task"] == "qa" else ["document"]
        yield uid, row["target_text"], row["task"], forms, row["question"], units, control, row["binary_label"]
    yield spec(
        "qa_cross_passage", "Yes.",
        [(0, "Product A is a class B appliance.", None), (1, "Class B appliances qualify for return.", None)],
        task="qa", form="passages", query="Can product A be returned?", expected=(0, 1),
        context=(("target_context", "question"),),
    )
    yield spec(
        "qa_query_only", "Yes, within seven days.",
        [(0, "The product ships in a blue box.", None)],
        task="qa", form="passages", query="Can product A be returned within seven days?",
        status="untraced", label=1, context=(("target_context", "question"),),
    )
    yield spec(
        "interview_context", "Nora said the repair budget passed.",
        [(0, "What was the outcome for the repair budget?", "Host"), (0, "It passed.", "Nora")],
        form="transcript", expected=(1,), context=(("source", "u0"),),
    )
    yield spec(
        "speaker_conflict", "Nora said she voted for the plan.",
        [(0, "I voted against the plan.", "Nora"), (0, "I voted for the plan.", "Kai")],
        form="transcript", expected=(0,), label=1,
    )
    yield spec(
        "qa_preamble", "Based on the passages above:",
        [(0, "The product ships in a blue box.", None)],
        task="qa", form="passages", query="How is the product packed?", status="no_facts",
    )
    yield spec(
        "narrative_combination", "Nora hid the key and later handed it to Kai.",
        [(0, "Nora hid the silver key under a stone.", None), (0, "The rain continued.", None),
         (0, "Hours later, Nora gave Kai the silver key.", None)],
        form="narrative", expected=(0, 2),
    )


def prepared_controls(retrieval):
    for sid, target, task, forms, query, units, control, label in cases():
        row = {
            "sample_id": sid, "release_id": "d7", "genre": "control", "scenario": task,
            "setting": {"task": task, "source_forms": forms}, "input_condition": "base",
            "target_text": target, "context_scope": "question" if task == "qa" else "none",
            "label_origin": "program_control", "binary_label": label,
            "question": query, "topic": None, "output_prefix": None, "control": control,
        }
        if retrieval is None:
            for unit in units:
                unit["tokens"] = len(unit["text"].split())
            row.update(short_source=True, candidate_order=[u["id"] for u in units])
            row["source_tokens"] = sum(u["tokens"] for u in units)
        else:
            source_tokens = len(retrieval.encoding.encode_ordinary("\n\n".join(u["text"] for u in units)))
            retrieval.prepare_rows(units, [row], source_tokens)
            for unit in units:
                unit.pop("words", None)
                unit.pop("slots", None)
        yield sid, units, row
