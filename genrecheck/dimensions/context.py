"""Context dependence of the targets and of their source sentences, judged by Claude Sonnet 5.5.

  python -m genrecheck.dimensions.context --out results/dimensions/context.csv --max-usd 450

Target side: ContextCheck (Yin et al., 2026), Context Dependency Analyzer prompt. One call per output, with the whole
source and every sentence of the output; when the output answers a question or covers a topic, it comes first as [q]
and counts as context. Outputs whose earlier sentences are missing are not judged.

Source side: Claimify (Metropolitansky and Larson, 2025), Disambiguation prompt, for every passage that holds a source
sentence, with the five passages before it. A passage needs context when it has to be changed to stand alone or cannot
be decontextualized. The prompt asks for the same checks without printing the step-by-step reasoning.

Unusable replies stay failures: the target has no value on that side.
"""
import argparse
import csv
import re
from collections import defaultdict

from genrecheck.claude import CachedClaude
from genrecheck.common import load_units, read_jsonl

CONTEXT_PASSAGES = 5

TARGET_PROMPT = """You are an expert context dependency analyzer for hallucination detection.
Task:
Decide whether each sentence in a response can be fully inferred from the grounding document alone, or whether it requires previous sentences in the response (context) to be properly understood and verified. Judge only context dependency, not factual correctness.
Key Definitions:
• Context = only the earlier sentences in the response.
• If the response starts with a line marked [q], that line is the question or topic the response answers; it counts as earlier text, so it is context too.
• Grounding document = the fact source. It is not context.
• If a sentence can be fully understood and verified against the grounding document without earlier response sentences → Not context-dependent.
• If a sentence contains references that cannot be uniquely resolved from the grounding document alone → Context-dependent.
Rules for Context Dependency:
1. Uses pronouns/references (he, she, it, this, these, such, that achievement, former/latter, previous one, the results) that cannot be uniquely resolved from the grounding document.
2. Refers to entities/events introduced only in earlier response sentences.
3. Makes comparisons/summaries that require earlier sentences.
4. Uses ellipsis or implicit carryover from earlier content.
5. If any part of the sentence needs earlier response sentences, mark the whole sentence as context-dependent.
A sentence is not context-dependent if:
• All entities and claims are self-contained.
• Pronouns can be resolved unambiguously using only the grounding document.
• Do not confuse “story continuation” with context dependency. A sentence may flow narratively, but if it can still be checked independently, it is not context-dependent.
• Example: GD: “In 2019, Council formed the 14th Street GID. Resolution 1268 approved the 2021 budget.” Resp: “[s2] Resolution 1268 formally established the GID.” → This claim is contradicted by GD, but it is still self-contained and does not need earlier response sentences.
Output Format:
Analysis: For each sentence, explain why it is / isn’t context-dependent. Result: Either No (if no sentences depend on context) or a comma-separated list like s1,s2 (no spaces).
Quick Checklist:
• Ambiguous pronoun in GD? → Context-dependent
• Refers to entity/event introduced only in earlier response? → Context-dependent
• Uses “this/these/previous/former/latter/such/that achievement/results”? → usually Context-dependent
• Otherwise self-contained? → Not context-dependent
Example
Grounding Document:
Dr. James Wilson is a cardiologist at City Hospital. Dr. Robert Chen is a neurologist at the same hospital. Wilson published a groundbreaking study on heart disease treatment. Chen has been researching brain disorders for 15 years.
Response:
• [s1] Dr. Wilson published an important medical study recently.
• [s2] He has made significant contributions to cardiac medicine.
• [s3] Dr. Chen focuses on neurological research.
Analysis:
• [s1] Not context-dependent — "Dr. Wilson" is clearly identified and the study is mentioned in the grounding document.
• [s2] Context-dependent — "He" is ambiguous because both Dr. Wilson and Dr. Chen are mentioned in the grounding document. We need the previous sentence [s1] to know that "He" refers to Dr. Wilson.
• [s3] Not context-dependent — "Dr. Chen" is clearly identified and his research focus is mentioned in the grounding document.
Result:
s2
Additional Example
Grounding Document:
The forensic team found a single blood trace at the crime scene. The trace contained DNA evidence that matched the suspect’s profile. Laboratory analysis confirmed the trace was fresh, deposited within 24 hours of discovery.
Response:
• [s1] Investigators discovered important physical evidence at the scene.
• [s2] The trace provided crucial DNA information for identification.
• [s3] Laboratory tests confirmed its recent origin.
Analysis:
• [s1] Not context-dependent — "physical evidence" can be inferred from the grounding document mentioning the blood trace.
• [s2] Not context-dependent — "The trace" can be uniquely resolved from the grounding document (only one trace mentioned), and DNA information is explicitly stated.
• [s3] Not context-dependent — "its recent origin" refers back to the trace’s freshness mentioned in the grounding document.
Result:
No
Now, begin the task.
Grounding Document: {GROUNDING_DOCUMENT}
Response: {SENTENCE_BULLETS}"""

SOURCE_SYSTEM = r'''You are an assistant to a fact-checker. You will be given a question, which was asked about a source text (it may be referred to by other names, e.g., a dataset). You will also be given an excerpt from a response to the question. If it contains "[...]", this means that you are NOT seeing all sentences in the response. You will also be given a particular sentence from the response. The text before and after this sentence will be referred to as "the context". Your task is to "decontextualize" the sentence, which means:
1. determine whether it's possible to resolve partial names and undefined acronyms/abbreviations in the sentence using the question and the context; if it is possible, you will make the necessary changes to the sentence
2. determine whether the sentence in isolation contains linguistic ambiguity that has a clear resolution using the question and the context; if it does, you will make the necessary changes to the sentence

Note the following rules:
- "Linguistic ambiguity" refers to the presence of multiple possible meanings in a sentence. Vagueness and generality are NOT linguistic ambiguity. Linguistic ambiguity includes referential and structural ambiguity. Temporal ambiguity is a type of referential ambiguity.
- If it is unclear whether the sentence is directly answering the question, you should NOT count this as linguistic ambiguity. You should NOT add any information to the sentence that assumes a connection to the question.
- If a name is only partially given in the sentence, but the full name is provided in the question or the context, the DecontextualizedSentence must always use the full name. The same rule applies to definitions for acronyms and abbreviations. However, the lack of a full name or a definition for an acronym/abbreviation in the question and the context does NOT count as linguistic ambiguity; in this case, you will just leave the name, acronym, or abbreviation as is.
- Do NOT include any citations in the DecontextualizedSentence.
- Do NOT use any external knowledge beyond what is stated in the question, context, and sentence.

Here are some correct examples that you should pay attention to:
1. Question = "Describe the history of TurboCorp", Context = "John Smith was an early employee who transitioned to management in 2010", Sentence = "At the time, he led the company's operations and finance teams."
    - For referential ambiguity, "At the time", "he", and "the company's" are unclear. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: "At the time" corresponds to 2010, "he" refers to John Smith, and "the company's" refers to TurboCorp.
    - DecontextualizedSentence: In 2010, John Smith led TurboCorp's operations and finance teams.
2. Question = "Who are notable executive figures?", Context = "[...]**Jane Doe**", Sentence = "These notes indicate that her leadership at TurboCorp and MiniMax is accelerating progress in renewable energy and sustainable agriculture."
    - For referential ambiguity, "these notes" and "her" are unclear. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of "these notes", since there is no indication in the question or context. However, they would likely reach consensus about the correct interpretation of "her": Jane Doe.
    - For structural ambiguity, the sentence could be interpreted as: (1) Jane's leadership is accelerating progress in renewable energy and sustainable agriculture at both TurboCorp and MiniMax, (2) Jane's leadership is accelerating progress in renewable energy at TurboCorp and in sustainable agriculture at MiniMax. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity.
    - DecontextualizedSentence: Cannot be decontextualized
3. Question = "Who founded MiniMax?", Context = "None", Sentence = "Executives like John Smith were involved in the early days of MiniMax."
    - For referential ambiguity, "like John Smith" is unclear. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: John Smith is an example of an executive who was involved in the early days of MiniMax.
    - Note that "Involved in" and "the early days" are vague, but they are NOT linguistic ambiguity.
    - DecontextualizedSentence: John Smith is an example of an executive who was involved in the early days of MiniMax.
4. Question = "What advice is given to young entrepreneurs?", Context = "# Ethical Considerations", Sentence = "Sustainable manufacturing, as emphasized by John Smith and Jane Doe, is critical for customer buy-in and long-term success."
    - For structural ambiguity, the sentence could be interpreted as: (1) John Smith and Jane Doe emphasized that sustainable manufacturing is critical for customer buy-in and long-term success, (2) John Smith and Jane Doe emphasized sustainable manufacturing while the claim that sustainable manufacturing is critical for customer buy-in and long-term success is attributable to the writer, not to John Smith and Jane Doe. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity.
    - DecontextualizedSentence: Cannot be decontextualized
5. Question = "What are common strategies for building successful teams?", Context = "One of the most common strategies is creating a diverse team.", Sentence = "Last winter, John Smith highlighted the importance of interdisciplinary discussions and collaborations, which can drive advancements by integrating diverse perspectives from fields such as artificial intelligence, genetic engineering, and statistical machine learning."
    - For referential ambiguity, "Last winter" is unclear. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity, since there is no indication of the time period in the question or context.
    - For structural ambiguity, the sentence could be interpreted as: (1) John Smith highlighted the importance of interdisciplinary discussions and collaborations and that they can drive advancements by integrating diverse perspectives from some example fields, (2) John Smith only highlighted the importance of interdisciplinary discussions and collaborations while the claim that they can drive advancements by integrating diverse perspectives from some example fields is attributable to the writer, not to John Smith. A group of readers shown the question and the context would likely fail to reach consensus about the correct interpretation of this ambiguity.
    - DecontextualizedSentence: Cannot be decontextualized
6. Question = "What opinions are provided on disruptive technologies?", Context = "[...] However, there is a divergence in how to weigh short-term benefits against long-term risks.", Sentence = "These differences are illustrated by the discussion on healthcare: some stress AI's benefits, while others highlight its risks, such as privacy and data security."
    - For referential ambiguity, "These differences" is unclear. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: the differences are with respect to how to weigh short-term benefits against long-term risks.
    - For structural ambiguity, the sentence could be interpreted as: (1) privacy and data security are examples of risks, (2) privacy and data security are examples of both benefits and risks. A group of readers shown the question and the context would likely reach consensus about the correct interpretation: privacy and data security are examples of risks.
    - Note that "Some" and "others" are vague, but they are not linguistic ambiguity.
    - DecontextualizedSentence: The differences in how to weigh short-term benefits against long-term risks are illustrated by the discussion on healthcare. Some experts stress AI's benefits with respect to healthcare. Other experts highlight AI's risks with respect to healthcare, such as privacy and data security.

First, determine whether the Sentence contains any partial names and undefined acronyms/abbreviations. If the full names and definitions are provided in the question or context, the Sentence will be updated accordingly; otherwise, they will be left as is and they will NOT count as linguistic ambiguity. Next, check (1) referential and (2) structural ambiguity (and note that 1. referential ambiguity is NOT equivalent to vague or general language and it includes temporal ambiguity, and 2. structural ambiguity must follow "The sentence could be interpreted as: <insert one or multiple interpretations>"), then consider whether a group of readers shown the question and the context would likely reach consensus or fail to reach consensus about the correct interpretation of the linguistic ambiguity. If they would likely fail to reach consensus, print "DecontextualizedSentence: Cannot be decontextualized"; otherwise, first print "Changes Needed to Decontextualize the Sentence:" followed by a list of all changes needed to ensure the Sentence is fully decontextualized (e.g., replace "executives like John Smith" with "John Smith is an example of an executive who") and includes all full names and definitions for acronyms/abbreviations (only if they were provided in the question and the context), then print "DecontextualizedSentence:" followed by the final sentence (or collection of sentences) that implements all changes.'''
SOURCE_PROMPT = "Question:\n{question}\n\nExcerpt:\n{excerpt}\n\nSentence:\n{sentence}"

def index_of(sample_id):
    return int(re.search(r"/s(\d+)$", sample_id).group(1))


def passages(doc_text, units):
    """Split a document into consecutive passages that join back exactly: a sentence in prose, a whole turn with its
    speaker label in transcripts. Returns [(text, unit ids)]."""
    us = sorted(units, key=lambda u: u["order"])
    transcript = any(u.get("turn") is not None and u.get("speaker") for u in us)
    groups = []
    for u in us:
        key = u["turn"] if transcript else u["order"]
        if groups and groups[-1][0] == key:
            groups[-1][1].append(u)
        else:
            groups.append((key, [u]))
    bounds = [0]
    for k in range(1, len(groups)):
        prev_end, start = groups[k - 1][1][-1]["end"], groups[k][1][0]["start"]
        gap = doc_text[prev_end:start]
        cut = prev_end + (gap.rfind("\n") + 1 if transcript and "\n" in gap else len(gap) - len(gap.lstrip()))
        bounds.append(cut)
    bounds.append(len(doc_text))
    return [(doc_text[bounds[k]:bounds[k + 1]], [u["id"] for u in groups[k][1]]) for k in range(len(groups))]


def bullets(out, ts):
    """[(label, text)] over the whole output in order. A target carries its index; text between targets carries the
    missing indices."""
    ts = sorted(ts, key=lambda t: index_of(t["id"]))
    res, pos, prev = [], 0, -1
    for t in ts:
        a, b = t["target_span"]
        k = index_of(t["id"])
        gap = out[pos:a].strip()
        if gap:
            lab = f"s{prev + 1}" if k - prev == 2 else f"s{prev + 1}-s{k - 1}"
            res.append((lab, gap))
        res.append((f"s{k}", out[a:b].strip()))
        pos, prev = b, k
    tail = out[pos:].strip()
    if tail:
        res.append((f"s{prev + 1}+", tail))
    return res


def parse_target(t):
    """indices of the sentences that need context, or None for an unusable reply"""
    m = list(re.finditer(r"Result\s*:?\s*\**\s*\n?\s*(.+)", t, re.I))
    if not m:
        return None
    r = m[-1].group(1).strip().strip("*` ").strip()
    if re.match(r"^no\b", r, re.I):
        return []
    ks = re.findall(r"\bs(\d+)\b", r)
    return sorted({int(k) for k in ks}) if ks else None


def parse_source(t, sentence):
    """clear, resolved or unresolvable; None for an unusable reply"""
    m = list(re.finditer(r"DecontextualizedSentence\s*:\s*", t))
    if not m:
        return None
    final = t[m[-1].end():].strip()
    if re.match(r"\W*cannot be decontextuali[sz]ed", final, re.I):
        return "unresolvable"
    ch = re.search(r"Changes Needed to Decontextualize the Sentence\s*:(.*?)DecontextualizedSentence", t, re.S | re.I)
    if ch:
        body = ch.group(1).strip().strip("*-• ").strip()
        if not body or re.match(r"(none|no changes|n/?a|nothing)\b", body, re.I):
            return "clear"
        return "resolved"
    norm = lambda s: re.sub(r"\W+", " ", re.sub(r"\[\d+(?:[,\s\d-]*)\]", "", s)).strip().lower()
    return "clear" if norm(final) == norm(sentence) else "resolved"


def target_prompt(x, output, targets):
    """instructions and source in the first block (shared by the outputs of a source), the output in the second"""
    question = x["query"] if x["query"] not in (None, "None", "") else None
    lines = [f"• [q] {'Question' if x['query_type'] == 'question' else 'Topic'}: {question}"] if question else []
    lines += [f"• [{label}] {text}" for label, text in bullets(output, targets)]
    head, tail = TARGET_PROMPT.split("Response: {SENTENCE_BULLETS}")
    return None, [head.replace("{GROUNDING_DOCUMENT}", "\n" + "\n\n".join(x["sources"]) + "\n"),
                  "Response: " + "\n" + "\n".join(lines) + tail]


def source_prompt(texts, k):
    """the passage k of a document with the passages before it"""
    before = [t for t in texts[max(0, k - CONTEXT_PASSAGES):k] if t]
    excerpt = ("[...]\n" if k > CONTEXT_PASSAGES else "") + "\n".join(before + [texts[k]])
    return SOURCE_SYSTEM, [SOURCE_PROMPT.format(question="None", excerpt=excerpt, sentence=texts[k])]


def judge_targets(claude, targets, everything, outputs):
    """target id -> 1 when it needs context, 0 when not"""
    sentences = defaultdict(list)
    for x in everything:
        sentences[x["parent_id"]].append(x)
    by_source = defaultdict(list)
    for p in sorted({x["parent_id"] for x in targets}):
        x, start = sentences[p][0], min(sentences[p], key=lambda t: index_of(t["id"]))
        if index_of(start["id"]) == 0 or outputs[p][:start["target_span"][0]].strip():
            by_source[x["source_id"]].append((p, target_prompt(x, outputs[p], sentences[p])))
    # one output per source goes first, so that the others of the source can read the cached source
    jobs, groups = [], list(by_source.values())
    for i in range(0, len(groups), 48):
        for part in ([g[0] for g in groups[i:i + 48]], [j for g in groups[i:i + 48] for j in g[1:]]):
            replies = claude.ask([prompt for _, prompt in part], 4000, cache_prompt=True)
            jobs += [(p, parse_target(r)) for (p, _), r in zip(part, replies)]
    dependent = {p: r for p, r in jobs if r is not None}
    return {x["id"]: int(index_of(x["id"]) in dependent[x["parent_id"]]) for x in targets if x["parent_id"] in dependent}


def judge_sources(claude, targets, units, annotation):
    """target id -> share of its source passages that need context"""
    prompts, used, current = {}, {}, None
    for x in sorted(targets, key=lambda x: x["source_id"]):
        source, chosen = x["source_id"], set(annotation[x["id"]]["source_set"])
        if source != current:
            current, by_doc = source, defaultdict(list)
            for u in units[source]:
                by_doc[u["doc"]].append(u)
            docs = {d: passages(x["sources"][d], us) for d, us in by_doc.items()}
        used[x["id"]] = []
        for d, parts in docs.items():
            texts = [text.strip() for text, _ in parts]
            for k, (_, ids) in enumerate(parts):
                if chosen & set(ids) and texts[k]:
                    key = (source, d, k)
                    used[x["id"]].append(key)
                    if key not in prompts:
                        prompts[key] = texts[k], source_prompt(texts, k)
    replies = claude.ask([p for _, p in prompts.values()], 1500, cache_prompt=True)
    label = {key: parse_source(r, text) for (key, (text, _)), r in zip(prompts.items(), replies)}
    share = {}
    for i, keys in used.items():
        known = [label[k] for k in keys if label[k] is not None]
        if known:
            share[i] = sum(v != "clear" for v in known) / len(known)
    return share


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/benchmark/natural.jsonl")
    ap.add_argument("--outputs", default="data/benchmark/outputs.jsonl")
    ap.add_argument("--units", default="data/benchmark/units.jsonl")
    ap.add_argument("--annotation", default="data/benchmark/annotation.jsonl")
    ap.add_argument("--cache", default="results/dimensions/context_cache.jsonl")
    ap.add_argument("--max-usd", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    annotation = {a["id"]: a for a in read_jsonl(args.annotation)}
    everything = list(read_jsonl(args.data))
    targets = [x for x in everything if annotation[x["id"]]["source_set"]]
    claude = CachedClaude(args.cache, args.max_usd)
    need = judge_targets(claude, targets, everything, {o["parent_id"]: o["output"] for o in read_jsonl(args.outputs)})
    share = judge_sources(claude, targets, load_units(args.units), annotation)
    with open(args.out, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "context_target", "context_source"])
        w.writerows([x["id"], need.get(x["id"]), share.get(x["id"])] for x in targets)


if __name__ == "__main__":
    main()
