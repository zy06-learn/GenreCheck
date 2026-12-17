#!/usr/bin/env python3
"""Text-only context-risk screening and gold-blind pilot sampling. No verifier calls."""
import argparse
import collections
import csv
import hashlib
import json
import platform
import random
import re
import shutil
from pathlib import Path

VERSION = 'context_dependency_phase1_v1_20261012'
SEED = 20261012
DATASETS = ['RAGTruth-Summary', 'UniSumEval', 'TofuEval', 'DiverseSumm-LongFormFact']
EXPECTED = dict(zip(DATASETS, [30126, 8098, 4931, 2769]))
CATEGORIES = ['pronoun_reference', 'cross_sentence_link', 'ellipsis', 'sentence_boundary']
# These patterns flag possible dependence, never confirmed anaphora or factual error.
RULES = [
    ('pronoun_reference', 'third_person', r"\b(?:he|him|his|himself|she|her|hers|herself|they|them|their|theirs|themselves|it|its|itself)\b"),
    ('pronoun_reference', 'speaker_deixis', r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves|you|your|yours|yourself|yourselves)\b"),
    ('pronoun_reference', 'demonstrative', r"\b(?:this|these|those)\b|^\s*[\"'“‘(\[]*that\b(?!\s+(?:is|was)\s+(?:a|an|the)\s+fact\b)"),
    ('pronoun_reference', 'nominal_anaphora', r"\b(?:the (?:former|latter|other|same)|aforementioned|such (?:a|an|the)|both of (?:them|these|those))\b"),
    ('cross_sentence_link', 'initial_connective', r"^\s*(?:\d+[.)]\s*|[-*•]\s*)?[\"'“‘(\[]*(?:however|therefore|thus|moreover|furthermore|additionally|nevertheless|nonetheless|consequently|instead|meanwhile|subsequently|finally|also|otherwise|besides|hence|yet|then|and|but|so)\b"),
    ('cross_sentence_link', 'linking_phrase', r"\b(?:as a result|for this reason|in addition|on the other hand|in contrast|in conclusion|because of this|despite this|in doing so|in turn|that is why|this is why|as mentioned|as noted|as discussed|as stated|as described|above-mentioned|previously mentioned)\b"),
    ('ellipsis', 'substitution', r"\b(?:do so|does so|did so|doing so|done so|if so|if not|so too|as do|as does|as did|as can|as will|the same applies|than before|than previously|and vice versa|respectively)\b"),
    ('ellipsis', 'ellipsis_punctuation', r"\.{3,}|…"),
    ('ellipsis', 'comparative_deixis', r"\b(?:the other one|the other ones|the former one|the latter one|another one|one of them|some of them|neither of them|either of them)\b"),
    ('sentence_boundary', 'list_or_markdown_prefix', r"^\s*(?:\d+[.)]\s+|[-*•]\s+|#{1,6}\s*|```|\|)"),
    ('sentence_boundary', 'ends_abbreviation', r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Rev|St|Jr|Sr|vs|etc)\.|(?:\b[A-Za-z]\.){2,})[\"'”’)]*\s*$"),
    ('sentence_boundary', 'lowercase_start', r"^\s*[\"'“‘(\[]*[a-z]"),
]
COMPILED = [(c, n, re.compile(p, 0 if n == 'lowercase_start' else re.I)) for c, n, p in RULES]
PUBLIC_KEYS = {'audit_id', 'dataset', 'record_id', 'doc_id', 'parent_id', 'target_id', 'original_split',
               'sources', 'summary', 'target_text', 'target_start', 'target_end',
               'position_convention', 'native_unit_index'}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def csvout(path, rows, fields=None):
    rows = list(rows)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def jsonline(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def frozen_splitter(delivery):
    """Read hash-verified local text tables with NLTK's own parameter decoder."""
    import nltk
    from nltk.tabdata import PunktDecoder
    from nltk.tokenize.punkt import PunktParameters, PunktSentenceTokenizer
    metadata = json.loads((delivery / 'resources/tokenization.json').read_text())
    assert nltk.__version__ == metadata['nltk_version'], 'Frozen NLTK version differs'
    resource = delivery / 'resources/punkt_tab_english'
    hashes = {name: sha(resource / name) for name in metadata['punkt_resource_hashes']}
    assert hashes == metadata['punkt_resource_hashes'], 'Frozen Punkt resource hash differs'
    # Equivalent decoding to load_punkt_params; these are existing local UTF-8
    # data files. Do not change NLTK security configuration or register paths.
    decoder, params = PunktDecoder(), PunktParameters()
    with (resource / 'collocations.tab').open(encoding='utf-8') as f:
        params.collocations = set(decoder.tab2tups(f))
    with (resource / 'sent_starters.txt').open(encoding='utf-8') as f:
        params.sent_starters = decoder.txt2set(f)
    with (resource / 'abbrev_types.txt').open(encoding='utf-8') as f:
        params.abbrev_types = decoder.txt2set(f)
    with (resource / 'ortho_context.tab').open(encoding='utf-8') as f:
        params.ortho_context = decoder.tab2intdict(f)
    return PunktSentenceTokenizer(params), {'nltk_version': nltk.__version__, 'resource_sha256': hashes}


def text_risks(text, summary, start, end, splitter=None):
    """Use text/positions only. Never accept labels, error types, or explanations."""
    hits = []
    for category, rule, pattern in COMPILED:
        for m in pattern.finditer(text):
            hits.append({'category': category, 'rule': rule, 'start': m.start(),
                         'end': m.end(), 'text': m.group()})
    def add(rule):
        hits.append({'category': 'sentence_boundary', 'rule': rule,
                     'start': None, 'end': None, 'text': None})
    if not isinstance(start, int) or not isinstance(end, int) or summary[start:end] != text:
        add('target_slice_mismatch')
    else:
        if start > 0 and summary[start - 1].isalnum() and text[:1].isalnum():
            add('starts_inside_word')
        if end < len(summary) and summary[end:end + 1].isalnum() and text[-1:].isalnum():
            add('ends_inside_word')
    if not re.search(r'[.!?][\s\"\u201d\u2019\u0027)\]]*$', text.strip()):
        add('missing_terminal_punctuation')
    if len(re.findall(r'\w+', text)) < 2:
        add('very_short_unit')
    for opening, closing, name in [('(', ')', 'parentheses'), ('[', ']', 'brackets'), ('“', '”', 'curly_double_quotes')]:
        if text.count(opening) != text.count(closing):
            add('unbalanced_' + name)
    if text.count('"') % 2:
        add('odd_straight_double_quotes')
    if splitter is not None and len(list(splitter.span_tokenize(text))) != 1:
        add('frozen_punkt_not_single_segment')
    return hits


def rank_id(target_id, salt):
    return hashlib.sha256((str(SEED) + ':' + salt + ':' + target_id).encode()).hexdigest()


def choose_pilot(rows, per_dataset=150):
    """Five primary sampling strata; risk categories themselves may overlap."""
    selected, allocation = {}, []
    for ds in DATASETS:
        population = [r for r in rows if r['dataset'] == ds]
        pools = {c: [r for r in population if c in r['risk_categories']] for c in CATEGORIES}
        pools['no_rule_hit'] = [r for r in population if not r['risk_categories']]
        used_parents, used = set(), set()
        # Rare strata first, so ubiquitous pronouns do not exhaust their candidates.
        order = sorted(pools, key=lambda c: (len(pools[c]), c))
        quota = per_dataset // 5
        for category in order:
            available = [r for r in pools[category] if r['target_id'] not in used]
            # Prefer distinct parent summaries; distribute over textual backgrounds.
            buckets = collections.defaultdict(list)
            for r in available:
                key = (r['domain'], r['D_bin'], r['target_bin'], str(r['generator']))
                buckets[key].append(r)
            for group in buckets.values():
                group.sort(key=lambda r: rank_id(r['target_id'], category))
            candidates = []
            keys = sorted(buckets, key=str)
            random.Random(SEED + len(category)).shuffle(keys)
            while any(buckets.values()):
                for key in keys:
                    if buckets[key]:
                        candidates.append(buckets[key].pop())
            chosen = []
            for distinct_parent in [True, False]:
                for r in candidates:
                    if len(chosen) >= quota:
                        break
                    if r['target_id'] in used or (distinct_parent and r['parent_id'] in used_parents):
                        continue
                    chosen.append(r)
                    used.add(r['target_id']); used_parents.add(r['parent_id'])
            for r in chosen:
                selected[r['target_id']] = {'primary_stratum': category, 'allocation': 'initial_quota'}
            allocation.append({'dataset': ds, 'stratum': category, 'original_pool_N': len(pools[category]),
                               'available_after_prior_strata_N': len(available), 'requested': quota,
                               'selected_initial': len(chosen)})
        remaining = sorted((r for r in population if r['target_id'] not in used),
                           key=lambda r: rank_id(r['target_id'], 'fill'))
        # Fill deficits without using gold, first from unique parents.
        for distinct_parent in [True, False]:
            for r in remaining:
                if len(used) >= per_dataset:
                    break
                if r['target_id'] in used or (distinct_parent and r['parent_id'] in used_parents):
                    continue
                category = 'no_rule_hit' if not r['risk_categories'] else r['risk_categories'][0]
                selected[r['target_id']] = {'primary_stratum': category, 'allocation': 'rare_stratum_deficit_fill'}
                used.add(r['target_id']); used_parents.add(r['parent_id'])
        assert len(used) == per_dataset
    return selected, allocation


def schema_profile(raw_dir):
    result = []
    context_key = re.compile(r'context.?depend|antecedent|referent|anaphor|standalone|decontext|ellipsis', re.I)
    for ds in DATASETS:
        counts, explanation, explicit = collections.Counter(), collections.Counter(), collections.Counter()
        root_keys, top_keys, shapes = collections.Counter(), collections.Counter(), {}
        n = 0
        def walk(value, prefix):
            if isinstance(value, dict):
                for k, v in value.items():
                    p = prefix + '.' + k
                    counts[p] += 1
                    shapes.setdefault(p, type(v).__name__)
                    if context_key.search(k):
                        explicit[p] += 1
                    if k in {'exp', 'meta', 'explanation', 'rationale', 'reason', 'comment'} and isinstance(v, str) and v.strip():
                        explanation[p] += 1
                    walk(v, p)
            elif isinstance(value, list):
                for v in value:
                    walk(v, prefix + '[]')
        with (raw_dir / (ds + '.jsonl')).open() as f:
            for line in f:
                r = json.loads(line); n += 1
                root_keys.update(r.keys())
                a = r['annotation']; top_keys.update(a.keys())
                walk(a, 'annotation')
        result.append({'dataset': ds, 'raw_records': n, 'root_keys': sorted(root_keys),
                       'native_annotation_top_keys': sorted(top_keys), 'nested_field_occurrences': dict(counts),
                       'nested_field_types_first_observed': shapes, 'explicit_dependency_key_matches': dict(explicit),
                       'nonempty_explanation_field_occurrences': dict(explanation),
                       'scope_note': 'Field occurrence counts are not sentence counts; machine subfields are not human rationales.'})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    project, out = args.project.resolve(), args.output.resolve()
    delivery = project / 'data/annotation_tracks_v1_20261011'
    raw_dir = project / 'data/datasets_raw_20261008'
    if out.exists():
        raise SystemExit('Refusing to overwrite existing audit output: ' + str(out))
    assert out != delivery and delivery not in out.parents
    for sub in ['reports', 'review', 'admin', 'restricted_gold', 'code', 'provenance']:
        (out / sub).mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out / 'code/audit_context_dependency_phase1.py')
    protected = [raw_dir / (ds + '.jsonl') for ds in DATASETS]
    protected += [delivery / x for x in ['inputs/summary.jsonl', 'inputs/sentence.jsonl',
                    'indexes/sentence_gold_and_strata.jsonl', 'indexes/paired_parents.jsonl',
                    'views/sentence_candidates.jsonl', 'resources/tokenization.json']]
    before = {str(p): sha(p) for p in protected}
    dump(out / 'provenance/protected_hashes_before.json', before)
    print('PROTECTED_HASHES_RECORDED', flush=True)
    splitter, tokenizer_provenance = frozen_splitter(delivery)
    dump(out / 'provenance/tokenizer.json', tokenizer_provenance)
    dump(out / 'reports/native_schema_profile.json', schema_profile(raw_dir))
    rows, corpus, parent_counts, rules, overlaps = [], collections.Counter(), collections.defaultdict(set), collections.Counter(), collections.Counter()
    with (out / 'admin/all_target_risk_flags.jsonl').open('w') as flags, (delivery / 'views/sentence_candidates.jsonl').open() as source:
        for line in source:
            r = json.loads(line)
            if r['dataset'] not in DATASETS or r['status'] != 'eligible':
                continue
            ds, tid = r['dataset'], r['target_id']
            hits = text_risks(r['target_text'], r['summary'], r['start'], r['end'], splitter)
            categories = sorted({h['category'] for h in hits})
            features = {k: r.get(k) for k in ['dataset', 'record_id', 'parent_id', 'target_id', 'source_group_id', 'domain',
                                             'D_bin', 'target_bin', 'generator', 'native_unit_index']}
            features.update({'risk_categories': categories, 'rule_ids': sorted({h['rule'] for h in hits}),
                             'risk_hits': hits, 'review_status': 'pending_semantic_audit',
                             'automatic_exclusion': False})
            jsonline(flags, features); rows.append(features)
            corpus[ds] += 1; parent_counts[ds].add(r['parent_id'])
            overlaps[(ds, '|'.join(categories) or 'no_rule_hit')] += 1
            for rule in set(h['rule'] for h in hits):
                rules[(ds, rule)] += 1
    assert dict(corpus) == EXPECTED, dict(corpus)
    assert len({r['target_id'] for r in rows}) == 45924
    print('TEXT_SCAN_COMPLETE', dict(corpus), flush=True)
    summary = []
    for ds in DATASETS:
        selected_rows = [r for r in rows if r['dataset'] == ds]
        item = {'dataset': ds, 'N': corpus[ds], 'parent_count': len(parent_counts[ds])}
        for category in CATEGORIES:
            n = sum(category in r['risk_categories'] for r in selected_rows)
            item[category + '_N'] = n; item[category + '_pct'] = round(n * 100 / corpus[ds], 4)
        any_n = sum(bool(r['risk_categories']) for r in selected_rows)
        item.update({'any_risk_N': any_n, 'any_risk_pct': round(any_n * 100 / corpus[ds], 4),
                     'no_rule_hit_N': corpus[ds] - any_n,
                     'overlap_2plus_N': sum(len(r['risk_categories']) >= 2 for r in selected_rows)})
        summary.append(item)
    csvout(out / 'reports/risk_summary.csv', summary)
    csvout(out / 'reports/risk_overlap.csv', [{'dataset': ds, 'risk_combination': cat, 'N': n} for (ds, cat), n in sorted(overlaps.items())])
    csvout(out / 'reports/rule_hit_counts.csv', [{'dataset': ds, 'rule': rule, 'N': n} for (ds, rule), n in sorted(rules.items())])
    selected, allocation = choose_pilot(rows)
    assert len(selected) == 600
    csvout(out / 'admin/sampling_allocation.csv', allocation)
    row_lookup = {r['target_id']: r for r in rows}
    ids = sorted(selected, key=lambda tid: rank_id(tid, 'blind_order'))
    audit_ids = {tid: 'CTX1-' + str(i + 1).zfill(4) for i, tid in enumerate(ids)}
    pilot, gold, queue = {}, [], []
    with (delivery / 'views/sentence_candidates.jsonl').open() as source:
        for line in source:
            r = json.loads(line); tid = r['target_id']
            if tid not in selected:
                continue
            assert r['summary'][r['start']:r['end']] == r['target_text']
            payload = {'audit_id': audit_ids[tid], 'dataset': r['dataset'], 'record_id': r['record_id'], 'doc_id': r['doc_id'],
                       'parent_id': r['parent_id'], 'target_id': tid, 'original_split': r['split'],
                       'sources': r['sources'], 'summary': r['summary'], 'target_text': r['target_text'],
                       'target_start': r['start'], 'target_end': r['end'], 'position_convention': 'Unicode codepoints; [start,end)',
                       'native_unit_index': r['native_unit_index']}
            assert set(payload) == PUBLIC_KEYS
            pilot[tid] = payload
            # These annotation objects must never be joined into review inputs.
            gold.append({'audit_id': audit_ids[tid], 'target_id': tid, 'dataset': r['dataset'],
                         'gold': r['gold'], 'parent_gold': r['parent_gold'], 'native_annotation': r['native_annotation'],
                         'native_error_types': r['native_error_types'], 'span_ids': r.get('span_ids', [])})
            queue.append({'audit_id': audit_ids[tid], 'target_id': tid, 'dataset': r['dataset'],
                          'dependency_decision': '', 'dependency_kind': '', 'D_target_interpretation': '',
                          'S_context_effect': '', 'supporting_text': '', 'reviewer': '', 'review_status': 'pending'})
    assert set(pilot) == set(selected)
    with (out / 'review/pilot_inputs_gold_blind.jsonl').open('w') as f:
        for tid in ids:
            jsonline(f, pilot[tid])
    with (out / 'restricted_gold/pilot_gold.jsonl').open('w') as f:
        for r in sorted(gold, key=lambda r: r['audit_id']):
            jsonline(f, r)
    csvout(out / 'review/pilot_review_queue.csv', sorted(queue, key=lambda r: r['audit_id']))
    csvout(out / 'admin/pilot_selection.csv', [{'audit_id': audit_ids[tid], 'target_id': tid,
           'dataset': row_lookup[tid]['dataset'], **selected[tid],
           'risk_categories': '|'.join(row_lookup[tid]['risk_categories']),
           'rule_ids': '|'.join(row_lookup[tid]['rule_ids'])} for tid in ids])
    # Current native error explanations are privileged post-review evidence only.
    explanation_counts = collections.Counter()
    with (out / 'restricted_gold/native_explanation_links.jsonl').open('w') as f:
        for ds in DATASETS:
            with (raw_dir / (ds + '.jsonl')).open() as source:
                for line_number, line in enumerate(source, 1):
                    r = json.loads(line)
                    pid = ds + '::line:' + str(line_number).zfill(6) + '::' + str(r['record_id'])
                    units = r['annotation'].get('labels' if ds == 'RAGTruth-Summary' else 'sentences', [])
                    if not isinstance(units, list):
                        continue
                    for i, unit in enumerate(units):
                        if not isinstance(unit, dict):
                            continue
                        field = 'meta' if ds == 'RAGTruth-Summary' else 'exp'
                        explanation = unit.get(field)
                        if isinstance(explanation, str) and explanation.strip():
                            explanation_counts[ds] += 1
                            jsonline(f, {'dataset': ds, 'parent_id': pid, 'native_unit_or_span_index': i,
                                         'field': field, 'explanation': explanation,
                                         'note': 'May disclose factual gold; not a context-dependency label.'})
    dump(out / 'reports/native_human_explanation_counts.json', dict(explanation_counts))
    after = {str(p): sha(p) for p in protected}
    assert before == after, 'Protected input mutation detected'
    dump(out / 'provenance/protected_hashes_after.json', after)
    validation = {'status': 'PASS', 'version': VERSION, 'seed': SEED, 'population_N': len(rows),
                  'dataset_N': dict(corpus), 'pilot_N': len(pilot), 'pilot_dataset_N': dict(collections.Counter(p['dataset'] for p in pilot.values())),
                  'pilot_positions_exact': True, 'pilot_gold_keys_absent': True, 'sampling_uses_gold': False,
                  'protected_files_unchanged': len(protected), 'automatic_exclusions': 0,
                  'verifier_calls': 0, 'semantic_dependency_adjudication_completed': False,
                  'python': platform.python_version(), 'risk_definition': 'Overlapping lexical/structural screening signals, not confirmed dependence.'}
    dump(out / 'VALIDATION.json', validation)
    dump(out / 'rules.json', {'version': VERSION, 'rules': [{'category': c, 'rule': n, 'regex': p} for c, n, p in RULES],
          'structural_checks': ['exact_slice', 'word_boundary', 'terminal_punctuation', 'short_unit',
                                'bracket_and_quote_balance', 'frozen_punkt_segment_count'],
          'limitations': ['No semantic coreference resolution.', 'No rule hit does not imply independence.',
                         'Quotes, demonstratives, initial conjunctions and abbreviations have expected false positives.',
                         'Ellipsis is not exhaustively identifiable by these lexical patterns.']})
    print('PHASE1_PASS', json.dumps(validation), flush=True)


if __name__ == '__main__':
    main()
