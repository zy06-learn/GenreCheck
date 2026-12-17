#!/usr/bin/env python3
"""Independently check audit artifacts and their unchanged source data."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

EXPECTED = {'RAGTruth-Summary': 30126, 'UniSumEval': 8098,
            'TofuEval': 4931, 'DiverseSumm-LongFormFact': 2769}
CATEGORIES = ['pronoun_reference', 'cross_sentence_link', 'ellipsis', 'sentence_boundary']
REVIEW_KEYS = {'audit_id', 'dataset', 'record_id', 'doc_id', 'parent_id', 'target_id',
               'original_split', 'sources', 'summary', 'target_text', 'target_start',
               'target_end', 'position_convention', 'native_unit_index'}


def records(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    args = p.parse_args()
    root, project = args.audit, args.project
    destination = root / 'INDEPENDENT_VALIDATION.json'
    assert not destination.exists(), 'Do not overwrite a validation result'
    flags = {r['target_id']: r for r in records(root / 'admin/all_target_risk_flags.jsonl')}
    assert len(flags) == 45924
    assert dict(collections.Counter(r['dataset'] for r in flags.values())) == EXPECTED
    pilot_rows = list(records(root / 'review/pilot_inputs_gold_blind.jsonl'))
    pilot = {r['target_id']: r for r in pilot_rows}
    assert len(pilot) == len(pilot_rows) == 600
    assert len({r['audit_id'] for r in pilot_rows}) == 600
    assert dict(collections.Counter(r['dataset'] for r in pilot_rows)) == {ds: 150 for ds in EXPECTED}
    assert all(set(r) == REVIEW_KEYS for r in pilot_rows)
    # Validation reads the separate gold file without printing or merging it
    # into any review artifact.
    gold = {r['target_id']: r for r in records(root / 'restricted_gold/pilot_gold.jsonl')}
    assert set(gold) == set(pilot)
    counts, checked = collections.Counter(), set()
    for r in records(project / 'data/annotation_tracks_v1_20261011/views/sentence_candidates.jsonl'):
        if r['dataset'] not in EXPECTED or r['status'] != 'eligible':
            continue
        tid, text = r['target_id'], r['target_text']
        assert tid not in checked; checked.add(tid)
        assert r['summary'][r['start']:r['end']] == text
        f = flags[tid]
        assert f['automatic_exclusion'] is False
        assert f['review_status'] == 'pending_semantic_audit'
        assert set(f['risk_categories']) == {h['category'] for h in f['risk_hits']}
        for hit in f['risk_hits']:
            if hit['start'] is not None:
                assert text[hit['start']:hit['end']] == hit['text']
        counts[(r['dataset'], 'N')] += 1
        for cat in CATEGORIES:
            counts[(r['dataset'], cat + '_N')] += cat in f['risk_categories']
        counts[(r['dataset'], 'any_risk_N')] += bool(f['risk_categories'])
        counts[(r['dataset'], 'no_rule_hit_N')] += not f['risk_categories']
        counts[(r['dataset'], 'overlap_2plus_N')] += len(f['risk_categories']) >= 2
        if tid in pilot:
            review, g = pilot[tid], gold[tid]
            for key in ['dataset', 'record_id', 'doc_id', 'parent_id', 'sources', 'summary', 'target_text', 'native_unit_index']:
                assert review[key] == r[key], (tid, key)
            assert review['target_start'] == r['start'] and review['target_end'] == r['end']
            assert review['original_split'] == r['split'] and review['audit_id'] == g['audit_id']
            for key in ['gold', 'parent_gold', 'native_annotation', 'native_error_types']:
                assert g[key] == r[key]
            assert g['span_ids'] == r.get('span_ids', [])
    assert checked == set(flags)
    for row in csv.DictReader((root / 'reports/risk_summary.csv').open(encoding='utf-8-sig')):
        ds, n = row['dataset'], int(row['N'])
        for key in ['N', 'any_risk_N', 'no_rule_hit_N', 'overlap_2plus_N'] + [c + '_N' for c in CATEGORIES]:
            assert int(row[key]) == counts[(ds, key)]
        for cat in CATEGORIES + ['any_risk']:
            assert float(row[cat + '_pct']) == round(counts[(ds, cat + '_N')] * 100 / n, 4)
    parent_pilot = collections.defaultdict(list)
    for r in pilot_rows:
        parent_pilot[r['parent_id']].append(r)
    native_checked = set()
    for ds in EXPECTED:
        for line_num, r in enumerate(records(project / 'data/datasets_raw_20261008' / (ds + '.jsonl')), 1):
            pid = ds + '::line:' + str(line_num).zfill(6) + '::' + str(r['record_id'])
            for review in parent_pilot.get(pid, []):
                assert all(review[k] == r[k] for k in ['dataset', 'record_id', 'doc_id', 'sources', 'summary'])
                assert review['original_split'] == r['split']
                native_checked.add(review['target_id'])
    assert native_checked == set(pilot)
    queue = list(csv.DictReader((root / 'review/pilot_review_queue.csv').open(encoding='utf-8-sig')))
    assert len(queue) == 600 and {r['target_id'] for r in queue} == set(pilot)
    assert all(r['review_status'] == 'pending' and r['dependency_decision'] == '' for r in queue)
    selection = list(csv.DictReader((root / 'admin/pilot_selection.csv').open(encoding='utf-8-sig')))
    assert len(selection) == 600 and {r['target_id'] for r in selection} == set(pilot)
    for r in selection:
        cat, f = r['primary_stratum'], flags[r['target_id']]
        assert (not f['risk_categories']) if cat == 'no_rule_hit' else cat in f['risk_categories']
    before = json.loads((root / 'provenance/protected_hashes_before.json').read_text())
    after = json.loads((root / 'provenance/protected_hashes_after.json').read_text())
    assert before == after
    assert all(digest(Path(path)) == value for path, value in before.items())
    tokenizer = json.loads((root / 'provenance/tokenizer.json').read_text())
    resource = project / 'data/annotation_tracks_v1_20261011/resources/punkt_tab_english'
    assert all(digest(resource / name) == value for name, value in tokenizer['resource_sha256'].items())
    result = {'status': 'PASS', 'all_target_positions_and_rule_offsets_checked': 45924,
              'risk_count_and_rate_reconciliation': True, 'pilot_unique_N': 600,
              'pilot_exact_native_D_S_ID_split_matches': 600, 'strict_review_field_whitelist': True,
              'separate_gold_one_to_one_and_unchanged': True, 'queue_pending_N': 600,
              'protected_live_files_hash_matched': len(before), 'frozen_resource_files_hash_matched': 4,
              'automatic_exclusions': 0, 'semantic_adjudication_completed': False}
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
