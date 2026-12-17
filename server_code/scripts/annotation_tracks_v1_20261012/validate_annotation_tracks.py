#!/usr/bin/env python3
"""Independently inspect materialized views against raw files and frozen protocol."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def load(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def record_hash(r):
    return hashlib.sha256(json.dumps(r,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def norm(s):
    return ''.join(c for c in (s or '') if not c.isspace())


def validate(root):
    manifest=json.loads((root/'manifest.json').read_text())
    checks=collections.Counter()
    def check(value,name):
        if not value: raise AssertionError(name)
        checks[name]+=1
    for name,meta in manifest['files'].items():
        p=root/name
        check(p.is_file() and sha(p)==meta['sha256'],'artifact_hash_matches_manifest')
    raw_root=Path(manifest['raw_root'])
    raws={}
    for ds,h in manifest['raw_hashes'].items():
        p=raw_root/(ds+'.jsonl')
        check(sha(p)==h,'raw_file_hash_unchanged')
        for line_number,r in enumerate(load(p),1):
            pid=ds+'::line:'+str(line_number).zfill(6)+'::'+str(r['record_id'])
            check(pid not in raws,'raw_unique_parent_id')
            raws[pid]=r
    registry={}
    for row in load(root/'views'/'registry.jsonl'):
        raw,derived=row['raw'],row['derived'];pid=derived['parent_id']
        check(pid not in registry,'registry_unique_parent_id')
        check(raw==raws[pid],'raw_D_S_and_annotation_exactly_preserved')
        check(record_hash(raw)==derived['raw_record_sha256'],'parsed_raw_record_hash_matches')
        check(derived['source_count']==len(raw['sources'] or []),'source_count_correct')
        registry[pid]=derived
    check(set(raws)==set(registry),'all_raw_records_have_registry_disposition')
    dispositions=list(load(root/'indexes'/'record_disposition.jsonl'))
    check(len(dispositions)==len(raws) and {r['parent_id'] for r in dispositions}==set(raws),'all_records_have_exactly_one_disposition')
    check(sum(r['dataset']=='UniSumEval' and r['reason']==['generation_failed'] and r['gold'] is None for r in dispositions)==197,'all_197_generation_failures_excluded')
    targets={};parent_targets=collections.defaultdict(list)
    for t in load(root/'views'/'sentence_candidates.jsonl'):
        tid,pid=t['id'],t['parent_id'];raw=raws[pid]
        check(tid not in targets,'unique_target_id')
        check(t['sources']==raw['sources'] and t['summary']==raw['summary'],'target_D_and_full_S_preserved')
        if t['start'] is not None:
            check(0<=t['start']<t['end']<=len(raw['summary']),'target_character_range_valid')
            check(raw['summary'][t['start']:t['end']]==t['target_text'],'target_range_slices_exact_text')
            check(norm(t['target_text'])==norm(t['native_text']),'target_and_native_text_whitespace_equivalent')
        if t['gold']:
            check(t['status']=='eligible' and not t['reason'],'binary_target_has_no_unresolved_reasons')
            check(t['start'] is not None and t['gold'] in ['Supported','Unsupported'],'binary_target_is_located')
        ds=raw['dataset'];i=t['native_unit_index'];a=raw['annotation']
        if ds=='UniSumEval':
            check(t['native_annotation']['sentence']==a['sentences'][i] and t['native_annotation']['fact_verification_label']==a['fact_verification_label'][i] and t['native_annotation']['fact_verification_error_type']==a['fact_verification_error_type'][i],'Uni_native_unit_exact')
            expected={0:'Supported',1:'Unsupported'}.get(a['fact_verification_label'][i])
        elif ds=='TofuEval':
            check(t['native_annotation']==a['sentences'][i],'Tofu_native_unit_exact')
            expected={'yes':'Supported','no':'Unsupported'}.get(a['sentences'][i]['sent_label'])
        elif ds=='DiverseSumm-LongFormFact':
            check(t['native_annotation']=={'summary_sentence':a['summary_sentence'][i],'faithfulness_sentence':a['faithfulness_sentence'][i]},'Diverse_native_unit_exact')
            expected={1:'Supported',0:'Unsupported'}.get(a['faithfulness_sentence'][i])
        elif ds=='DiaSumFact':
            check(t['native_annotation']==a['sentences'][i],'Dia_native_unit_exact')
            types=[e['error_class'] for e in a['sentences'][i]['annotation']]
            expected='Unsupported' if any(x!='No Error' for x in types) else 'Supported' if types else None
        elif ds=='VeriGray':
            check(t['native_annotation']==a['sentences'][i],'Veri_native_annotation_and_old_range_exact')
            state=a['sentences'][i]['annotation'].casefold()
            expected='Supported' if state in ['explicitly-supported','implicitly-supported'] else 'Unsupported' if state in ['contradicting','fabricated','out-dependent'] else None
            check(t['native_state_raw']==a['sentences'][i]['annotation'] and t['native_state_canonical'].casefold()==state,'Veri_state_alias_preserves_raw_spelling')
        else:expected=None
        if t['gold'] and ds!='RAGTruth-Summary':check(t['gold']==expected,'sentence_gold_native_direction_correct')
        targets[tid]={k:v for k,v in t.items() if k not in ['sources','summary']}
        parent_targets[pid].append(targets[tid])
    spans=list(load(root/'review'/'rag_span_audit.jsonl'))
    check(len(spans)==2072,'all_2072_RAG_spans_preserved')
    for s in spans:
        raw=raws[s['parent_id']];native=s['native'];start,end=native['start'],native['end']
        check(raw['summary'][start:end]==native['text'],'RAG_span_text_and_range_exact')
        check(native in raw['annotation']['labels'],'RAG_span_native_payload_preserved')
        overlaps=[t for t in parent_targets[s['parent_id']] if max(start,t['start'])<min(end,t['end'])]
        check({t['id'] for t in overlaps}==set(s['overlap_target_ids']),'RAG_overlap_recomputed')
        if s['cross_sentence']:
            check(all(t['gold'] is None for t in overlaps),'RAG_cross_sentence_not_mechanically_labelled')
        if native.get('implicit_true'):
            check(registry[s['parent_id']]['gold']=='Unsupported','implicit_true_strict_D_boundary')
    for pid,r in registry.items():
        raw=raws[pid];ds=raw['dataset'];a=raw['annotation']
        if ds=='AggreFact':check(r['gold']=={'0':'Unsupported','1':'Supported'}[str(a['label'])],'Agg_native_summary_label_direction')
        if ds in ['SummEval','LongEval','ExtEval']:check(r['gold'] is None and r['status']=='specialized','no_binary_gold_in_specialized_resources')
        if ds=='RAGTruth-Summary':
            check(r['native_unit_count']==len(a['labels']) and r['native_annotation_unit_kind']=='error_span','RAG_native_annotation_units_count_spans_not_sentences')
            if a['labels']:check(r['gold']=='Unsupported','RAG_error_implies_summary_Unsupported')
    pairs=list(load(root/'indexes'/'paired_parents.jsonl'))
    for pair in pairs:
        pid=pair['parent_id'];raw=raws[pid]
        ts=[targets[i] for i in pair['all_target_ids']]
        check(set(pair['target_ids'])=={t['id'] for t in ts if t['gold']},'paired_target_IDs_complete')
        check(norm(''.join(t['target_text'] for t in ts))==norm(raw['summary']),'paired_sentence_units_reconstruct_complete_summary')
        check(all(t['gold'] or t['non_factual'] for t in ts),'paired_all_targets_labelled_or_native_no_fact')
        check(registry[pid]['gold']==('Unsupported' if any(t['gold']=='Unsupported' for t in ts) else 'Supported'),'paired_A_equals_aggregation_of_native_B')
    for level in ['summary','sentence']:
        permitted={'parent_id','dataset','sources','summary'} if level=='summary' else {'target_id','parent_id','dataset','sources','summary','target_start','target_end','target_text','marked_summary'}
        inputs=list(load(root/'inputs'/(level+'.jsonl')))
        ids=[]
        for r in inputs:
            check(set(r)==permitted,'verifier_inputs_have_only_whitelisted_fields')
            raw=raws[r['parent_id']]
            check(r['sources']==raw['sources'] and r['summary']==raw['summary'],'verifier_inputs_preserve_D_full_S')
            if level=='sentence':
                s,e=r['target_start'],r['target_end']
                check(r['marked_summary']==raw['summary'][:s]+'<TARGET>'+raw['summary'][s:e]+'</TARGET>'+raw['summary'][e:],'target_markers_use_exact_offsets')
                ids.append(r['target_id'])
            else:ids.append(r['parent_id'])
        check(len(ids)==len(set(ids)),'model_inputs_no_redundant_IDs')
        expected={pid for pid,r in registry.items() if r['gold']} if level=='summary' else {tid for tid,t in targets.items() if t['gold'] or(t['non_factual'] and t['start'] is not None and all(x=='native_no_fact' for x in t['reason']))}
        check(set(ids)==expected,'model_inputs_cover_eligible_and_required_NoFact_targets')
    mapping={(r['dataset'],r['native_type']):r for r in csv.DictReader((root/'protocol'/'error_type_mapping.csv').open(encoding='utf-8-sig'))}
    events=list(load(root/'indexes'/'error_events.jsonl'))
    for event in events:
        ds,nt=event['dataset'],event['native_type']
        check((ds,nt) in mapping,'every_error_type_registered')
        m=mapping[(ds,nt)]
        check(event['unified_grounding_types']==([m['unified_grounding_type']] if m['unified_grounding_type'] else []),'grounding_mapping_exact_frozen_dictionary')
        check(event['unified_semantic_types']==([m['unified_semantic_type']] if m['unified_semantic_type'] else []),'semantic_mapping_exact_frozen_dictionary')
        if ds=='DiaSumFact':check(not event['unified_grounding_types'],'Dia_intrinsic_extrinsic_not_used_to_invent_grounding')
    for level in ['summary','sentence']:
        ids=set()
        for m in load(root/'indexes'/('error_'+level+'_memberships.jsonl')):
            key=(m['dataset'],m['kind'],m['group'],m['id'])
            check(key not in ids,'error_membership_unique_within_group')
            ids.add(key)
            r=registry[m['id']] if level=='summary' else targets[m['id']]
            check(r['gold']==m['gold'],'error_membership_uses_own_level_gold')
            if m['role']=='positive_control':check(r['gold']=='Supported','error_controls_are_Supported_at_same_level')
            else:
                field={'native':'native_error_types','common': 'unified_grounding_types' if m['group'] in ['source_conflict','unsupported_addition'] else 'unified_semantic_types','native_only':'native_only_types'}[m['kind']]
                check(r['gold']=='Unsupported' and m['group'] in r[field],'type_negative_has_reliable_own_type')
    long=list(load(root/'specialized'/'LongEval_unit_positions.jsonl'))
    check(sum(u['position_status']=='ambiguous' for u in long)==17,'all_17_LongEval_multi_matches_preserved_as_ambiguous')
    check(all(u['gold'] is None for u in long),'LongEval_no_guessed_binary_gold')
    report={'status':'PASS','checks':dict(checks),'raw_records':len(raws),'sentence_candidates':len(targets),
            'paired_parents':len(pairs),'RAG_spans':len(spans),'LongEval_units':len(long),
            'no_verifier_executed':True,'limitations':['Automatic text boundary screening does not prove grammatical or semantic completeness. Flagged cases remain excluded pending review.','Assistant case review is not new expert factual annotation.','No model scores, quality rankings, latency, or measured cost produced.']}
    (root/'reports'/'independent_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (root/'VALIDATED').write_text('Independent integrity validation PASS; not a verifier evaluation result.\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    validate(parser.parse_args().root)
