#!/usr/bin/env python3
"""Supplement native diagnostics and verify the delivered dimension indexes."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def load(path):
    with path.open() as f:
        for line in f:yield json.loads(line)


def savecsv(path,rows):
    rows=list(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['empty']);w.writeheader();w.writerows(rows)


def quantile(values,p):
    values=sorted(v for v in values if v is not None)
    if not values:return None
    x=(len(values)-1)*p;i=int(x);j=min(i+1,len(values)-1)
    return values[i]+(values[j]-values[i])*(x-i)


def main(root):
    assert (root/'VALIDATED').exists()
    assert not (root/'reports/delivery_index_validation.json').exists(),'delivery audit already exists'
    copies=collections.defaultdict(list);native=collections.Counter();ext_examples={}
    summaries={};targets={};registry={}
    rare_extractors=[]
    for row in load(root/'views/registry.jsonl'):
        r,d=row['raw'],row['derived'];registry[d['id']]=d
        if d['copy']:
            for metric in ['coverage','density','novel_bigram_ratio']:
                copies[(r['dataset'],'summary','raw_all',metric)].append(d['copy'][metric])
        if d['gold']:summaries[d['id']]=d
        if r['dataset']=='SummEval':
            for annotation in r['annotation']['expert_annotations']:
                native[('SummEval','expert_consistency',str(annotation['consistency']))]+=1
            for annotation in r['annotation']['turker_annotations']:
                native[('SummEval','crowd_consistency',str(annotation['consistency']))]+=1
        if r['dataset']=='ExtEval':
            for field in ['incorrect_coref','incomplete_coref','incorrect_discourse','incomplete_discourse','misleading1','misleading2']:
                value=str(r['annotation'][field]);native[('ExtEval',field,value)]+=1
                if value.casefold()=='yes' and field not in ext_examples:
                    ext_examples[field]={'field':field,'parent_id':d['id'],'summary':r['summary'],
                                         'native_annotation':json.dumps(r['annotation'],ensure_ascii=False),
                                         'strict_gold':'not_constructed'}
        if r['dataset']=='LongEval':
            for unit in r['annotation']['fine_units']:
                for vote in unit['votes']:native[('LongEval','native_fine_unit_vote',str(vote['label']))]+=1
        if r['dataset']=='AggreFact' and d['generation_mode']=='extractive' and d['gold']=='Unsupported':
            rare_extractors.append({'parent_id':d['id'],'generator':r['generator'],'gold':d['gold'],
                                    'native':r['annotation'],'summary':r['summary'],
                                    'interpretation':'Native binary label retained; single negative cannot support mechanism quality ranking.'})
    for r in load(root/'indexes/sentence_gold_and_strata.jsonl'):
        if r['gold']:targets[r['id']]=r
        if r['copy']:
            for metric in ['coverage','density','novel_bigram_ratio']:
                copies[(r['dataset'],'sentence','binary_eligible',metric)].append(r['copy'][metric])
    savecsv(root/'reports/copy_statistics_including_ExtEval.csv',[
        {'dataset':ds,'level':level,'population':population,'measure':metric,'N':sum(v is not None for v in values),
         **{name:quantile(values,p) for name,p in [('min',0),('P25',.25),('median',.5),('P75',.75),('P95',.95),('max',1)]}}
        for (ds,level,population,metric),values in sorted(copies.items())])
    savecsv(root/'reports/specialized_native_label_counts.csv',[
        {'dataset':ds,'native_field':field,'native_value':value,'N':n,'binary_conversion':'none'}
        for (ds,field,value),n in sorted(native.items())])
    savecsv(root/'reports/ExtEval_real_problem_examples.csv',ext_examples.values())
    (root/'review/rare_extractive_negative.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rare_extractors))
    dimensions=collections.Counter();seen=set()
    for r in load(root/'indexes/dimension_eligibility.jsonl'):
        key=r['level'],r['id'],r['dimension']
        assert key not in seen;seen.add(key)
        gold=summaries if r['level']=='summary' else targets
        if r['primary_eligible']:
            assert r['id'] in gold and r['dataset_role']=='primary'
            dimensions[(r['dimension'],r['level'])]+=1
        if r['mechanism_comparison_eligible']:
            g=gold[r['id']]
            assert g['summary_origin']=='model' and g['generation_mode'] in ['extractive','abstractive']
    assert dimensions[('dimension1','summary')]==19701
    assert dimensions[('dimension1','sentence')]==45924
    assert len(seen)==4*(sum(d['dataset'] not in ['SummEval','LongEval','ExtEval'] for d in registry.values())+50063)
    real=list(csv.DictReader((root/'reports/error_type_real_examples.csv').open(encoding='utf-8-sig')))
    formal=[r for r in real if r['dataset']!='VeriGray']
    assert len(formal)==21 and len({(r['dataset'],r['native_type']) for r in formal})==21
    bundle=list(load(root/'review/case_bundle.jsonl'))
    assert len(bundle)==70 and len({r['derived']['id'] for r in bundle})==70
    assert len({r['raw']['dataset'] for r in bundle})==10
    for r in bundle:assert r['derived']==registry[r['derived']['id']]
    report={'status':'PASS','dimension_index_rows':len(seen),'primary_memberships':{'|'.join(k):v for k,v in dimensions.items()},
            'formal_native_error_examples':21,'case_bundle_parents':70,'case_bundle_datasets':10,
            'specialized_native_counts_preserved':True,'ExtEval_copy_statistics_included':True,
            'no_verifier_executed':True,'limitations':['Native problem fields and votes are descriptive, not new strict binary ground truth.']}
    (root/'reports/delivery_index_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
