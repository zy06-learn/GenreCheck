#!/usr/bin/env python3
"""Build the approved dual-level data views; never run a verifier or modify raw data."""
import argparse
import bisect
import collections
import csv
import functools
import hashlib
import itertools
import json
import platform
import re
import shutil
import sys
import time
from pathlib import Path

import nltk
import tiktoken
from nltk.tokenize.punkt import PunktTokenizer

VERSION = 'annotation_tracks_v1_20261012'
DATASETS = ['AggreFact', 'RAGTruth-Summary', 'UniSumEval', 'TofuEval',
            'DiaSumFact', 'DiverseSumm-LongFormFact', 'VeriGray',
            'SummEval', 'ExtEval', 'LongEval']
A_MAIN = {'AggreFact', 'RAGTruth-Summary', 'UniSumEval', 'TofuEval', 'DiverseSumm-LongFormFact'}
B_MAIN = A_MAIN - {'AggreFact'}
ERROR_MAIN = {'RAGTruth-Summary', 'UniSumEval', 'TofuEval', 'DiaSumFact'}
SPECIAL = {'SummEval', 'ExtEval', 'LongEval'}
URLS = {
    'AggreFact': 'https://github.com/Liyan06/AggreFact',
    'RAGTruth-Summary': 'https://github.com/ParticleMedia/RAGTruth',
    'UniSumEval': 'https://aclanthology.org/2024.findings-emnlp.227/',
    'TofuEval': 'https://aclanthology.org/2024.naacl-long.251/',
    'DiaSumFact': 'https://aclanthology.org/2023.acl-long.377/',
    'DiverseSumm-LongFormFact': 'https://aclanthology.org/2025.naacl-long.442/',
    'VeriGray': 'https://arxiv.org/abs/2510.21118',
    'SummEval': 'https://github.com/Yale-LILY/SummEval',
    'ExtEval': 'https://aclanthology.org/2023.acl-long.120/',
    'LongEval': 'https://github.com/martiansideofthemoon/longeval-summarization',
}
WORD_PATTERN = r"\w+(?:['’]\w+)*|[^\w\s]"
WORD_RE = re.compile(WORD_PATTERN, re.UNICODE)
ENC = None
PUNKT = None


def dumps(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def digest(x):
    return hashlib.sha256(dumps(x).encode()).hexdigest()


def parent_id(dataset, record_id, line_number):
    # Released IDs can repeat (e.g. multiple FactCC candidates with missing generator).
    return dataset+'::line:'+str(line_number).zfill(6)+'::'+str(record_id)


def filehash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def jsonfile(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def writecsv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else ['empty'])
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


@functools.lru_cache(maxsize=50000)
def tokens(text):
    return len(ENC.encode_ordinary(text or ''))


def words(text):
    return WORD_RE.findall((text or '').casefold())


@functools.lru_cache(maxsize=3000)
def source_index(sources):
    docs = [words(s) for s in sources]
    index = collections.defaultdict(list)
    bigrams = set()
    for di, doc in enumerate(docs):
        for i, word in enumerate(doc):
            index[word].append((di, i))
        bigrams.update(zip(doc, doc[1:]))
    return docs, index, bigrams


def copying(sources, text):
    """NEWSROOM greedy maximal fragments, with frozen analysis tokenization."""
    ws = words(text)
    if not ws:
        return {'word_count': 0, 'coverage': None, 'density': None,
                'novel_bigram_ratio': None, 'full_source_match': None, 'fragments': []}
    docs, index, bigrams = source_index(tuple(sources))
    i, lengths = 0, []
    while i < len(ws):
        best = 0
        for di, start in index.get(ws[i], []):
            doc, length = docs[di], 1
            while i + length < len(ws) and start + length < len(doc) and ws[i + length] == doc[start + length]:
                length += 1
            best = max(best, length)
        if best:
            lengths.append(best)
        i += max(best, 1)
    return {'word_count': len(ws), 'coverage': sum(lengths) / len(ws),
            'density': sum(x*x for x in lengths) / len(ws),
            'novel_bigram_ratio': sum(x not in bigrams for x in zip(ws, ws[1:])) / (len(ws)-1) if len(ws)>1 else None,
            'full_source_match': lengths == [len(ws)], 'fragments': lengths}


def normalized(text):
    return ''.join(c for c in (text or '') if not c.isspace())


def occurrences(text, sub):
    if not sub:
        return []
    out, pos = [], 0
    while True:
        pos = text.find(sub, pos)
        if pos < 0:
            return out
        out.append(pos)
        pos += 1


def align_units(summary, units):
    """Text-only alignment. Full ordered reconstruction resolves repeated sentences."""
    indices = [i for i, c in enumerate(summary) if not c.isspace()]
    ns = normalized(summary)
    nu = [normalized(u) for u in units]
    complete = bool(ns and all(nu) and ''.join(nu) == ns)
    positions, cursor = [], 0
    for unit in nu:
        if complete:
            hit, method = cursor, 'complete_ordered_whitespace_sequence'
            cursor += len(unit)
        else:
            hits = occurrences(ns, unit)
            hit = hits[0] if len(hits) == 1 else None
            method = 'unique_whitespace_match' if hit is not None else 'unresolved'
        positions.append((indices[hit], indices[hit+len(unit)-1]+1, method)
                         if hit is not None and unit else (None, None, 'unresolved'))
    return positions, complete


def boundary_reasons(text):
    reasons = []
    if not text or not re.search(r'[^\W\d_]', text):
        reasons.append('empty_or_nonlinguistic_placeholder')
    if len(re.findall(r'\w+', text)) < 2:
        reasons.append('too_short_for_automatic_sentence_acceptance')
    count = len(list(PUNKT.span_tokenize(text)))
    if count != 1:
        reasons.append('native_unit_has_multiple_punkt_segments' if count > 1 else 'no_sentence')
    if text.strip() and not re.search(r'[.!?][\s\"\u201d\u2019\u0027)\]]*$', text.strip()):
        reasons.append('missing_terminal_punctuation_possible_fragment')
    return reasons


def native_units(r):
    a, ds = r['annotation'], r['dataset']
    units = []
    if ds == 'UniSumEval':
        texts, labels, types = a.get('sentences') or [], a.get('fact_verification_label') or [], a.get('fact_verification_error_type') or []
        for i, text in enumerate(texts):
            label = labels[i] if i < len(labels) else None
            ts = types[i] if i < len(types) else None
            units.append({'text': text, 'label': 'Supported' if label==0 else 'Unsupported' if label==1 else None,
                          'types': [t for t in (ts or []) if t != 'NoE'],
                          'type_coverage': 'provided' if ts is not None else 'missing',
                          'native': {'sentence': text, 'fact_verification_label': label, 'fact_verification_error_type': ts}})
    elif ds == 'TofuEval':
        for u in a['sentences']:
            ts = [x.strip() for x in (u.get('type') or '').split(',') if x.strip()]
            units.append({'text': u['summ_sent'], 'label': {'yes':'Supported', 'no':'Unsupported'}.get(u['sent_label']),
                          'types': ts, 'type_coverage': 'provided', 'native': u})
    elif ds == 'DiaSumFact':
        for u in a['sentences']:
            ts = [x['error_class'] for x in u['annotation'] if x['error_class'] != 'No Error']
            kinds = [x['error_class'] for x in u['annotation']]
            label = 'Unsupported' if ts else 'Supported' if kinds and all(t=='No Error' for t in kinds) else None
            units.append({'text':u['sentence'], 'label':label, 'types':ts, 'type_coverage':'provided', 'native':u})
    elif ds == 'DiverseSumm-LongFormFact':
        for i, text in enumerate(a['summary_sentence']):
            labels = a['faithfulness_sentence']
            lab = labels[i] if i < len(labels) else None
            units.append({'text':text, 'label':'Supported' if lab==1 else 'Unsupported' if lab==0 else None,
                          'types':[], 'type_coverage':'not_provided',
                          'native': {'summary_sentence':text, 'faithfulness_sentence':lab}})
    elif ds == 'VeriGray':
        for u in a['sentences']:
            aliases = {x.casefold():x for x in ['Explicitly-Supported','Implicitly-Supported','Contradicting','Fabricated','Out-Dependent','Ambiguous','No-Fact']}
            state = aliases.get(u['annotation'].casefold(),u['annotation'])
            label = 'Supported' if state in ['Explicitly-Supported','Implicitly-Supported'] else 'Unsupported' if state in ['Contradicting','Fabricated','Out-Dependent'] else None
            units.append({'text':u['text'], 'label':label, 'types':[state] if label=='Unsupported' else [],
                          'type_coverage':'provided', 'non_factual':state=='No-Fact', 'native':u,
                          'native_state_raw':u['annotation'], 'native_state_canonical':state})
    return units


def mapped_types(ds, types, mapping):
    grounding, semantic, private = set(), set(), set()
    unknown = []
    for t in sorted(set(types)):
        m = mapping.get((ds, t))
        if not m:
            unknown.append(t)
            continue
        if m['unified_grounding_type']: grounding.add(m['unified_grounding_type'])
        if m['unified_semantic_type']: semantic.add(m['unified_semantic_type'])
        if m['native_only_type']: private.add(m['native_only_type'])
    return {'native_error_types':sorted(set(types)), 'unified_grounding_types':sorted(grounding),
            'unified_semantic_types':sorted(semantic), 'native_only_types':sorted(private),
            'unregistered_native_types':unknown,
            'grounding_mapping_state':'mapped' if grounding else 'unknown',
            'semantic_mapping_state':'mapped' if semantic else 'unknown',
            'mapping_version':'error_type_mapping_v1_20261011',
            'mapping_is_exhaustive':False}


def generation(r):
    ds, g = r['dataset'], r.get('generator')
    mode, origin, evidence, note = 'unknown', 'unknown', URLS[ds], 'insufficient_identity_or_flow_evidence'
    if ds in B_MAIN | {'DiaSumFact'}:
        mode, origin, note = 'abstractive', 'model', 'release_generation_flow; anonymous identities retained'
    elif ds == 'ExtEval':
        mode, origin, note = 'extractive', 'model', 'release_evaluates_extractive_systems_including_oracle'
    elif ds == 'AggreFact':
        source = r['annotation']['dataset']
        if g == 'Gold':
            origin, note = 'human', 'reference_origin; no mechanism inference'
        elif g in ['LEAD3','TextRank','NEUSUM','RNES','BanditSum']:
            mode, origin, note = 'extractive', 'model', 'upstream system description'
            evidence = 'https://github.com/Yale-LILY/SummEval/blob/master/README.md' if source=='SummEval' else 'https://github.com/hddbang/PolyTope'
        elif source == 'Polytope' and g in ['BertExt','Summa']:
            mode, origin, note = 'extractive', 'model', 'PolyTope extractive system roster'
            evidence = 'https://github.com/hddbang/PolyTope'
        elif g in ['FastAbsRl','BottomUp','BertExtAbs','UnifiedExtAbs']:
            mode, origin, note = 'hybrid', 'model', 'explicit extraction/selection plus rewriting/generation pipeline'
            evidence = 'https://github.com/Yale-LILY/SummEval/blob/master/README.md'
        elif g not in [None, '', 'missing']:
            mode, origin, note = 'abstractive', 'model', 'upstream generative system roster; BertSum is FRANK abstractive variant'
            evidence = 'https://aclanthology.org/2021.naacl-main.383/' if source=='FRANK' else 'https://github.com/Yale-LILY/SummEval/blob/master/README.md'
    elif ds == 'SummEval':
        origin, note = 'model', 'reserved ordinal resource; mechanism not needed for primary analysis'
    elif ds == 'LongEval':
        origin = 'human' if 'human' in (g or '').lower() else 'model'
        note = 'reserved fine-unit resource; generator retained'
    return {'generation_mode':mode, 'summary_origin':origin, 'generation_evidence_url':evidence,
            'generation_evidence_status':'verified_release_flow' if mode!='unknown' else 'unknown_mechanism',
            'generation_note':note, 'generator':g}


def domain(r):
    ds = r['dataset']
    if ds == 'UniSumEval': return r['annotation']['domain']
    if ds in ['AggreFact','RAGTruth-Summary','SummEval','ExtEval','DiverseSumm-LongFormFact']: return 'news'
    if ds == 'TofuEval': return 'interview' if r['subset']=='mediasum' else 'meeting'
    if ds == 'DiaSumFact': return 'dialogue_or_released_meeting_snippet'
    if ds == 'LongEval': return 'scientific' if 'pubmed' in r['subset'] else 'narrative'
    return r.get('subset') or 'unknown'


def binval(n, edges, names):
    return names[bisect.bisect_left(edges, n)]


def length_features(r):
    sources = r['sources'] or []
    d, s = tokens('\n\n'.join(sources)), tokens(r['summary'])
    return {'D_tokens':d, 'S_tokens':s, 'source_tokens':[tokens(x) for x in sources],
            'source_count':len(sources),
            'D_bin':binval(d,[512,1024,2048,4096,8192,16384],['<=512','513-1024','1025-2048','2049-4096','4097-8192','8193-16384','>16384']),
            'S_bin':binval(s,[64,128,256],['<=64','65-128','129-256','>256'])}


def quantiles(values):
    values = sorted(v for v in values if v is not None)
    def q(p):
        if not values: return None
        v = (len(values)-1)*p
        a, b = int(v), min(int(v)+1, len(values)-1)
        return values[a] + (values[b]-values[a])*(v-a)
    return {'N':len(values),'min':q(0),'P25':q(.25),'median':q(.5),'P75':q(.75),'P95':q(.95),'max':q(1)}


def adequate(rows):
    count = collections.Counter(x.get('gold') for x in rows)
    groups = len({x['source_group_id'] for x in rows})
    reasons = []
    if count['Supported'] < 20: reasons.append('Supported<20')
    if count['Unsupported'] < 20: reasons.append('Unsupported<20')
    if groups < 10: reasons.append('source_groups<10')
    return {'N':len(rows),'Supported':count['Supported'],'Unsupported':count['Unsupported'],
            'supported_ratio':count['Supported']/len(rows) if rows else None,
            'parent_count':len({x['parent_id'] for x in rows}), 'source_groups':groups,
            'ranking_eligible':not reasons, 'limitation':'|'.join(reasons), 'measured_quality':False}


def roles(ds, level):
    return {'dimension1': 'primary' if ds in (A_MAIN if level=='summary' else B_MAIN) else 'auxiliary' if ds=='VeriGray' else 'not_primary',
            'dimension2':'primary' if ds in ERROR_MAIN else 'auxiliary' if ds=='VeriGray' else 'not_applicable',
            'dimension3':'primary' if ds in B_MAIN else 'short_input_reference' if ds=='AggreFact' and level=='summary' else 'background' if ds=='DiaSumFact' else 'not_primary',
            'dimension4':'primary' if ds in (A_MAIN if level=='summary' else B_MAIN) else 'background' if ds=='DiaSumFact' else 'not_primary'}


def run(args):
    global ENC, PUNKT
    start = time.time()
    raw, output, protocol = Path(args.raw), Path(args.output), Path(args.protocol)
    if output.exists():
        raise SystemExit('Refusing to overwrite existing output: '+str(output))
    mapping_rows = list(csv.DictReader((protocol/'error_type_mapping.csv').open(encoding='utf-8-sig')))
    mapping = {(m['dataset'],m['native_type']):m for m in mapping_rows}
    ENC, PUNKT = tiktoken.get_encoding('cl100k_base'), PunktTokenizer('english')
    initial = {ds: filehash(raw/(ds+'.jsonl')) for ds in DATASETS}
    output.mkdir(parents=True)
    for d in ['protocol','code','resources','inputs','views','indexes','reports','specialized','review']:
        (output/d).mkdir()
    for p in protocol.iterdir():
        if p.is_file(): shutil.copy2(p,output/'protocol'/p.name)
    shutil.copy2(__file__,output/'code'/Path(__file__).name)
    resource = Path(str(nltk.data.find('tokenizers/punkt_tab/english/')))
    shutil.copytree(resource,output/'resources'/'punkt_tab_english')
    resource_hashes = {p.name:filehash(p) for p in resource.iterdir() if p.is_file()}
    jsonfile(output/'resources'/'tokenization.json',{
        'nltk_version':nltk.__version__,'punkt_resource_hashes':resource_hashes,
        'tiktoken_version':tiktoken.__version__,'encoding':'cl100k_base','token_method':'encode_ordinary',
        'encoding_mergeable_ranks_sha256':digest(sorted((k.hex(),v) for k,v in ENC._mergeable_ranks.items())),
        'copy_tokenizer':'regex_words_and_punctuation_casefold_v1','regex':WORD_PATTERN,
        'normalization':'Unicode casefold only; punctuation retained; no raw text rewriting',
        'copying_definition':'NEWSROOM greedy longest fragments; never cross source boundaries',
        'copying_source':'https://aclanthology.org/N18-1065.pdf',
        'boundary_policy':'native single Punkt segment, >=2 word tokens, alphabetic content, terminal punctuation; flags require review, not automatic correction',
    })
    handles = {}
    def emit(name, obj):
        if name not in handles:
            handles[name] = (output/name).open('w')
        handles[name].write(dumps(obj)+'\n')
    summaries, sentences, parents, errors, spans, reviews, paired, long_units = [], [], [], [], [], [], [], []
    raw_counts, seen = collections.Counter(), set()
    generator_rows = {}
    for ds in DATASETS:
        print('processing '+ds, flush=True)
        with (raw/(ds+'.jsonl')).open() as f:
            for line_number, line in enumerate(f,1):
                r = json.loads(line)
                assert r['dataset']==ds
                pid = parent_id(ds,r['record_id'],line_number)
                assert pid not in seen, ('duplicate parent ID', pid)
                seen.add(pid); raw_counts[ds] += 1
                sources, summary, a = r['sources'] or [], r['summary'] or '', r['annotation']
                meta = {'dataset':ds,'record_id':r['record_id'],'parent_id':pid,
                        'raw_file':str(raw/(ds+'.jsonl')),'raw_line':line_number,'raw_record_sha256':digest(r),
                        'source_url':URLS[ds],'source_group_id':digest(sources), 'split':r['split'],
                        'subset':r['subset'],'doc_id':r['doc_id'],'source_status':r['source_status'],'domain':domain(r),
                        **generation(r), **length_features(r)}
                generator_rows[(ds,r['subset'],r['generator'])] = {k:meta[k] for k in ['dataset','subset','generator','generation_mode','summary_origin','generation_evidence_url','generation_evidence_status','generation_note']}
                base = {**meta, 'id':pid,'level':'summary','gold':None,'status':'pending','reason':[],
                        'roles':roles(ds,'summary'), 'native_unit_count':0,
                        'native_annotation_unit_kind':'error_span' if ds=='RAGTruth-Summary' else 'summary' if ds in ['AggreFact','SummEval','ExtEval'] else 'fine_unit' if ds=='LongEval' else 'sentence',
                        'copy':copying(sources,summary) if ds in A_MAIN|{'ExtEval'} else None}
                targets, native_error_events, invalid_spans = [], [], False
                complete = False
                if ds == 'AggreFact':
                    base['gold'] = {'1':'Supported','0':'Unsupported'}.get(str(a['label']))
                    base['reason'] = ['native_summary_binary'] if base['gold'] else ['unknown_native_label']
                    base['native_unit_count'] = 1
                elif ds == 'RAGTruth-Summary':
                    base['native_unit_count']=len(a['labels'])
                    positions = list(PUNKT.span_tokenize(summary))
                    complete = normalized(''.join(summary[s:e] for s,e in positions))==normalized(summary)
                    for i,(s,e) in enumerate(positions):
                        targets.append({'native_unit_index':i,'target_text':summary[s:e],'native_text':summary[s:e],
                                        'start':s,'end':e,'alignment_method':'frozen_nltk_punkt',
                                        'native_annotation':None,'gold':'Supported','types':[],
                                        'type_coverage':'provided','reason':boundary_reasons(summary[s:e]),
                                        'span_ids':[], 'non_factual':False})
                    for j,span in enumerate(a['labels']):
                        s,e = span['start'],span['end']
                        valid = isinstance(s,int) and isinstance(e,int) and 0<=s<e<=len(summary) and summary[s:e]==span['text']
                        overlaps = [i for i,t in enumerate(targets) if valid and max(s,t['start'])<min(e,t['end'])]
                        containment = [i for i in overlaps if targets[i]['start']<=s and e<=targets[i]['end']]
                        sid = pid+'::span:'+str(j)
                        sr = {'span_id':sid,'parent_id':pid,'dataset':ds,'native':span,'valid':valid,
                              'overlap_target_ids':[pid+'::sentence:'+str(i) for i in overlaps],
                              'cross_sentence':len(overlaps)>1,'contained_target_ids':[pid+'::sentence:'+str(i) for i in containment]}
                        spans.append(sr); emit('review/rag_span_audit.jsonl',sr)
                        if not valid or not overlaps: invalid_spans = True
                        if valid:
                            native_error_events.append({'event_id':sid,'native_type':span['label_type'],
                                                        'native':span,'unit_index':None,'summary_reliable':True,
                                                        'target_indices':containment if len(overlaps)==1 else []})
                        for i in overlaps:
                            targets[i]['span_ids'].append(sid)
                            if len(overlaps)>1:
                                targets[i]['reason'].append('cross_sentence_span_attribution_unresolved')
                            elif containment:
                                targets[i]['gold']='Unsupported'; targets[i]['types'].append(span['label_type'])
                            else:
                                targets[i]['reason'].append('span_not_contained_in_target_boundary')
                    base['gold']='Unsupported' if any(x['summary_reliable'] for x in native_error_events) else 'Supported' if complete and not invalid_spans and a['quality']=='good' else None
                    base['reason']=['reliable_native_error_span'] if base['gold']=='Unsupported' else ['complete_span_annotation'] if base['gold'] else ['quality_or_span_coverage_review']
                    if a['quality']=='incorrect_refusal':
                        base['gold']=None; base['status']='excluded'; base['reason']=['native_incorrect_refusal_no_verifiable_summary']
                        for t in targets: t['reason'].append('native_incorrect_refusal')
                    elif a['quality']=='truncated':
                        base['quality_flag']='native_truncated_output; reliable errors still retained for summary'
                    if invalid_spans:
                        for t in targets: t['reason'].append('invalid_parent_span_annotation')
                elif ds not in SPECIAL:
                    units = native_units(r)
                    locations, complete = align_units(summary,[u['text'] for u in units])
                    base['native_unit_count']=len(units)
                    for i,(u,(s,e,method)) in enumerate(zip(units,locations)):
                        reason = boundary_reasons(u['text'])
                        if s is None: reason.append('unresolved_position')
                        if u['label'] is None and not u.get('non_factual'): reason.append('unknown_or_ambiguous_native_label')
                        if u.get('non_factual'): reason.append('native_no_fact')
                        actual = summary[s:e] if s is not None else None
                        t = {'native_unit_index':i,'target_text':actual,'native_text':u['text'],
                             'start':s,'end':e,'alignment_method':method,'native_annotation':u['native'],
                             'gold':u['label'],'types':u['types'],'type_coverage':u['type_coverage'],
                             'non_factual':u.get('non_factual',False),'reason':reason}
                        if ds=='VeriGray':
                            t['native_state_raw']=u['native_state_raw']
                            t['native_state_canonical']=u['native_state_canonical']
                        targets.append(t)
                        # A label may remain reliable when a native annotation unit contains multiple sentences.
                        if s is not None and re.search(r'[^\W\d_]',u['text']) and u['label']=='Unsupported':
                            for j,nt in enumerate(u['types']):
                                native_error_events.append({'event_id':pid+f'::unit:{i}:type:{j}',
                                                            'native_type':nt,'native':u['native'],'unit_index':i,
                                                            'summary_reliable':True,'target_indices':[i] if not reason else []})
                    has_error = any(t['gold']=='Unsupported' and t['start'] is not None and re.search(r'[^\W\d_]',t['native_text']) for t in targets)
                    all_supported = bool(targets) and complete and all(t['gold']=='Supported' or t['non_factual'] for t in targets) and any(t['gold']=='Supported' for t in targets)
                    base['gold']='Unsupported' if has_error else 'Supported' if all_supported else None
                    base['reason']=['located_native_error'] if has_error else ['complete_native_annotation_coverage'] if all_supported else ['incomplete_or_ambiguous_native_coverage']
                    if ds=='UniSumEval' and a['summary_success_state']!='success':
                        base['gold']=None; base['status']='excluded'; base['reason']=['generation_failed']
                    if targets and all(t['non_factual'] for t in targets):
                        base['gold']=None; base['status']='excluded'; base['reason']=['no_fact_only_summary']
                else:
                    base['status']='specialized'; base['reason']=[{'SummEval':'ordinal_scores_preserved_no_threshold','ExtEval':'native_discourse_problems_no_strict_binary','LongEval':'fine_unit_votes_preserved_no_majority_gold'}[ds]]
                    base['native_unit_count']=1
                    if ds=='LongEval':
                        base['native_unit_count']=len(a['fine_units'])
                        for i,u in enumerate(a['fine_units']):
                            hits = occurrences(summary,u['unit'])
                            method = 'exact'
                            if not hits:
                                ns, nu = normalized(summary),normalized(u['unit'])
                                inds = [j for j,c in enumerate(summary) if not c.isspace()]
                                matches = occurrences(ns,nu)
                                ranges = [[inds[h],inds[h+len(nu)-1]+1] for h in matches] if nu else []
                                method='whitespace'
                            else: ranges=[[h,h+len(u['unit'])] for h in hits]
                            lu={'parent_id':pid,'unit_index':i,'native':u,'candidate_ranges':ranges,
                                'position_status':'unique' if len(ranges)==1 else 'ambiguous' if ranges else 'unmapped',
                                'alignment_method':method,'gold':None}
                            long_units.append(lu);emit('specialized/LongEval_unit_positions.jsonl',lu)
                if not sources or not all(isinstance(s,str) and s.strip() for s in sources):
                    base['gold']=None;base['status']='excluded';base['reason']=['missing_D']
                if not summary.strip() or not re.search(r'[^\W\d_]',summary):
                    if ds not in SPECIAL:
                        base['gold']=None;base['status']='excluded';base['reason']=['empty_or_nonlinguistic_summary'] if ds!='UniSumEval' or a['summary_success_state']=='success' else ['generation_failed']
                if base['gold']:
                    base['status']='eligible'
                base['annotation_text_coverage_complete']=complete if targets else None
                if ds not in ['RAGTruth-Summary','AggreFact'] and ds not in SPECIAL:
                    base['native_unit_count']=len(targets)
                base['target_count']=len(targets)
                base['target_count_bin']=binval(len(targets),[1,3,7],['1','2-3','4-7','>=8']) if targets else 'no_sentence_targets'
                base.update(mapped_types(ds,[x['native_type'] for x in native_error_events],mapping))
                if base['gold']=='Supported':
                    base['grounding_mapping_state']=base['semantic_mapping_state']='not_applicable'
                base['type_coverage']='not_provided' if ds not in ERROR_MAIN|{'VeriGray'} else 'complete' if complete else 'partial'
                target_metas=[]
                for i,t in enumerate(targets):
                    tid=pid+'::sentence:'+str(i)
                    target = {**meta,'id':tid,'level':'sentence','target_id':tid,**t,
                              'parent_gold':base['gold'],'roles':roles(ds,'sentence'),
                              'native_unit_count':base['native_unit_count'],
                              'native_annotation_unit_kind':base['native_annotation_unit_kind'],
                              'target_count':len(targets),'target_count_bin':base['target_count_bin'],
                              'annotation_text_coverage_complete':complete,
                              **mapped_types(ds,t['types'],mapping)}
                    target['gold']=t['gold'] if not t['reason'] and base['status']!='excluded' else None
                    target['status']='eligible' if target['gold'] else 'non_factual' if t['non_factual'] else 'pending'
                    target['target_tokens']=tokens(t['target_text']) if t['target_text'] is not None else None
                    target['target_bin']=binval(target['target_tokens'],[16,32,64],['<=16','17-32','33-64','>64']) if target['target_tokens'] is not None else 'unresolved'
                    target['copy']=copying(sources,t['target_text']) if ds in B_MAIN and target['gold'] else None
                    target['parent_copy']=base['copy']
                    target['target_full_source_match']=target['copy']['full_source_match'] if target['copy'] else None
                    if target['gold']=='Supported':target['grounding_mapping_state']=target['semantic_mapping_state']='not_applicable'
                    target.pop('types',None)
                    emit('views/sentence_candidates.jsonl',{**target,'sources':r['sources'],'summary':r['summary']})
                    sentences.append(target);target_metas.append(target)
                    if target['gold'] or (t['non_factual'] and t['start'] is not None and all(x=='native_no_fact' for x in t['reason'])):
                        s,e=target['start'],target['end']
                        emit('inputs/sentence.jsonl',{'target_id':tid,'parent_id':pid,'dataset':ds,'sources':r['sources'],'summary':r['summary'],
                                                    'target_start':s,'target_end':e,'target_text':summary[s:e],
                                                    'marked_summary':summary[:s]+'<TARGET>'+summary[s:e]+'</TARGET>'+summary[e:]})
                    if t['reason']:
                        review={'parent_id':pid,'target_id':tid,'dataset':ds,'native_text':t['native_text'],
                                'target_text':t['target_text'],'start':t['start'],'end':t['end'],
                                'reasons':t['reason'],'decision':'exclude_from_sentence_quality_pending_review' if not t['non_factual'] else 'non_factual_excluded_from_binary_quality',
                                'native_annotation':t['native_annotation'],'boundary_decision_uses_gold':False}
                        reviews.append(review);emit('review/boundary_review.jsonl',review)
                full_target_coverage=bool(targets) and complete and all(t['gold'] or t['non_factual'] for t in target_metas)
                base['sentence_quality_coverage_complete']=full_target_coverage
                base['reliable_target_count']=sum(bool(t['gold']) for t in target_metas)
                base['all_target_token_workload']=sum(t['target_tokens'] or 0 for t in target_metas)
                base['B_repeated_D_fullS_tokens']=len(targets)*(base['D_tokens']+base['S_tokens']) if targets else None
                if ds in B_MAIN and base['gold'] and full_target_coverage:
                    paired_row={'parent_id':pid,'dataset':ds,'gold':base['gold'],'source_group_id':meta['source_group_id'],
                                'target_ids':[t['id'] for t in target_metas if t['gold']],
                                'non_factual_target_ids':[t['id'] for t in target_metas if t['non_factual']],
                                'all_target_ids':[t['id'] for t in target_metas], 'target_count':len(targets)}
                    paired.append(paired_row);emit('indexes/paired_parents.jsonl',paired_row)
                for event in native_error_events:
                    record={**event,'parent_id':pid,'dataset':ds,'summary_id':pid,
                            'target_ids':[pid+'::sentence:'+str(i) for i in event['target_indices']],
                            **mapped_types(ds,[event['native_type']],mapping)}
                    errors.append(record);emit('indexes/error_events.jsonl',record)
                emit('views/registry.jsonl',{'raw':r,'derived':base})
                if ds in SPECIAL:
                    emit('specialized/'+ds+'.jsonl',{'raw':r,'derived':base})
                else:
                    emit('views/summary_candidates.jsonl',{'raw':r,'derived':base})
                    summaries.append(base)
                    if base['gold']:
                        emit('inputs/summary.jsonl',{'parent_id':pid,'dataset':ds,'sources':r['sources'],'summary':r['summary']})
                parents.append(base)
                emit('indexes/record_disposition.jsonl',{'parent_id':pid,'dataset':ds,'status':base['status'],
                                                        'gold':base['gold'],'reason':base['reason'],'roles':base['roles'],
                                                        'raw_line':line_number,'raw_record_sha256':meta['raw_record_sha256']})
                if base['status']=='pending':
                    emit('review/summary_review.jsonl',{'parent_id':pid,'dataset':ds,'reason':base['reason'],'summary':r['summary'],
                                                       'decision':'pending_summary_binary','native_annotation':a})
    for f in handles.values():f.close()
    assert dict(raw_counts)==dict(zip(DATASETS,[10066,5658,2025,1777,475,377,412,1600,1600,120])),raw_counts
    final={ds:filehash(raw/(ds+'.jsonl')) for ds in DATASETS}
    assert initial==final,'raw files changed during processing'
    overview=[]
    for ds in DATASETS:
        ps=[x for x in parents if x['dataset']==ds]
        bs=[x for x in sentences if x['dataset']==ds]
        c=collections.Counter(x['status'] for x in ps)
        overview.append({'dataset':ds,'raw_N':len(ps),'summary_Supported':sum(x['gold']=='Supported' for x in ps),
                         'summary_Unsupported':sum(x['gold']=='Unsupported' for x in ps),'summary_pending':c['pending'],
                         'summary_excluded':c['excluded'],'specialized':c['specialized'],
                         'sentence_candidates':len(bs),'sentence_Supported':sum(x['gold']=='Supported' for x in bs),
                         'sentence_Unsupported':sum(x['gold']=='Unsupported' for x in bs),'sentence_pending':sum(x['status']=='pending' for x in bs),
                         'sentence_non_factual':sum(x['non_factual'] for x in bs),
                         'paired_parents':sum(x['dataset']==ds for x in paired),
                         'A_main':ds in A_MAIN,'B_main':ds in B_MAIN,'error_type_main':ds in ERROR_MAIN,
                         'domains':dict(collections.Counter(x['domain'] for x in ps))})
    writecsv(output/'reports'/'dataset_overview.csv',overview)
    writecsv(output/'reports'/'generator_evidence.csv',generator_rows.values())
    # Thin indexes carry gold and stratum membership; reusable model inputs are deliberately separate.
    for level, rows in [('summary',summaries),('sentence',sentences)]:
        with (output/'indexes'/f'{level}_gold_and_strata.jsonl').open('w') as f:
            for r in rows:
                thin={k:v for k,v in r.items() if k not in ['native_annotation','native_text','target_text','parent_copy']}
                f.write(dumps(thin)+'\n')
    valid={'summary':[r for r in summaries if r['gold']], 'sentence':[r for r in sentences if r['gold']]}
    distributions=[]; length_stats=[]; strata=[]; memberships=[]; type_coverage=[]; cooccurrence=[]
    for level,rows in valid.items():
        for ds in DATASETS:
            group=[r for r in rows if r['dataset']==ds]
            distributions.append({'dataset':ds,'level':level,**adequate(group)})
            for field in ['D_tokens','S_tokens','source_count','native_unit_count','target_count','target_tokens']:
                length_stats.append({'dataset':ds,'level':level,'population':'binary_eligible','measure':field,**quantiles([r.get(field) for r in group])})
            for field in ['coverage','density','novel_bigram_ratio']:
                length_stats.append({'dataset':ds,'level':level,'population':'binary_eligible','measure':'copy_'+field,**quantiles([(r.get('copy') or {}).get(field) for r in group])})
            definitions = [('D_fullS',lambda r:r['D_bin']+'|'+r['S_bin']),
                           ('generation_mode',lambda r:r['generation_mode']),
                           ('summary_origin',lambda r:r['summary_origin']),
                           ('generator',lambda r:str(r['generator'])),
                           ('domain_background',lambda r:r['domain'])]
            if level=='sentence':
                definitions += [('D_target',lambda r:r['D_bin']+'|'+r['target_bin']),('target_full_source_match',lambda r:str(r['target_full_source_match']))]
            for kind,key in definitions:
                buckets=collections.defaultdict(list)
                for r in group:buckets[key(r)].append(r)
                for name,bucket in sorted(buckets.items()):
                    strata.append({'dataset':ds,'level':level,'stratum':kind,'group':name,**adequate(bucket)})
            if ds in ERROR_MAIN|{'VeriGray'}:
                negatives=[r for r in group if r['gold']=='Unsupported']
                type_coverage.append({'dataset':ds,'level':level,'Unsupported':len(negatives),
                                      'with_native_type':sum(bool(r['native_error_types']) for r in negatives),
                                      'with_common_group':sum(bool(r['unified_grounding_types'] or r['unified_semantic_types']) for r in negatives),
                                      'native_only_no_common':sum(bool(r['native_only_types']) and not(r['unified_grounding_types'] or r['unified_semantic_types']) for r in negatives),
                                      'grounding_unknown':sum(r['grounding_mapping_state']=='unknown' for r in negatives),
                                      'semantic_unknown':sum(r['semantic_mapping_state']=='unknown' for r in negatives),
                                      'exactly_one_native_type':sum(len(r['native_error_types'])==1 for r in negatives),
                                      'exactly_one_common_group':sum(len(r['unified_grounding_types']+r['unified_semantic_types'])==1 for r in negatives)})
                for field in ['native_error_types','unified_grounding_types','unified_semantic_types']:
                    cc=collections.Counter(p for r in negatives for p in itertools.combinations(r[field],2))
                    cooccurrence.extend({'dataset':ds,'level':level,'axis':field,'type_a':a,'type_b':b,'N':n} for (a,b),n in cc.items())
    # Every registered formal native branch and common group gets an explicit row, including zero-N branches.
    for level,rows in valid.items():
        for ds in sorted(ERROR_MAIN|{'VeriGray'}):
            group=[r for r in rows if r['dataset']==ds]; positives=[r for r in group if r['gold']=='Supported']
            ms=[m for m in mapping_rows if m['dataset']==ds and m['mapping_status'] not in ['not_error','non_factual','boundary_state']]
            definitions={('native',m['native_type'],'native_error_types') for m in ms}
            definitions|={('common',m[f],field) for m in ms for f,field in [('unified_grounding_type','unified_grounding_types'),('unified_semantic_type','unified_semantic_types')] if m[f]}
            definitions|={('native_only',m['native_only_type'],'native_only_types') for m in ms if m['native_only_type']}
            if ds=='VeriGray':definitions.add(('native','Out-Dependent','native_error_types'))
            for kind,name,field in sorted(definitions):
                negatives=[r for r in group if r['gold']=='Unsupported' and name in r[field]]
                comparison=positives+negatives
                row={'dataset':ds,'level':level,'stratum':'error_'+kind,'group':name,
                     'analysis_role':'formal' if ds in ERROR_MAIN else 'auxiliary',**adequate(comparison),
                     'negative_other_native_type_count':sum(len(r['native_error_types'])>1 for r in negatives),
                     'negative_parent_Unsupported_count':sum(r.get('parent_gold',r['gold'])=='Unsupported' for r in negatives)}
                memberships.append(row)
                with (output/'indexes'/f'error_{level}_memberships.jsonl').open('a') as f:
                    for r in comparison:
                        f.write(dumps({'dataset':ds,'level':level,'kind':kind,'group':name,'id':r['id'],
                                       'parent_id':r['parent_id'],'gold':r['gold'],'role':'positive_control' if r['gold']=='Supported' else 'type_negative'})+'\n')
    writecsv(output/'reports'/'label_distribution.csv',distributions)
    # Raw populations are explicitly distinct from quality-eligible populations.
    for ds in DATASETS:
        ps=[r for r in parents if r['dataset']==ds]
        for field in ['D_tokens','S_tokens','source_count','native_unit_count','target_count']:
            length_stats.append({'dataset':ds,'level':'summary','population':'raw_all','measure':field,**quantiles([r.get(field) for r in ps])})
    writecsv(output/'reports'/'length_and_copy_statistics.csv',length_stats)
    writecsv(output/'reports'/'stratum_coverage.csv',strata)
    writecsv(output/'reports'/'error_type_coverage.csv',memberships)
    writecsv(output/'reports'/'error_mapping_coverage.csv',type_coverage)
    writecsv(output/'reports'/'error_type_cooccurrence.csv',cooccurrence)
    style=[]
    for level in ['summary','sentence']:
        main=A_MAIN if level=='summary' else B_MAIN
        for ds in sorted(main):
            for mode in ['extractive','abstractive']:
                eligible=[r for r in valid[level] if r['dataset']==ds and r['generation_mode']==mode and r['summary_origin']=='model']
                for gold in ['Supported','Unsupported']:
                    group=[r for r in eligible if r['gold']==gold]
                    style.append({'dataset':ds,'level':level,'generation_mode':mode,'gold':gold,'N':len(group),
                                  'source_groups':len({r['source_group_id'] for r in group}),
                                  'mechanism_group_ranking_eligible':adequate(eligible)['ranking_eligible'],
                                  'missing_reason':'' if group else 'no_eligible_records_for_this_cell'})
    writecsv(output/'reports'/'generation_style_cells.csv',style)
    writecsv(output/'reports'/'boundary_reason_counts.csv',[
        {'dataset':ds,'reason':reason,'targets':n}
        for ds in DATASETS for reason,n in collections.Counter(reason for r in reviews if r['dataset']==ds for reason in r['reasons']).items()])
    # Deterministic review sampler: typical S/U + every kind of boundary; no invented gold.
    cases=[]
    for ds in DATASETS:
        for gold in ['Supported','Unsupported']:
            candidates=[r for r in summaries if r['dataset']==ds and r['gold']==gold]
            for r in candidates[:2]:cases.append({'id':r['id'],'dataset':ds,'level':'summary','selection':'typical_'+gold})
        if ds in SPECIAL:
            cases.extend({'id':r['id'],'dataset':ds,'level':'summary','selection':'native_specialized'} for r in [r for r in parents if r['dataset']==ds][:2])
    for ds in sorted(B_MAIN|{'DiaSumFact','VeriGray'}):
        for r in [r for r in valid['sentence'] if r['dataset']==ds and r['gold']=='Supported' and r['parent_gold']=='Unsupported'][:2]:
            cases.append({'id':r['id'],'dataset':ds,'level':'sentence','selection':'supported_target_in_unsupported_parent'})
        for r in [r for r in valid['sentence'] if r['dataset']==ds and r['generation_mode']=='abstractive' and r['target_full_source_match'] is True][:2]:
            cases.append({'id':r['id'],'dataset':ds,'level':'sentence','selection':'abstractive_flow_but_copied_target'})
    for ds,reason in sorted({(r['dataset'],x) for r in reviews for x in r['reasons']}):
        r=next(r for r in reviews if r['dataset']==ds and reason in r['reasons'])
        cases.append({'id':r['target_id'],'dataset':ds,'level':'sentence','selection':reason})
    for r in [r for r in spans if r['native'].get('implicit_true')][:2]:cases.append({'id':r['parent_id'],'dataset':'RAGTruth-Summary','level':'summary','selection':'implicit_true_is_Unsupported_under_D_boundary'})
    writecsv(output/'review'/'case_selection.csv',cases)
    jsonfile(output/'reports'/'preparation_checks.json',{
        'raw_hashes_unchanged':initial==final,'raw_records':sum(raw_counts.values()),'unique_parent_ids':len(seen),
        'rag_spans':len(spans),'rag_exact_spans':sum(s['valid'] for s in spans),'rag_cross_sentence_spans':sum(s['cross_sentence'] for s in spans),
        'rag_unmapped_spans':sum(not s['overlap_target_ids'] for s in spans),'rag_implicit_true_spans':sum(bool(s['native'].get('implicit_true')) for s in spans),
        'long_units':len(long_units),'long_ambiguous_units':sum(x['position_status']=='ambiguous' for x in long_units),
        'unregistered_native_types':sorted({t for e in errors for t in e['unregistered_native_types']}),
        'boundary_review_targets':len(reviews),'paired_parents':len(paired),
        'no_verifier_executed':True,'independent_validation_status':'not_yet_run',
    })
    manifest={'version':VERSION,'started_unix':start,'elapsed_seconds':time.time()-start,'command':sys.argv,
              'python':sys.version,'platform':platform.platform(),'raw_root':str(raw),'output_root':str(output),
              'raw_hashes':initial,'datasets':dict(raw_counts),'script_sha256':filehash(__file__),
              'error_mapping_sha256':filehash(protocol/'error_type_mapping.csv'),
              'files':{str(p.relative_to(output)):{'bytes':p.stat().st_size,'sha256':filehash(p)} for p in output.rglob('*') if p.is_file()},
              'status':'prepared_pending_independent_validation','no_verifier_executed':True}
    jsonfile(output/'manifest.json',manifest)
    print(json.dumps({'output':str(output),'elapsed_seconds':round(time.time()-start,2),'datasets':overview},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--protocol',required=True)
    run(parser.parse_args())
