#!/usr/bin/env python3
"""Build the six-table verification data model plus its parent-output table."""

import argparse
import hashlib
import heapq
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import nltk
from nltk.tokenize.punkt import PunktTokenizer

from organize_verifier_efficiency_datasets import build_expert, build_native, normalize, read_rows, sha256


RELEASES = {
    'msumbench': ('English v2', 'https://github.com/DISL-Lab/MSumBench', 'sentence'),
    'unisumeval': ('v1.0', 'https://github.com/DISL-Lab/UniSumEval-v1.0', 'sentence'),
    'tofueval': ('official release', 'https://github.com/amazon-science/TofuEval', 'sentence'),
    'diversesumm_longformfact': ('LongFormFact view', 'https://github.com/meetdavidwan/longformfact', 'sentence'),
    'ragtruth': ('official release', 'https://github.com/ParticleMedia/RAGTruth', 'span'),
    'expertqa': ('official random test', 'https://github.com/chaitanyamalaviya/ExpertQA', 'claim'),
}
DIALOGUE = {'meetingbank', 'mediasum', 'dialogsum'}
SPEAKER = re.compile(r'^(?P<speaker>[^:\n]{1,110})[ \t]*:[ \t]*')
CITATION_HEADER = re.compile(r'^\s*(\[\d+\])\s+(https?://\S+)(?:[ \t]*\n[ \t]*)*')
TOKEN = re.compile(r'[^\W_]+')
CANDIDATE_LIMIT = 5
SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE dataset_metadata (
  dataset_id TEXT PRIMARY KEY, release_id TEXT NOT NULL, dataset_version TEXT NOT NULL,
  source_repository TEXT NOT NULL, annotation_type TEXT NOT NULL,
  task TEXT NOT NULL, genre TEXT NOT NULL, scenario TEXT NOT NULL, source_corpus TEXT NOT NULL
);
CREATE TABLE source_context (
  source_id TEXT PRIMARY KEY, documents_json TEXT NOT NULL, context_scope TEXT NOT NULL
);
CREATE TABLE parent_output (
  parent_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES dataset_metadata,
  source_id TEXT NOT NULL REFERENCES source_context, native_source_id TEXT,
  source_cluster_id TEXT NOT NULL, source_status TEXT NOT NULL, original_split TEXT,
  question TEXT, topic TEXT, subject_field TEXT, generator TEXT, output_text TEXT NOT NULL,
  raw_path TEXT NOT NULL, raw_line INTEGER NOT NULL, raw_record_id TEXT NOT NULL,
  native_annotations_json TEXT NOT NULL
);
CREATE TABLE target_sentence (
  sample_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL REFERENCES parent_output,
  target_sentence_index INTEGER NOT NULL, target_text TEXT NOT NULL,
  start_offset INTEGER, end_offset INTEGER, native_label_json TEXT,
  canonical_label TEXT CHECK (canonical_label IN
    ('SUPPORTED','CONTRADICTED','PARTIALLY_SUPPORTED','NOT_SUPPORTED','UNVERIFIABLE')),
  binary_label INTEGER CHECK (binary_label IN (0,1)),
  native_binary_label INTEGER CHECK (native_binary_label IN (0,1)),
  label_origin TEXT NOT NULL, review_json TEXT NOT NULL,
  native_detail_json TEXT NOT NULL, evidence_status TEXT NOT NULL,
  UNIQUE (parent_id, target_sentence_index)
);
CREATE TABLE evidence_sentence (
  evidence_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES source_context,
  document_id TEXT NOT NULL, document_order INTEGER NOT NULL,
  original_order INTEGER NOT NULL, paragraph_id INTEGER NOT NULL,
  turn_index INTEGER, speaker_id TEXT, sentence_text TEXT NOT NULL,
  start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL
);
CREATE TABLE target_evidence_relation (
  sample_id TEXT NOT NULL REFERENCES target_sentence, evidence_id TEXT NOT NULL REFERENCES evidence_sentence,
  relation TEXT NOT NULL CHECK (relation IN ('SUPPORT','CONTRADICT','PARTIAL','IRRELEVANT','UNCERTAIN')),
  status TEXT NOT NULL, provenance_json TEXT NOT NULL,
  PRIMARY KEY (sample_id, evidence_id, status)
);
CREATE TABLE evidence_set (
  evidence_set_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL REFERENCES target_sentence,
  evidence_ids_json TEXT NOT NULL, sufficiency TEXT NOT NULL, status TEXT NOT NULL, provenance_json TEXT NOT NULL
);
CREATE INDEX target_by_parent ON target_sentence(parent_id);
CREATE INDEX parent_by_cluster ON parent_output(source_cluster_id);
CREATE INDEX evidence_by_source ON evidence_sentence(source_id);
CREATE VIEW sentence_inputs AS
  SELECT t.sample_id, p.parent_id, m.release_id, m.task, m.genre, m.scenario,
         m.source_corpus, p.original_split, p.source_cluster_id, p.question, p.topic,
         c.context_scope, c.documents_json, t.target_sentence_index, t.target_text
  FROM target_sentence t JOIN parent_output p USING (parent_id)
    JOIN dataset_metadata m USING (dataset_id) JOIN source_context c USING (source_id);
CREATE VIEW strict_binary_targets AS
  SELECT sample_id, canonical_label, binary_label, label_origin
  FROM target_sentence WHERE binary_label IS NOT NULL;
CREATE VIEW native_binary_targets AS
  SELECT sample_id, native_binary_label, label_origin
  FROM target_sentence WHERE native_binary_label IS NOT NULL;
"""
DEDUPLICATION_VIEWS = """
CREATE VIEW binary_input_groups AS
  SELECT t.sample_id, t.native_binary_label, t.label_origin,
         first_value(t.sample_id) OVER preferred AS representative_id,
         count(*) OVER same_input AS copies,
         min(t.native_binary_label) OVER same_input
           <> max(t.native_binary_label) OVER same_input AS label_conflict
  FROM target_sentence t JOIN parent_output p USING (parent_id)
    JOIN dataset_metadata m USING (dataset_id)
  WHERE t.native_binary_label IS NOT NULL
  WINDOW same_input AS (
    PARTITION BY m.task, p.source_id, p.question, p.topic, t.target_text
  ), preferred AS (
    same_input ORDER BY CASE
      WHEN p.original_split IN ('test', 'rand_test') THEN 0
      WHEN p.original_split IN ('dev', 'validation') THEN 1
      WHEN p.original_split = 'train' THEN 2
      ELSE 3 END, t.sample_id
  );
CREATE VIEW deduplicated_binary_targets AS
  SELECT sample_id, native_binary_label AS binary_label, label_origin
  FROM binary_input_groups
  WHERE sample_id = representative_id AND label_conflict = 0;
"""


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def stable_id(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def source_documents(record):
    documents = []
    for index, text in enumerate(record['sources']):
        doc = {'document_order': index, 'text': text}
        if record['dataset'] == 'expertqa' and (match := CITATION_HEADER.match(text)):
            doc.update(citation_marker=match[1], url=match[2], text_start=match.end())
        doc['document_id'] = f'd{index}'
        documents.append(doc)
    return documents


def source_units(doc, dialogue, tokenizer):
    text = doc['text']
    start = doc.get('text_start', 0)
    if dialogue:
        blocks = list(re.finditer(r'[^\r\n]+', text[start:]))
    else:
        blocks = list(re.finditer(r'\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)', text[start:]))
    order = 0
    turn = -1
    speaker = None
    for paragraph, block in enumerate(blocks):
        content = block.group()
        offset = start + block.start()
        if dialogue and ('\n' in text or '\r' in text) and (match := SPEAKER.match(content)):
            speaker = match['speaker'].strip()
            turn += 1
            content = content[match.end():]
            offset += match.end()
        for left, right in tokenizer.span_tokenize(content):
            if not content[left:right].strip():
                continue
            yield order, paragraph, turn if turn >= 0 else None, speaker, content[left:right], offset + left, offset + right
            order += 1


class SourceClusters:
    def __init__(self):
        self.roots = {}

    def root(self, key):
        self.roots.setdefault(key, key)
        while self.roots[key] != key:
            self.roots[key] = self.roots[self.roots[key]]
            key = self.roots[key]
        return key

    def connect(self, keys):
        roots = sorted({self.root(key) for key in keys})
        for key in roots[1:]:
            self.roots[key] = roots[0]


def raw_for_parents(root, entries):
    path, line, raw = None, 0, None
    for record, targets in entries:
        loc = record['raw_input']
        if path != loc['path']:
            path = loc['path']
            raw_rows = read_rows(root / path)
            line = 0
        while line < loc['line']:
            line, raw = next(raw_rows, (None, None))
            if line is None:
                raise ValueError(f'Cannot resolve {loc}')
        if line != loc['line']:
            raise ValueError(f'Cannot resolve {loc}')
        if record['dataset'] != 'expertqa' and raw['record_id'] != loc['record_id']:
            raise ValueError(f'Raw record mismatch {loc}')
        yield record, targets, raw


def labels(record, unit, raw_annotation, index):
    release = record['dataset']
    reasons = list(unit['review_reasons'])
    native_binary = {'Supported': 0, 'Unsupported': 1}.get(unit['label'])
    canonical = None
    if release == 'expertqa':
        raw = unit['citation_support']
        canonical = 'UNVERIFIABLE'
    elif release == 'ragtruth':
        raw = [raw_annotation['labels'][i] for i in unit['error_span_indices']]
        if native_binary == 0:
            canonical = 'SUPPORTED'
        elif native_binary == 1:
            reasons.append('span_error_needs_sentence_subtype')
    else:
        if release == 'tofueval':
            raw = raw_annotation['sentences'][index]['sent_label']
        else:
            key = {
                'msumbench': 'fv_label', 'unisumeval': 'fact_verification_label',
                'diversesumm_longformfact': 'faithfulness_sentence',
            }[release]
            raw = raw_annotation[key][index]
        if native_binary == 0:
            canonical = 'SUPPORTED'
        elif native_binary == 1 and release == 'tofueval' and unit['error_types'] == 'Contradiction':
            canonical = 'CONTRADICTED'
        elif native_binary == 1:
            reasons.append('native_negative_subtype_unknown')
    if native_binary is None and release != 'expertqa':
        canonical = 'UNVERIFIABLE'
    binary = 0 if canonical == 'SUPPORTED' else 1 if canonical in {'CONTRADICTED', 'NOT_SUPPORTED'} else None
    return raw, canonical, binary, native_binary, reasons


def context_scope(record):
    if record['dataset'] == 'expertqa':
        return 'citation_passages_only'
    if record['task'] == 'qa':
        return 'fixed_retrieved_passages'
    return 'source_documents'


def dataset_fields(record):
    release = record['dataset']
    version, repository, annotation = RELEASES[release]
    scope = context_scope(record)
    genre = record['category'] if record['task'] == 'summary' else 'web_passages' if release == 'ragtruth' else 'mixed_cited_passages'
    scenario = record['protocol']
    if scenario == 'general_summary':
        scenario = 'transcript_summary' if record['source_corpus'] in DIALOGUE else 'single_document_summary'
    dataset_id = '/'.join((release, record['task'], record['source_corpus']))
    return (dataset_id, release, version, repository, annotation, record['task'], genre, scenario, record['source_corpus']), scope


def write_context(db, source_id, documents, scope, dialogue, tokenizer):
    db.execute('INSERT INTO source_context VALUES (?,?,?)', (source_id, encoded(documents), scope))
    exact, by_document = defaultdict(list), defaultdict(list)
    postings, lengths = defaultdict(list), {}
    for doc in documents:
        for order, paragraph, turn, speaker, text, left, right in source_units(doc, dialogue, tokenizer):
            evidence_id = f'{source_id}/{doc["document_id"]}/s{order}'
            db.execute('INSERT INTO evidence_sentence VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       (evidence_id, source_id, doc['document_id'], doc['document_order'], order,
                        paragraph, turn, speaker, text, left, right))
            exact[normalize(text)].append(evidence_id)
            by_document[doc['text']].append(evidence_id)
            if scope != 'citation_passages_only':
                terms = Counter(TOKEN.findall(text.casefold()))
                lengths[evidence_id] = sum(terms.values())
                for term, frequency in terms.items():
                    postings[term].append((evidence_id, frequency))
    average_length = sum(lengths.values()) / len(lengths) if lengths else 0
    return exact, by_document, (postings, lengths, average_length)


def retrieve_candidates(text, index, excluded, limit=CANDIDATE_LIMIT):
    postings, lengths, average_length = index
    scores = defaultdict(float)
    for term in set(TOKEN.findall(text.casefold())):
        hits = postings.get(term, ())
        if not hits:
            continue
        idf = math.log1p((len(lengths) - len(hits) + .5) / (len(hits) + .5))
        for evidence_id, frequency in hits:
            if evidence_id not in excluded:
                norm = .25 + .75 * lengths[evidence_id] / average_length
                scores[evidence_id] += idf * frequency * 2.2 / (frequency + 1.2 * norm)
    return heapq.nsmallest(limit, scores.items(), key=lambda item: (-round(item[1], 10), item[0]))


def align_candidates(db, sample_id, unit, native_binary, record, annotation, context):
    exact, by_document, index = context
    if record['dataset'] == 'expertqa':
        claims_by_evidence = defaultdict(set)
        for index in unit['candidate_claim_indices']:
            for passage in annotation['claims'][index]['evidence']:
                for evidence_id in by_document.get(passage, ()):
                    claims_by_evidence[evidence_id].add(index)
        for evidence_id, claims in claims_by_evidence.items():
            db.execute('INSERT INTO target_evidence_relation VALUES (?,?,?,?,?)',
                       (sample_id, evidence_id, 'UNCERTAIN', 'citation_candidate',
                        encoded({'claim_indices': sorted(claims), 'scope': 'cited_passage'})))
        return 'CITATION_CANDIDATE' if claims_by_evidence else 'UNALIGNED'
    matches = exact.get(normalize(unit['text']), ())
    for evidence_id in matches:
        db.execute('INSERT INTO target_evidence_relation VALUES (?,?,?,?,?)',
                   (sample_id, evidence_id, 'UNCERTAIN', 'exact_text_candidate', '{}'))
        if native_binary == 0 and record['source_corpus'] not in DIALOGUE and record['query'] is None:
            db.execute('INSERT INTO evidence_set VALUES (?,?,?,?,?,?)',
                       (stable_id([sample_id, evidence_id]), sample_id, encoded([evidence_id]),
                        'CANDIDATE_SUPPORT', 'unreviewed', encoded({'method': 'exact_text_and_native_support'})))
    query = unit['text']
    if record['query']:
        query = f'{record["query"]} {query}'
    retrieved = retrieve_candidates(query, index, set(matches))
    db.executemany('INSERT INTO target_evidence_relation VALUES (?,?,?,?,?)',
                   ((sample_id, evidence_id, 'UNCERTAIN', 'bm25_candidate',
                     encoded({'rank': rank, 'score': round(score, 10)}))
                    for rank, (evidence_id, score) in enumerate(retrieved, 1)))
    return 'EXACT_TEXT_CANDIDATE' if matches else 'RETRIEVAL_CANDIDATE' if retrieved else 'UNALIGNED'


def build(root, db_path):
    tokenizer = PunktTokenizer('english')
    exclusions = Counter()
    input_paths = set()
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    db.executescript(DEDUPLICATION_VIEWS)
    clusters = SourceClusters()
    cluster_keys = {}
    contexts = {}
    entries = raw_for_parents(root, build_native(root, tokenizer, exclusions, retain_shared_sources=True))
    experts = raw_for_parents(root, build_expert(root, tokenizer))
    for stream in (entries, experts):
        for record, units, raw in stream:
            parent_id = record['id']
            release = record['dataset']
            loc = record['raw_input']
            input_paths.add(loc['path'])
            metadata, scope = dataset_fields(record)
            db.execute('INSERT OR IGNORE INTO dataset_metadata VALUES (?,?,?,?,?,?,?,?,?)', metadata)
            documents = source_documents(record)
            dialogue = record['source_corpus'] in DIALOGUE
            source_id = stable_id([scope, dialogue, documents])
            if source_id not in contexts:
                contexts[source_id] = write_context(db, source_id, documents, scope, dialogue, tokenizer)
            keys = [f'context/{source_id}']
            if record['task'] == 'summary':
                keys.append(f'native/{record["source_corpus"]}/{record["source_id"]}')
                keys.extend(f'text/{stable_id(normalize(doc["text"]).casefold())}' for doc in documents)
            else:
                keys.append(f'question/{stable_id(normalize(record["query"]).casefold())}')
            clusters.connect(keys)
            cluster_keys[parent_id] = keys[0]
            annotation = raw['answers'][record['generator']] if release == 'expertqa' else raw['annotation']
            raw_annotation = ({'claims': annotation['claims'], 'attribution': annotation['attribution'], 'metadata': raw['metadata']}
                              if release == 'expertqa' else {k: v for k, v in annotation.items() if k != 'document'})
            db.execute('INSERT INTO parent_output VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                       (parent_id, metadata[0], source_id, record['source_id'], '',
                        record['source_status'], record['native_split'],
                        record['query'] if record['task'] == 'qa' else None,
                        record['query'] if record['task'] == 'summary' else None,
                        record.get('source_field'), record['generator'], record['output'],
                        loc['path'], loc['line'], str(loc['record_id']), encoded(raw_annotation)))
            for index, unit in enumerate(units):
                sample_id = f'{parent_id}#s{index}'
                native, canonical, binary, native_binary, reasons = labels(record, unit, annotation, index)
                db.execute('INSERT INTO target_sentence VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (sample_id, parent_id, index, unit['text'], unit['start'], unit['end'], encoded(native),
                            canonical, binary, native_binary, unit['label_origin'], encoded(reasons),
                            encoded({k: unit[k] for k in ('error_types', 'error_span_indices', 'candidate_claim_indices') if k in unit}),
                            'UNALIGNED'))
                status = align_candidates(db, sample_id, unit, native_binary, record, annotation, contexts[source_id])
                if status != 'UNALIGNED':
                    db.execute('UPDATE target_sentence SET evidence_status=? WHERE sample_id=?', (status, sample_id))
    db.executemany('UPDATE parent_output SET source_cluster_id=? WHERE parent_id=?',
                   ((stable_id(clusters.root(key)), parent) for parent, key in cluster_keys.items()))
    db.commit()
    foreign_errors = db.execute('PRAGMA foreign_key_check').fetchall()
    integrity = db.execute('PRAGMA integrity_check').fetchone()[0]
    if foreign_errors or integrity != 'ok':
        raise ValueError(f'Invalid database: {integrity}, {foreign_errors[:4]}')
    tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    manifest = {
        'sentence_tokenizer': f'NLTK {nltk.__version__} English Punkt',
        'retrieval_candidates_per_target': CANDIDATE_LIMIT,
        'tables': {name: db.execute(f'SELECT count(*) FROM {name}').fetchone()[0] for name in tables},
        'input_sha256': {path: sha256(root / path) for path in sorted(input_paths)},
        'exclusions': {f'{release}/{reason}': n for (release, reason), n in sorted(exclusions.items())},
        'canonical_label_counts': dict(db.execute('SELECT coalesce(canonical_label, \'UNSPECIFIED\'), count(*) FROM target_sentence GROUP BY canonical_label')),
        'binary_label_counts': dict(db.execute('SELECT coalesce(cast(binary_label AS TEXT), \'UNASSIGNED\'), count(*) FROM target_sentence GROUP BY binary_label')),
        'native_binary_label_counts': dict(db.execute('SELECT coalesce(cast(native_binary_label AS TEXT), \'UNASSIGNED\'), count(*) FROM target_sentence GROUP BY native_binary_label')),
        'binary_deduplication': binary_deduplication_counts(db),
        'evidence_status_counts': dict(db.execute('SELECT evidence_status, count(*) FROM target_sentence GROUP BY evidence_status')),
    }
    db.close()
    return manifest


def binary_deduplication_counts(db):
    representatives, duplicates, conflicts, conflicting_rows = db.execute("""
        SELECT count(*) FILTER (WHERE label_conflict = 0),
               coalesce(sum(copies - 1) FILTER (WHERE label_conflict = 0), 0),
               count(*) FILTER (WHERE label_conflict = 1),
               coalesce(sum(copies) FILTER (WHERE label_conflict = 1), 0)
        FROM binary_input_groups WHERE sample_id = representative_id
    """).fetchone()
    return {'retained': representatives, 'duplicate_rows': duplicates,
            'conflicting_groups': conflicts, 'conflicting_rows': conflicting_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temp:
        destination = Path(temp) / 'build'
        destination.mkdir()
        manifest = build(args.root.resolve(), destination / 'benchmark.sqlite')
        (destination / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        destination.rename(output)
    print(json.dumps({'output': str(output), **manifest['tables'], 'evidence': manifest['evidence_status_counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
