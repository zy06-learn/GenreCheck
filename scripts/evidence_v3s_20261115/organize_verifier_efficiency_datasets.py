#!/usr/bin/env python3
"""Organize the six selected releases without modifying their raw views."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import nltk
from nltk.tokenize.punkt import PunktTokenizer


RAW = Path('data/datasets_raw_20261008')
EXPERT = Path('data/candidates_20261007/repos/chaitanyamalaviya__ExpertQA/data/lfqa/rand_test.jsonl')
SUBSETS = {
    'cnndm': ('news', 'cnn_dm'),
    'cnn/dm': ('news', 'cnn_dm'),
    'recent news': ('news', 'recent_news'),
    'diversesumm': ('news', 'diversesumm'),
    'pubmed': ('biomedical_research', 'pubmed'),
    'govreport': ('government_reports', 'govreport'),
    'meetingbank': ('municipal_meetings', 'meetingbank'),
    'mediasum': ('broadcast_interviews', 'mediasum'),
    'dialogsum': ('everyday_dialogue', 'dialogsum'),
}
INPUTS = {
    'MSumBench-en': 'msumbench',
    'UniSumEval': 'unisumeval',
    'TofuEval': 'tofueval',
    'DiverseSumm-LongFormFact': 'diversesumm_longformfact',
    'RAGTruth-Summary': 'ragtruth',
    'RAGTruth-QA': 'ragtruth',
}
POINT = re.compile(r'(?m)^\s*(?:[-*•]|\d+[.)])\s+')
PASSAGE = re.compile(r'(?im)^passage\s+(\d+)\s*:[ \t]*')
FACTUAL_TEXT = re.compile(r'[^\W_]')


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            yield line_number, json.loads(line)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def normalize(text):
    return ' '.join(text.split())


def native_units(name, annotation):
    if name == 'TofuEval':
        for sentence in annotation['sentences']:
            yield sentence['summ_sent'], {'yes': True, 'no': False}[sentence['sent_label']], sentence.get('type')
        return
    text_key, label_key, positive, error_key = {
        'MSumBench-en': ('summary_sentence', 'fv_label', 1, 'fv_error_type'),
        'UniSumEval': ('sentences', 'fact_verification_label', 0, 'fact_verification_error_type'),
        'DiverseSumm-LongFormFact': ('summary_sentence', 'faithfulness_sentence', 1, None),
    }[name]
    texts, labels = annotation.get(text_key) or [], annotation.get(label_key) or []
    errors = annotation.get(error_key) or []
    if len(texts) != len(labels):
        raise ValueError(f'{name}: {len(texts)} units but {len(labels)} labels')
    for i, (text, label) in enumerate(zip(texts, labels)):
        if not isinstance(text, str) or label not in (0, 1):
            raise ValueError(f'{name}: invalid native unit {i}')
        yield text, label == positive, errors[i] if i < len(errors) else None


def label(supported):
    return 'Supported' if supported else 'Unsupported'


def indexed_spans(output, texts):
    chars = [(i, c) for i, c in enumerate(output) if not c.isspace()]
    compact = ''.join(c for _, c in chars)
    units = [''.join(text.split()) for text in texts]
    if ''.join(units) == compact:
        offset = 0
        for unit in units:
            end = offset + len(unit)
            yield (chars[offset][0], chars[end - 1][0] + 1) if unit else (None, None)
            offset = end
        return
    for unit in units:
        start = compact.find(unit) if unit else -1
        if start == -1 or compact.find(unit, start + 1) != -1:
            yield None, None
        else:
            yield chars[start][0], chars[start + len(unit) - 1][0] + 1


def target(text, span, origin, native_label=None, gold=None, review=(), **details):
    return {
        'text': text, 'start': span[0], 'end': span[1],
        'label_origin': origin, 'native_label': native_label,
        'label': gold if not review else None, 'review_reasons': list(review),
        **details,
    }


def native_targets(name, row, tokenizer):
    units = list(native_units(name, row['annotation']))
    output = row['summary'] or ''
    for (text, supported, errors), span in zip(units, indexed_spans(output, [u[0] for u in units])):
        reasons = []
        if span[0] is None:
            reasons.append('unresolved_output_offset')
        if not FACTUAL_TEXT.search(text) or len(tokenizer.tokenize(text)) != 1:
            reasons.append('native_unit_boundary_review')
        yield target(text, span, 'native_sentence', label(supported), label(supported), reasons, error_types=errors)


def rag_targets(row, tokenizer, task):
    output = row['summary']
    spans = list(tokenizer.span_tokenize(output))
    boundaries = [set() for _ in spans]
    mapped = [[] for _ in spans]
    flags = row['annotation']['labels']
    for index, error in enumerate(flags):
        start, end = error['start'], error['end']
        if not 0 <= start < end <= len(output) or output[start:end] != error['text']:
            raise ValueError(f'Invalid RAGTruth offsets for {row["record_id"]}')
        hits = [i for i, (left, right) in enumerate(spans) if max(left, start) < min(right, end)]
        if len(hits) == 1 and spans[hits[0]][0] <= start and end <= spans[hits[0]][1]:
            mapped[hits[0]].append(index)
        else:
            for i in hits or range(len(spans)):
                boundaries[i].add('ambiguous_error_span_boundary')
    previous_end = 0
    for i, (start, end) in enumerate(spans):
        text = output[start:end]
        if task == 'qa' and (POINT.search(output[previous_end:end]) or '\n' in text or ':' == text.rstrip()[-1:]):
            boundaries[i].add('qa_list_or_fragment_boundary')
        if not FACTUAL_TEXT.search(text):
            boundaries[i].add('nonlinguistic_target')
        gold = label(not mapped[i])
        yield target(text, (start, end), 'derived_from_ragtruth_spans', gold, gold,
                     sorted(boundaries[i]), error_span_indices=mapped[i],
                     error_types=[flags[j]['label_type'] for j in mapped[i]])
        previous_end = end


def rag_passages(sources):
    if len(sources) != 1:
        raise ValueError('Expected one packed RAGTruth QA source')
    text = sources[0]
    starts = list(PASSAGE.finditer(text))
    if [match.group(1) for match in starts] != ['1', '2', '3']:
        raise ValueError('Expected three ordered RAGTruth QA passages')
    bounds = [match.start() for match in starts[1:]] + [len(text)]
    return [text[match.end():end].strip() for match, end in zip(starts, bounds)]


def parent(dataset, subset, task, category, protocol, row, path, line):
    return {
        'id': f'{dataset}/{subset}/{row["record_id"]}', 'dataset': dataset,
        'task': task, 'category': category, 'source_corpus': subset, 'protocol': protocol,
        'native_split': row['split'], 'source_id': str(row['doc_id']),
        'raw_input': {'path': str(path), 'line': line, 'record_id': row['record_id']},
        'sources': row['sources'], 'source_status': row['source_status'], 'query': row['query'],
        'output': row['summary'] or '', 'generator': row['generator'],
    }


def build_native(root, tokenizer, exclusions, retain_shared_sources=False):
    msum_meeting_ids = set()
    for name, dataset in INPUTS.items():
        path = RAW / f'{name}.jsonl'
        for line, row in read_rows(root / path):
            task = 'qa' if name == 'RAGTruth-QA' else 'summary'
            raw_subset = row['subset'].rsplit('/', 1)[-1].lower() if row['subset'] != 'CNN/DM' else 'cnn/dm'
            if task == 'qa':
                category, subset = 'everyday_web', 'ms_marco'
            elif raw_subset in SUBSETS:
                category, subset = SUBSETS[raw_subset]
            else:
                exclusions[dataset, 'other_source_genre'] += 1
                continue
            if name in ('MSumBench-en', 'UniSumEval'):
                generator = row['generator'].lower()
                if generator in {'bart', 't5'} or generator.startswith(('facebook/bart-', 'linydub/bart-', 'csebuetnlp/mt5_')):
                    exclusions[dataset, 'bart_or_t5'] += 1
                    continue
                if subset == 'meetingbank':
                    if name == 'MSumBench-en':
                        msum_meeting_ids.add(row['doc_id'])
                    elif not retain_shared_sources and row['doc_id'] in msum_meeting_ids:
                        exclusions[dataset, 'same_msumbench_meeting_source_id'] += 1
                        continue
            protocol = 'general_summary'
            if name.startswith('RAGTruth'):
                if row['annotation']['quality'] != 'good':
                    exclusions[dataset, row['annotation']['quality']] += 1
                    continue
                if task == 'qa':
                    protocol = 'fixed_web_passages'
                    row['sources'] = rag_passages(row['sources'])
                targets = list(rag_targets(row, tokenizer, task))
            else:
                if name == 'TofuEval':
                    protocol = 'topic_focused_summary'
                elif name == 'DiverseSumm-LongFormFact':
                    protocol = 'multi_document_summary'
                targets = list(native_targets(name, row, tokenizer))
            if not targets:
                exclusions[dataset, 'no_sentence_annotation'] += 1
                continue
            if not row['sources'] or row['doc_id'] is None:
                raise ValueError(f'Missing source for {name} {row["record_id"]}')
            yield parent(dataset, subset, task, category, protocol, row, path, line), targets


def normalize_claim(text):
    return normalize(re.sub(r'\[\d+(?:\s*[,–-]\s*\d+)*\]', '', text).casefold()).rstrip('.!? ')


def build_expert(root, tokenizer):
    for line, item in read_rows(root / EXPERT):
        question = item['question']
        source_id = hashlib.sha256(question.encode()).hexdigest()[:20]
        for generator, answer in item['answers'].items():
            output = answer['answer_string']
            claims = answer['claims']
            sources = list(dict.fromkeys(piece for claim in claims for piece in claim.get('evidence', [])))
            row = {
                'record_id': f'{source_id}/{generator}', 'doc_id': source_id, 'split': 'rand_test',
                'sources': sources, 'source_status': 'citation_passages_from_release', 'query': question,
                'summary': output, 'generator': generator,
            }
            spans = list(tokenizer.span_tokenize(output))
            texts = [normalize_claim(output[start:end]) for start, end in spans]
            aligned = defaultdict(list)
            for i, claim in enumerate(claims):
                text = normalize_claim(claim['claim_string'])
                hits = [j for j, sentence in enumerate(texts) if text and text in sentence]
                if len(hits) == 1:
                    aligned[hits[0]].append(i)
            record = parent('expertqa', 'expertqa', 'qa', 'expert_long_form', 'citation_attribution_review', row, EXPERT, line)
            record['source_field'] = item['metadata']['field']
            targets = [target(output[start:end], (start, end), 'expertqa_claim_attribution', review=('needs_fixed_context_sentence_gold',),
                              candidate_claim_indices=aligned[i], citation_support=[claims[j]['support'] for j in aligned[i]])
                       for i, (start, end) in enumerate(spans)]
            yield record, targets


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def summarize(records, targets):
    counts = Counter(row['label'] or 'review' for row in targets)
    return {'sources': len({row['source_id'] for row in records}), 'outputs': len(records),
            'sentences': len(targets), 'supported': counts['Supported'],
            'unsupported': counts['Unsupported'], 'review': counts['review']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    tokenizer = PunktTokenizer('english')
    exclusions = Counter()
    groups = defaultdict(lambda: ([], []))
    ids = set()
    for stream in (build_native(root, tokenizer, exclusions), build_expert(root, tokenizer)):
        for record, units in stream:
            record_id = record['id']
            if record_id in ids:
                raise ValueError(f'Duplicate record ID {record_id}')
            ids.add(record_id)
            key = record['task'], record['category'], record['dataset'], record['source_corpus']
            records, targets = groups[key]
            for i, unit in enumerate(units):
                start, end = unit['start'], unit['end']
                if start is not None and normalize(record['output'][start:end]) != normalize(unit['text']):
                    raise ValueError(f'Invalid sentence offset for {record_id} #{i}')
                targets.append({'id': f'{record_id}#s{i}', 'record_id': record_id,
                                'sentence_index': i, 'native_split': record['native_split'], **unit})
            records.append(record)

    inputs = {str(p): sha256(root / p) for p in [*(RAW / f'{name}.jsonl' for name in INPUTS), EXPERT]}
    table = ['| 任务 | 来源类别 | 数据 × 子集 | 来源 | 输出 | 句单元 | 支持 | 不支持 | 待审 |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    manifest = {'datasets': sorted(set(INPUTS.values()) | {'expertqa'}), 'tokenizer': f'NLTK {nltk.__version__} English Punkt',
                'input_sha256': inputs, 'partitions': [],
                'exclusions': {f'{ds}/{reason}': n for (ds, reason), n in sorted(exclusions.items())}}
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as staging:
        dest = Path(staging) / 'data'
        for key, (records, targets) in sorted(groups.items()):
            task, category, dataset, subset = key
            base = Path(task, category, f'{dataset}__{subset}')
            write_jsonl(dest / base / 'records.jsonl', records)
            write_jsonl(dest / base / 'sentences.jsonl', targets)
            by_split = {}
            for split in sorted({row['native_split'] or 'unspecified' for row in records}):
                by_split[split] = summarize([r for r in records if (r['native_split'] or 'unspecified') == split],
                                           [r for r in targets if (r['native_split'] or 'unspecified') == split])
            totals = summarize(records, targets)
            manifest['partitions'].append({'path': str(base), 'task': task, 'category': category, 'dataset': dataset,
                                           'source_corpus': subset, 'by_split': by_split, **totals})
            table.append(f'| {task} | {category} | {dataset} · {subset} | ' + ' | '.join(str(n) for n in totals.values()) + ' |')
        (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        (dest / 'README_ZH.md').write_text(
            '# Summary 与 QA 核验数据清单\n\n'
            'Summary 按来源分为新闻、生物医学研究、市政会议、政府报告、广播访谈、日常对话六类。新闻下区分单篇和多篇输入。QA 按来源分为日常网页问答和专家领域长问答两类。\n\n'
            '`records.jsonl` 保存来源、问题或主题、原始输出与回查路径。`sentences.jsonl` 保存目标句、原始偏移、标签来源与复核状态。按 `record_id` 连接。'
            '`native_split` 保留发布划分，null 表示发布方未给划分。`label` 为 null 的句子待复核。RAGTruth 的标签从原始错误 span 派生，ExpertQA 保留原生 claim 支持信息，句级 gold 待审。来源计数为每个分区内去重。\n\n'
            + '\n'.join(table) + '\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        dest.rename(output)
    print(f'{output}: {len(manifest["datasets"])} datasets, {len(groups)} partitions, {len(ids)} records')


if __name__ == '__main__':
    main()
