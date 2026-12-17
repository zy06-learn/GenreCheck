#!/usr/bin/env python3
"""Produce review bundles, dimension eligibility, and Chinese delivery notes."""
import argparse
import collections
import csv
import hashlib
import json
import shutil
from pathlib import Path


def load(path):
    with path.open() as f:
        for line in f:yield json.loads(line)


def csvload(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def savecsv(path,rows):
    rows=list(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['empty']);w.writeheader();w.writerows(rows)


def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))


def main(root):
    assert (root/'VALIDATED').exists(),'Run independent corpus validation first'
    assert not (root/'DELIVERY_READY').exists(),'Refusing to overwrite finalized delivery'
    validation=json.loads((root/'reports/independent_validation.json').read_text())
    assert validation['status']=='PASS'
    # Each dimension has independent eligibility at each level; auxiliaries stay auxiliaries.
    dimension_counts=collections.Counter(); mechanism_overlap=collections.defaultdict(lambda:collections.defaultdict(set))
    workload=[]; candidates={}; pair_ids={x['parent_id'] for x in load(root/'indexes/paired_parents.jsonl')}
    selected=csvload(root/'review/case_selection.csv')
    requested={x['id'] for x in selected}
    events=list(load(root/'indexes/error_events.jsonl'))
    real_examples={}
    for e in events:
        key=(e['dataset'],e['native_type'])
        if key not in real_examples:
            real_examples[key]=e
            requested.add(e['parent_id'])
            selected.append({'id':e['parent_id'],'dataset':e['dataset'],'level':'summary','selection':'real_native_error:'+e['native_type']})
    parent_selections=collections.defaultdict(list); target_selections=collections.defaultdict(list)
    for x in selected:
        (parent_selections if x['level']=='summary' else target_selections)[x['id']].append(x['selection'])
    with (root/'indexes/dimension_eligibility.jsonl').open('w') as output:
        for level in ['summary','sentence']:
            for r in load(root/'indexes'/(level+'_gold_and_strata.jsonl')):
                if r['id'] in requested:candidates[r['id']]=r
                eligible=bool(r['gold'])
                for dim,role in r['roles'].items():
                    primary=eligible and role=='primary'
                    reason='reliable_binary_and_primary_role' if primary else 'no_reliable_binary' if not eligible else 'dataset_role_'+role
                    if dim=='dimension2' and primary:
                        reason='same_level_supported_control' if r['gold']=='Supported' else 'typed_negative' if r['native_error_types'] else 'negative_without_type_not_in_specific_error_groups'
                        primary=primary and (r['gold']=='Supported' or bool(r['native_error_types']))
                    mechanism=primary and dim=='dimension4' and r['summary_origin']=='model' and r['generation_mode'] in ['extractive','abstractive']
                    row={'id':r['id'],'parent_id':r['parent_id'],'dataset':r['dataset'],'level':level,
                         'dimension':dim,'dataset_role':role,'primary_eligible':primary,'reason':reason,
                         'mechanism_comparison_eligible':mechanism,'copying_available':dim=='dimension4' and eligible and r['copy'] is not None}
                    output.write(dump(row)+'\n')
                    dimension_counts[(dim,level,r['dataset'],role,primary)]+=1
                if level=='summary':
                    workload.append({k:r.get(k) for k in ['parent_id','dataset','gold','D_tokens','S_tokens','target_count','reliable_target_count','all_target_token_workload','B_repeated_D_fullS_tokens','sentence_quality_coverage_complete']})
                    if r['dataset']=='AggreFact' and eligible and r['summary_origin']=='model' and r['generation_mode'] in ['extractive','abstractive']:
                        mechanism_overlap[(r['subset'],r['source_group_id'])][r['generation_mode']].add(r['parent_id'])
    savecsv(root/'reports/dimension_eligibility_counts.csv',[
        {'dimension':d,'level':l,'dataset':ds,'role':role,'primary_eligible':ok,'N':n}
        for (d,l,ds,role,ok),n in sorted(dimension_counts.items())])
    savecsv(root/'reports/parent_workload.csv',workload)
    shared=[]
    for (component,source),modes in mechanism_overlap.items():
        if set(modes)=={'extractive','abstractive'}:
            shared.append({'dataset':'AggreFact','component':component,'source_group_id':source,
                           'extractive_parent_ids':dump(sorted(modes['extractive'])),'abstractive_parent_ids':dump(sorted(modes['abstractive']))})
    savecsv(root/'reports/mechanism_common_source_groups.csv',shared)
    # Materialize a small raw-preserving bundle, including target selections and boundary examples.
    target_rows={}
    for t in load(root/'views/sentence_candidates.jsonl'):
        if t['id'] in target_selections:
            target_rows[t['id']]=t; parent_selections[t['parent_id']].extend(target_selections[t['id']])
    parents={}
    with (root/'review/case_bundle.jsonl').open('w') as f:
        for row in load(root/'views/registry.jsonl'):
            pid=row['derived']['parent_id']
            if pid in parent_selections:
                parents[pid]=row
                target_cases=[t for t in target_rows.values() if t['parent_id']==pid]
                f.write(dump({**row,'selection_reasons':sorted(set(parent_selections[pid])),'selected_targets':target_cases})+'\n')
    real=[]
    for (ds,nt),e in real_examples.items():
        p=parents[e['parent_id']]
        native=e['native']
        text=native.get('summ_sent',native.get('sentence',native.get('text',p['raw']['summary'])))
        real.append({'dataset':ds,'native_type':nt,'parent_id':e['parent_id'],'event_id':e['event_id'],
                     'actual_annotated_text':text,'native_payload':dump(native),
                     'grounding_types':dump(e['unified_grounding_types']),'semantic_types':dump(e['unified_semantic_types']),
                     'native_only_types':dump(e['native_only_types']),'source_url':p['derived']['source_url'],
                     'note':'Actual released example, not the illustrative example from mapping dictionary.'})
    savecsv(root/'reports/error_type_real_examples.csv',real)
    savecsv(root/'review/case_selection_final.csv',selected)
    # Audit reports report observed coverage, never verifier scores or a measured latency claim.
    overview=csvload(root/'reports/dataset_overview.csv')
    checks=json.loads((root/'reports/preparation_checks.json').read_text())
    a=sum(int(r['summary_Supported'])+int(r['summary_Unsupported']) for r in overview if r['A_main']=='True')
    b=sum(int(r['sentence_Supported'])+int(r['sentence_Unsupported']) for r in overview if r['B_main']=='True')
    raw_id_counts=collections.defaultdict(collections.Counter)
    spelling=collections.Counter();discarded=[]
    for row in load(root/'views/registry.jsonl'):
        r,d=row['raw'],row['derived'];raw_id_counts[r['dataset']][r['record_id']]+=1
        if d['status'] in ['excluded','pending']:discarded.append({'parent_id':d['parent_id'],'dataset':r['dataset'],'status':d['status'],'reason':'|'.join(d['reason'])})
        if r['dataset']=='VeriGray':
            spelling.update(u['annotation'] for u in r['annotation']['sentences'])
    savecsv(root/'reports/released_ID_collisions.csv',[
        {'dataset':ds,'repeated_raw_IDs':sum(n>1 for n in c.values()),'records_with_repeated_ID':sum(n for n in c.values() if n>1)} for ds,c in raw_id_counts.items()])
    savecsv(root/'reports/record_exclusions_and_pending.csv',discarded)
    savecsv(root/'reports/VeriGray_state_spellings.csv',[{'raw_state':s,'N':n,'normalization':'casefold alias; native spelling retained'} for s,n in spelling.items()])
    lines=['# dgxspark 四维度数据准备与覆盖审计','',
           '状态：数据视图已生成，独立完整性校验 PASS。尚未运行 Verifier、计算 AUROC/AP 或测量推理成本。',
           '',f'原始记录 24,110 条全部登记。Track A 五个主数据集共 {a:,} 篇；Track B 四个主数据集共 {b:,} 个可靠目标句；完整 A/B 配对摘要 {len(pair_ids):,} 篇。',
           '', '一条原始记录为发布的 D＋候选 S＋原生标注；不是独立原文数。句级 N 是目标数。Supported 为支持，Unsupported 为不支持。',
           '', '| 数据集 | 原始 N | 整篇 S / U | 整篇待定 / 排除 | 句级 S / U | 句级待定 | 配对篇数 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in overview:
        native='原生专项保留' if int(r['specialized']) else r['summary_Supported']+' / '+r['summary_Unsupported']
        lines.append('|'+r['dataset']+'|'+r['raw_N']+'|'+native+'|'+r['summary_pending']+' / '+r['summary_excluded']+'|'+r['sentence_Supported']+' / '+r['sentence_Unsupported']+'|'+r['sentence_pending']+'|'+r['paired_parents']+'|')
    lines += ['', '## 维度与范围','',
              '- 维度一：A 主榜为 AggreFact、RAGTruth-Summary、UniSumEval、TofuEval、DiverseSumm-LongFormFact；B 主榜为后四个。DiaSumFact 仅为错误类型扩展，VeriGray 为支持边界辅助。',
              '- 维度二：RAGTruth、UniSumEval、TofuEval、DiaSumFact 的整篇和句级错误类型。两个统一字段保持分开，原生 21 个错误细类和 8 个独有分支都保留。每组使用同库、同粒度 Supported 控制；原生多标签不拆成独立样本。',
              '- 维度三：上述 B 四库同时做整篇与句级 D×完整 S 分层；句级另报目标长度；AggreFact 仅为整篇短输入参考。cl100k_base，不截断。parent_workload.csv 是输入长度工作量代理，包含所有目标的 D/S 重复输入；不是测得的推理成本，也不含尚未确定的提示词开销。',
              '- 维度四：A 五库、B 四库保留已核实的生成机制、摘要来源和独立复制指标；ExtEval 独立篇章专项。NEWSROOM 贪心最大片段定义，冻结正则词级分词、Unicode casefold，标点保留；本版指标应称为此分词变体，不能直接与其他 tokenizer 的数值混比。多文档禁止跨文档构造片段和 bigram。',
              '- 纯抽取/生成机制、人工/模型来源以及连续复制程度互相独立。明确的先抽取再改写流程记 hybrid；人工参考不据模型名推断机制。未知身份不补猜。',
              '', '## 输入与文件','',
              '- views/registry.jsonl：24,110 条 raw 原样保留，加派生字段。唯一 ID 含原文件行号；原始 record_id 仍原样保存，未做去重。',
              '- views/summary_candidates.jsonl、sentence_candidates.jsonl：整篇和句级候选及去向，句级保存完整 D/S、目标原文、字符范围、原生单元、对齐方式。',
              '- inputs/summary.jsonl、sentence.jsonl：可复用核验输入白名单；不含 gold、错误类型、人工解释或证据。B 使用完整 S 和 <TARGET> 标记，No-Fact 成本目标与质量标签分开。',
              '- indexes/*_gold_and_strata.jsonl、dimension_eligibility.jsonl、error_*_memberships.jsonl、paired_parents.jsonl：gold、独立维度资格、错误分组及共同摘要集合。相同输入只需按方法运行一次，各维度复用分数。',
              '- specialized/：SummEval 量表、ExtEval 原生篇章问题、LongEval 单元及逐个原始判断。三者不制造严格二值标签。',
              '- reports/：总表、标签/长度/复制分布、错误类型覆盖与共现、机制 8 格及其缺口、共同来源组、工作量、资格和去向。所有排名门槛按同库同粒度组独立检查 20 S / 20 U / 10 来源组；没有模型分数。',
              '- review/case_bundle.jsonl、case_selection_final.csv：小规模真实样本与边界阅读集。原生标注供复核，不是助手新增的人工专家 gold。',
              '- protocol/、code/、resources/、manifest.json、delivery_manifest.json：批准方案、冻结字典、实际代码和分句资源、输入/输出哈希。',
              '', '## 已核对的边界及限制','',
              f'- RAGTruth {checks["rag_spans"]:,} 个 span 全部坐标与文本一致；{checks["rag_cross_sentence_spans"]} 个跨句 span 保留全部重叠目标，相关句子不自动负标。{checks["rag_implicit_true_spans"]} 个 implicit_true span 在严格 D 支持边界下仍作为整篇错误。',
              '- RAGTruth 1 条原生 incorrect_refusal 输出排除；2 条 truncated 输出的可靠错误仍保留为整篇负例，末尾残句按文本检查进入待定。质量标记未改写。定义见 https://github.com/ParticleMedia/RAGTruth 。',
              '- UniSumEval 197 条 generation fail 全部排除；DiverseSumm 3 条 1. 和 1 条代码围栏占位输出排除。',
              '- VeriGray 原生状态大小写混用，通过显式 casefold 别名映射到已批准七种状态，原始值及旧 range 保留；No-Fact 不作负例，Ambiguous 待定。',
              f'- LongEval {checks["long_units"]:,} 个单元原始 votes 保留，{checks["long_ambiguous_units"]} 个多处匹配记位置歧义，没有按多数票或猜测生成句级标签。',
              '- 原生完整单元序列忽略空白后可重建 S 时，按整个顺序定位重复句；无法重建时只接受唯一文本匹配。DiaSumFact 两条覆盖不一致记录仅使用实际 S 内可靠定位的错误，未将 S 外标注带入。',
              '- 自动完整性检查采用单 Punkt 片段、字母内容、至少两个词、结束标点等保守规则。缩写误分、完整但无标点的句子也可能留待审查；通过规则不等于已证明语法与语义完整。待定目标不进句级质量统计。',
              '- 机制组中 AggreFact 已核实 extractive 为 849 S / 1 U，不足质量排名门槛；B 主库没有真抽取机制目标。逐字复制的 LLM 目标仍是生成机制。共同来源比较索引只提供可比较范围，不能消除所有系统/样本混杂。',
              '- 首轮重复原始 ID 触发安全停止；后续校验发现大小写别名需要适配。旧尝试保留在相邻 __incomplete / __superseded 目录，最终只使用本目录。',
              '- 原始目录与 benchmark_v1 未写入；未处理跨库重复、标注者分歧、dev/test 重划、下载补样、Verifier 实验。',
              '', '## 怎么开始阅读','',
              '先读 dataset_overview.csv 确认单位和规模，再看 error_type_real_examples.csv，把真实类型与原生解释对应起来；按 case_selection_final.csv 到 case_bundle.jsonl 阅读完整 D/S。随后用 length_and_copy_statistics.csv、stratum_coverage.csv 判断长度和机制分组是否稀疏。',
              '', '正式实验前还需要确认模型配置、硬件与时间预算、提示词、上下文上限、失败策略和成本计时协议；本轮不产生模型质量或效率结论。',
              '', '## 复现与校验','',
              'Python 环境：~/projects/summary-verification-benchmark/envs/main/bin/python。转换命令保存在 manifest.json，脚本拒绝覆盖已有输出；复现时给一个新的 --output。独立校验命令：',
              '', '```bash',
              '~/projects/summary-verification-benchmark/envs/main/bin/python code/validate_annotation_tracks.py ~/projects/summary-verification-benchmark/data/annotation_tracks_v1_20261011',
              '```','']
    (root/'README_ZH.md').write_text('\n'.join(lines))
    (root/'review/READ_CASES_ZH.md').write_text('阅读 case_bundle.jsonl 时先看 raw.sources 与 raw.summary，再看 selected_targets、原生 annotation 和派生 gold。selection_reasons 是选例理由；它不是新的事实性标注。\n\n人工复核尚未完成的目标保持 pending，不因缩写可能误分或文本可能完整而自动改成句级 gold。错误类型真实例子见 ../reports/error_type_real_examples.csv。\n')
    jsonfile={'status':'prepared_and_integrity_validated','Track_A_main':a,'Track_B_main':b,'paired_parents':len(pair_ids),
              'case_bundle_parents':len(parents),'real_error_examples':len(real),'no_verifier_executed':True,
              'assistant_case_review_status':'pending_separate_reading_notes','limitations':['Sentence boundary audit is conservative automatic screening, not exhaustive linguistic certification.','Sparse or absent mechanism groups remain sparse or absent.']}
    (root/'reports/delivery_summary.json').write_text(json.dumps(jsonfile,ensure_ascii=False,indent=2)+'\n')
    (root/'DELIVERY_READY').write_text('Data preparation and independent integrity validation complete. No verifier experiment executed.\n')
    print(json.dumps(jsonfile,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
