"""Offline final interpretation. Keep strict scoring and numeric salvage separate."""
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT,LLMConfig


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def diagnostic_prediction(text):
    """Only decode the explicit prediction object; never search arbitrary numbers."""
    m=re.search(r'"prediction"\s*:',text)
    if not m:
        return None
    try:
        obj,_=json.JSONDecoder().raw_decode(text[m.end():].lstrip())
        value=obj.get('neg_ratio')
        if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1:
            return float(value)
    except (ValueError,AttributeError):
        pass
    return None


def main():
    parent=PROJECT_ROOT/'runs/evaluation'
    retrieval=parent/'retrieval_20261017'
    multi=parent/'multi_real_20261017'
    target=parent/'summary_20261017'
    target.mkdir(exist_ok=True)
    results=json.loads((retrieval/'scores.json').read_text(encoding='utf-8'))
    base,bm25=results['results']
    improved=[]
    for a,b in zip(base['per_query'],bm25['per_query']):
        if a['split']=='test' and b['recall_at_3']>a['recall_at_3']:
            improved.append({'query_id':a['query_id'],'query':a['query'],'baseline':a['recall_at_3'],'bm25':b['recall_at_3']})
    rows=read_jsonl(multi/'runs.jsonl')
    gold={t['task_id']:t['true_value'] for t in json.loads((multi/'tasks_local_gold.json').read_text(encoding='utf-8'))}
    strict_pairs=[]
    diagnostic=[]
    for task_id in gold:
        a=next(r for r in rows if r['task_id']==task_id and r['config']=='single')
        b=next(r for r in rows if r['task_id']==task_id and r['config']=='multi')
        if a['numeric_error'] is not None and b['numeric_error'] is not None:
            strict_pairs.append({'task_id':task_id,'single_error':a['numeric_error'],'multi_error':b['numeric_error']})
        x,y=diagnostic_prediction(a['answer']),diagnostic_prediction(b['answer'])
        diagnostic.append({'task_id':task_id,'single_explicit_prediction':x,'multi_explicit_prediction':y,
                           'single_error':abs(x-gold[task_id]) if x is not None else None,
                           'multi_error':abs(y-gold[task_id]) if y is not None else None,
                           'official_scores_unchanged':True})
    ledger=read_jsonl(multi/'api_ledger.jsonl')
    tokens=sum(r.get('usage',{}).get('total_tokens',0) for r in ledger)
    assert len(ledger)<=24 and tokens==62393
    old=read_jsonl(PROJECT_ROOT/'runs/benchmark/ablation_20261016_v2_full/ablation_runs.jsonl')
    old_multi=[r for r in old if r['config']=='multi' and r['task_id'] in gold]
    old_phases=sum(len(r['component_status']) for r in old_multi)
    old_finished=sum(v=='model_finished' for r in old_multi for v in r['component_status'].values())
    new_multi=[r for r in rows if r['config']=='multi']
    new_phases=sum(len(r['component_status']) for r in new_multi)
    new_finished=sum(v=='model_finished' for r in new_multi for v in r['component_status'].values())
    summary={'retrieval':{'test_queries':15,'documents':12,'baseline_recall_at_3':base['recall_at_3'],
        'bm25_recall_at_3':bm25['recall_at_3'],'recall_gain_pp':results['delta']['recall_at_3_pp'],
        'baseline_mrr':base['mrr'],'bm25_mrr':bm25['mrr'],'improved_queries':improved,
        'scope':'macro over 15 source-grounded, single-event internal queries; 3 news summaries + 9 project cards; no independent relabeling'},
      'multi':{'strict_matched_numeric_pairs':strict_pairs,'diagnostic_only_explicit_prediction':diagnostic,
        'old_finished_phases':old_finished,'old_phases':old_phases,'new_finished_phases':new_finished,'new_phases':new_phases,
        'causal_comparison':False,'conclusion':'No strict paired numeric comparison is available; no evidence of accuracy improvement. One diagnostically salvageable pair has identical 0.27 predictions.',
        'budget_exhausted_before_last_single':True,'format_invalid_multi_high':True},
      'usage':{'requests':len(ledger),'tokens':tokens,'automatic_retries':0,'extra_requests_after_budget':0,
               'limit_semantics':'60000 response-after guard; last response crossed it, then last single was blocked'},
      'tests':{'evaluation_regression':6,'existing_rag_regression':8},
      'source_integrity':{str(p.relative_to(PROJECT_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            retrieval/'corpus.json',retrieval/'queries.json',retrieval/'scores.json',multi/'runs.jsonl',multi/'tasks_local_gold.json']}}
    (target/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 检索与多Agent复测结论','',
      '## 检索（离线）','',
      '| 方法 | Recall@3（15题宏平均） | MRR（全候选排名） |','|---|---:|---:|',
      f"| 关键词重合基线 | {base['recall_at_3']:.2%} | {base['mrr']:.4f} |",
      f"| 中文二元词BM25 | {bm25['recall_at_3']:.2%} | {bm25['mrr']:.4f} |",'',
      'Recall@3增加3.33个百分点，来自1道多证据查询召回补齐；MRR无提升。',
      '12份资料包括3份公开摘要、9份本地数据/方法卡片。相关性清单在排名前冻结，但由本轮编写、未独立复标。该内部小集较容易，不能写成生产检索准确率100%。','',
      '## 单/多Agent（真实API）','',
      '严格口径：两组各只有1/2题有有效数值，但有效题不同，共同有效配对数为0。因此两个组的MAE不可直接比较，不能认定多Agent准确率提升。',
      '高档题：single提交有效0.27；multi在格式错误的JSON中也写了0.27，严格协议判无效。只抽取明确prediction对象作诊断时，该题二者误差相同，均为0.03566；正式评分不改写。',
      '低档题：multi提交0.15，误差0.10652；single在全局护栏达到后被阻止，未发出该题请求。',
      f'阶段收敛：原同题multi正常结束{old_finished}/{old_phases}阶段，本轮{new_finished}/{new_phases}阶段。协议新增共同事实与两轮收敛，前后不构成严格因果对照，更不代表准确率提升。','',
      '## 使用量与文件','',
      f'真实请求{len(ledger)}次，{tokens:,} tokens，无自动重试；最后一条响应越过6万tokens响应后护栏，随后未继续调用。',
      'retrieval_20261017：语料、冻结问题、逐题排名与检索报告。',
      'multi_real_20261017：原始响应、每角色trace路径、正式评分、请求账本；原全量消融保持原样。',
      '6项评测回归与8项RAG回归通过。本轮没有足够配对证据来更新简历中的多Agent提升数字。','',
      '可写检索结果：在15条内部相关性标注查询上，BM25的Recall@3由关键词重合基线96.67%提升至100%，增加3.33个百分点，MRR为1.00；结果限定为单事件小型资料集。']
    text='\n'.join(lines)+'\n'
    (target/'report.md').write_text(text,encoding='utf-8')
    # Snapshot the evaluators alongside the frozen results, not just the retrieval algorithm.
    for n in ['26_retrieval_eval.py','27_small_multi_eval.py','28_evaluation_offline_test.py','29_analyze_small_eval.py']:
        shutil.copy2(PROJECT_ROOT/'scripts'/n,target/n)
    pack=PROJECT_ROOT/'HR_DEMO'
    for source,name in [(retrieval,'检索'),(multi,'多Agent'),(target,'汇总')]:
        dest=pack/'05_检索与多Agent复测'/name
        shutil.copytree(source,dest,dirs_exist_ok=True)
    for row in rows:
        for role,path in row['phase_traces'].items():
            p=Path(path)
            dest=pack/'05_检索与多Agent复测/多Agent/角色轨迹'/row['task_id']/row['config']
            dest.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest/(role+'.jsonl'))
    shutil.copy2(PROJECT_ROOT/'psyagent/rag.py',pack/'app/psyagent/rag.py')
    for n in ['26_retrieval_eval.py','27_small_multi_eval.py','28_evaluation_offline_test.py','29_analyze_small_eval.py']:
        shutil.copy2(PROJECT_ROOT/'scripts'/n,pack/'app/scripts'/n)
    shutil.copytree(retrieval,pack/'app/runs/evaluation/retrieval_20261017',dirs_exist_ok=True)
    with (pack/'00_先看这里.md').open('a',encoding='utf-8') as f:
        f.write('\n最新检索与多Agent复测见05_检索与多Agent复测/汇总/report.md：检索Recall@3 +3.33个百分点，MRR无变化；多Agent没有可认定准确率提升的严格配对结果。\n')
    with (PROJECT_ROOT/'README.md').open('a',encoding='utf-8') as f:
        f.write('\n## 检索与多Agent小规模复测（2026-10-17）\n\n结果见`runs/evaluation/summary_20261017/report.md`。离线12文档/15计分查询：关键词重合Recall@3 96.67%，BM25 100%，MRR均1.00；为单事件内部资料评测，不代表开放域效果。真实single/五角色multi复测共22请求、62393tokens，存在JSON格式失败和护栏阻止的任务，无严格配对数值样本，不能声称多Agent准确率提升。原全量实验未修改。\n')
    files=[p for p in pack.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    key=LLMConfig.api_key.encode()
    assert not key or not any(key in p.read_bytes() for p in files),'检测到配置的API key，停止交付'
    assert not any(p.name=='.env' for p in files)
    manifest=json.loads((pack/'manifest.json').read_text(encoding='utf-8'))
    manifest['files']={str(p.relative_to(pack)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.name!='manifest.json'}
    (pack/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'retrieval':summary['retrieval'],'strict_numeric_pairs':len(strict_pairs),
                      'old_role_finish':f'{old_finished}/{old_phases}','new_role_finish':f'{new_finished}/{new_phases}',
                      'requests':len(ledger),'tokens':tokens,'report':str(target/'report.md')},ensure_ascii=False))


if __name__=='__main__':
    main()
