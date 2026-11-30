"""Frozen two-task x three-policy comparison with preallocated independent quotas."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT,LLMConfig
from psyagent.data import MeasurementView,TARGET_FIELDS
from psyagent.tools import registry
from psyagent.benchmark.runner import prepare_tasks
from psyagent.collaboration import RequestPool,JsonSession,CollaborativePredictor


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--allow-api',action='store_true')
    ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/evaluation/collaboration_v2_20261017')
    args=ap.parse_args()
    if not args.allow_api:
        ap.error('需要显式--allow-api；离线测试用33_v2_offline_test.py')
    out=args.out_dir
    if (out/'manifest.json').exists():
        ap.error('已有运行，不覆盖也不自动重试')
    out.mkdir(parents=True,exist_ok=True)
    task_ids=['est_00_high','est_08_low']
    tasks={t['task_id']:t for t in prepare_tasks() if t['task_id'] in task_ids}
    strategies=['single','single_self_review','collaborative']
    max_calls={'single':1,'single_self_review':3,'collaborative':5}
    allocation={t+'__'+s:{'max_calls':max_calls[s],'max_tokens':12000} for t in task_ids for s in strategies}
    manifest={'protocol':'collaborative-shared-findings-json-v2','model':LLMConfig.model,'status':'frozen_before_requests',
      'task_ids':task_ids,'strategies':strategies,'temperature':0,'allocations':allocation,
      'max_requests':18,'total_token_guard':72000,'max_output_tokens':800,
      'selection':'fixed original high/low tasks, not new-result selection',
      'no_gold_in_prompts':True,'no_local_prediction_in_prompts':True,
      'scope':'2 tasks, one repeat; strategies have different actual inference, not causal proof of role advantage'}
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    save()
    (out/'tasks_local_gold.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    for path in ['psyagent/collaboration.py','scripts/32_paired_collaboration_eval.py']:
        dest=out/'source'/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(PROJECT_ROOT/path,dest)
    pool=RequestPool(out,allocation)
    view=MeasurementView()
    prior=registry.call('get_label_reference',view,{'field':'neg_ratio'}).data
    prior={k:prior[k] for k in ['mean','quantiles'] if k in prior}
    rows=[]
    from langgraph.checkpoint.sqlite import SqliteSaver
    for i,task_id in enumerate(task_ids):
        # Each task's three policies are completed before the next task. Rotate order.
        order=strategies[i:]+strategies[:i]
        task=tasks[task_id]
        ev=view.get_event(task['meta']['topic'])
        assert not set(ev.facts)&set(TARGET_FIELDS)
        packet={'question':task['question'],'topic':ev.topic,'facts':ev.facts,'prior':prior,
                'note':'这些都是可观测事实与全局先验，不含事件目标标签。属地类别不等于国内省级地区。'}
        for strategy in order:
            key=task_id+'__'+strategy
            workflow=CollaborativePredictor(JsonSession(pool,key))
            config={'configurable':{'thread_id':key}}
            error=None
            with SqliteSaver.from_conn_string(str(out/key/'checkpoints.sqlite')) as saver:
                graph=workflow.graph(strategy,saver)
                try:
                    state=graph.invoke({'packet':packet,'revised':False,'status':'running'},config)
                    prediction=state['draft']['prediction']
                    value=prediction['neg_ratio']
                    tier=prediction['tier']
                    valid=True
                except Exception as exc:
                    state=dict(graph.get_state(config).values)
                    value,tier,valid=None,None,False
                    error=f'{type(exc).__name__}: {exc}'
            row={'task_id':task_id,'strategy':strategy,'valid':valid,'error':error,'prediction':value,'tier':tier,
                 'absolute_error':abs(value-task['true_value']) if valid else None,
                 'tier_correct':valid and tier==task['tier'],
                 'status':state.get('status','failed') if valid else 'failed',
                 'calls':pool.groups[key]['attempts'],'tokens':pool.groups[key]['tokens'],
                 'revised':state.get('revised',False),'semantic_rereview_after_revision':False}
            (out/key/'result.json').write_text(json.dumps({'state':state,'score':row},ensure_ascii=False,indent=2),encoding='utf-8')
            rows.append(row)
            with (out/'runs.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
            manifest.update(status='running',finished_runs=len(rows))
            save()
            print(json.dumps(row,ensure_ascii=False),flush=True)
    stats=[]
    for strategy in strategies:
        rs=[r for r in rows if r['strategy']==strategy]
        valid=[r for r in rs if r['valid']]
        stats.append({'strategy':strategy,'n':len(rs),'coverage':len(valid)/len(rs),
          'accuracy':sum(r['tier_correct'] for r in rs)/len(rs),
          'mae':sum(r['absolute_error'] for r in valid)/len(valid) if valid else None,
          'calls':sum(r['calls'] for r in rs),'tokens':sum(r['tokens'] for r in rs)})
    common=[t for t in task_ids if all(r['valid'] for r in rows if r['task_id']==t)]
    (out/'scores.json').write_text(json.dumps({'summaries':stats,'all_three_valid_tasks':common,'rows':rows},ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 独立配额与真实协作复测','',
      '相同两题、相同事实与全局先验，JSON输出模式加类型/数值/分档校验；各组独立配额，不借用其他组预算。',
      '协作路径：结构研究员＋独立反证研究员→综合分析→Critic→有问题才修订；单Agent自检作为额外推理对照。','',
      '| 策略 | 有效覆盖率 | 分档准确率 | MAE | 请求 |','|---|---:|---:|---:|---:|']
    for s in stats:
        lines.append(f"| {s['strategy']} | {s['coverage']:.1%} | {s['accuracy']:.1%} | {s['mae']} | {s['calls']} |")
    lines+=['',f'三组共同有效题数：{len(common)}。仅两题单次结果，不能推断总体效果或显著性。',
      '不同策略实际推理次数不同，配额相同不等于实际计算相同；单Agent自检有助于诊断但不能完全消除推理量差异。',
      '目标标签仅用于本地评分；不把本地模型预测直接给LLM，避免模型工具掩盖策略差异。',
      '修订后进行程序校验，不追加第二轮语义Critic，不声称所有结论已完成语义验证。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest.update(status='completed' if all(r['valid'] for r in rows) else 'completed_with_failures',
                    requests=sum(g['attempts'] for g in pool.groups.values()),tokens=sum(g['tokens'] for g in pool.groups.values()),
                    common_valid_tasks=common)
    save()
    print(json.dumps({'summaries':stats,'common_valid_tasks':common,'requests':manifest['requests'],'tokens':manifest['tokens']},ensure_ascii=False))


if __name__=='__main__':
    main()
