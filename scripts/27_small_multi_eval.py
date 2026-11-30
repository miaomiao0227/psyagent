"""Two frozen estimation tasks x original single/five-role multi; <=24 real requests."""
import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT,LLMConfig
from psyagent.data import MeasurementView,TARGET_FIELDS
from psyagent.tools import registry
from psyagent.llm import LLMClient,LLMError,parse_json_loose
from psyagent.agents.providers import LLMProvider,NativeToolProvider,ProviderError,FakeProvider
from psyagent.agents.orchestrator import Orchestrator,CONFIGS
from psyagent.benchmark.runner import prepare_tasks,RESPONSE_FORMAT,score_final


class SmokeClient(LLMClient):
    def __init__(self,out):
        super().__init__(max_retries=1,timeout=75)
        self.out=out
        self.attempts=0
        (out/'api_responses').mkdir(exist_ok=True)

    def ledger(self):
        data={'request_attempts':self.attempts,'total_tokens':self.usage.total_tokens,
              'request_limit':24,'token_limit':60000,'response_token_limit':800,
              'semantics':'gate before request and after usage; an in-flight response can cross total token limit'}
        (self.out/'request_ledger.json').write_text(json.dumps(data,indent=2),encoding='utf-8')

    def post_chat(self,payload,*,tag='',max_retries=None):
        if self.attempts>=24 or self.usage.total_tokens>=60000:
            raise LLMError('本轮授权请求/token护栏达到上限；不追加请求')
        self.attempts+=1
        self.ledger()
        try:
            response=super().post_chat({**payload,'max_tokens':800},tag=tag,max_retries=1)
            (self.out/'api_responses'/f'{self.attempts:02d}.json').write_text(json.dumps(response,ensure_ascii=False,indent=2),encoding='utf-8')
            row={'attempt':self.attempts,'tag':tag,'usage':response.get('usage'),
                 'finish_reason':(response.get('choices') or [{}])[0].get('finish_reason')}
            return response
        except Exception as exc:
            row={'attempt':self.attempts,'tag':tag,'error':str(exc)}
            raise
        finally:
            self.ledger()
            with (self.out/'api_ledger.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')


class TwoRoundProvider(LLMProvider):
    def __init__(self,client=None,dry=False,topic=''):
        self.client=client
        self.real=NativeToolProvider(client) if client else None
        self.dry=dry
        self.topic=topic
        self.counts=defaultdict(int)
        self.fake={}
        self.name='fake' if dry else 'native'
    @property
    def model(self):
        return 'fake-model' if self.dry else self.client.model
    def complete(self,messages,tools=None,temperature=None,tag=''):
        role=tag.split(':step')[0]
        self.counts[role]+=1
        n=self.counts[role]
        if n>2:
            raise ProviderError('两轮小规模协议已结束，不再请求')
        if n==2:
            messages=list(messages)+[{'role':'user','content':'小规模验证：现在必须停止调用工具，基于已有材料输出最终JSON。answer不超过150字、evidence不超过3条，不展开其他任务。估计值必须标为预测，证据不足也要明确说明。'}]
            tools=[]
        if self.dry:
            if role not in self.fake:
                self.fake[role]=FakeProvider(plan=[('get_event_profile',{'topic':self.topic})],
                    final_answer=json.dumps({'answer':'显式FakeProvider，仅验证编排，不衡量质量。',
                       'prediction':{'neg_ratio':.2,'tier':'mid','confidence':'low'},'evidence':[],'limitations':['dry-run']},ensure_ascii=False))
            response=self.fake[role].complete(messages,tools,temperature,tag)
        else:
            response=self.real.complete(messages,tools,temperature,tag)
        if response.finish_reason=='length':
            raise ProviderError('响应截断，不当作成功答案')
        if n==2 and response.tool_calls:
            raise ProviderError('最终轮仍请求工具，终止且不追加API')
        return response


def summarize(rows,config):
    rs=[r for r in rows if r['config']==config]
    valid=[r for r in rs if r['numeric_error'] is not None]
    return {'config':config,'n':len(rs),'numeric_coverage':len(valid)/len(rs) if rs else 0,
      'mae':sum(r['numeric_error'] for r in valid)/len(valid) if valid else None,
      'tier_accuracy':sum(r['tier_correct'] for r in rs)/len(rs) if rs else 0,
      'selected_completion_rate':sum(r['selected_finished'] for r in rs)/len(rs) if rs else 0,
      'all_component_completion_rate':sum(not r['failed_components'] for r in rs)/len(rs) if rs else 0,
      'tokens':sum(r['tokens'] for r in rs)}


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--allow-api',action='store_true')
    mode.add_argument('--dry-run',action='store_true')
    ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args()
    out=args.out_dir
    if (out/'manifest.json').exists():
        ap.error('使用新目录，禁止覆盖已有实验')
    out.mkdir(parents=True,exist_ok=True)
    selected={t['task_id']:t for t in prepare_tasks() if t['task_id'] in ('est_00_high','est_08_low')}
    order=[('est_00_high','single'),('est_00_high','multi'),('est_08_low','multi'),('est_08_low','single')]
    tasks=list(selected.values())
    (out/'tasks_local_gold.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'protocol':'bounded-two-rounds-shared-observations-v1','mode':'dry-run' if args.dry_run else 'real-api',
      'model':'fake-model' if args.dry_run else LLMConfig.model,'temperature':0,
      'status':'frozen_before_requests','task_order':order,'max_requests':24,'max_tokens':60000,'max_output_tokens':800,
      'selection':'first frozen high task and first frozen low task, not selected by new outcomes',
      'original_configs':{k:CONFIGS[k] for k in ('single','multi')},
      'final_selection':'single=solo;multi=measurer, no gold-based role selection',
      'difference_from_old_experiment':'same tasks/labels and role definitions, but explicit common facts/prior and at most two calls per role; not an exact replication',
      'limitations':['2 tasks, one repeat; no statistical claims','multi has more total inference than single',
                      'label-reference global prior includes evaluation events; unchanged prior is given to both'],
      'task_sha256':hashlib.sha256((out/'tasks_local_gold.json').read_bytes()).hexdigest()}
    def save_manifest():
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    save_manifest()
    for rel in ['psyagent/agents/core.py','psyagent/agents/orchestrator.py','psyagent/tools/__init__.py',
                'psyagent/benchmark/evaluator.py','psyagent/benchmark/runner.py','scripts/27_small_multi_eval.py']:
        dest=out/'source'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(PROJECT_ROOT/rel,dest)
    client=SmokeClient(out) if args.allow_api else None
    rows=[]
    view=MeasurementView()
    ref=registry.call('get_label_reference',view,{'field':'neg_ratio'})
    if not ref.ok:
        raise ValueError(ref.error)
    prior={k:ref.data[k] for k in ('quantiles','mean','n_events','min_comments') if k in ref.data}
    if not prior.get('quantiles'):
        raise ValueError('缺少全局分位数参照')
    manifest['status']='running'
    save_manifest()
    for task_id,config in order:
        task=selected[task_id]
        topic=task['meta']['topic']
        ev=view.get_event(topic)
        assert not set(ev.facts)&set(TARGET_FIELDS)
        packet={'topic':topic,'n_comments':ev.n_comments,'facts':ev.facts,'label_reference_prior':prior}
        question=task['question']+'\n共同可观测材料（不是目标真值）：'+json.dumps(packet,ensure_ascii=False)+\
                 '\n本轮只回答这一数值估计任务。最终answer不超过150字，evidence不超过3条；不展开通用报告。'
        provider=TwoRoundProvider(client,args.dry_run,topic)
        started=time.perf_counter()
        result=Orchestrator(provider,registry,view,max_workers=1,verbose=False,max_role_tokens=15000).run(
            config,topic,question=question,primary_role='measurer',response_format=RESPONSE_FORMAT,
            extras={'task_id':task_id,'protocol':manifest['protocol'],'model':provider.model})
        if args.allow_api:
            score,eval_trace=score_final(task,result,config)
            error=score.numeric_error
            tier_correct=bool(score.tier_correct)
        else:
            error,tier_correct,eval_trace=None,False,''
        phase=result.extras['selected_phase']
        selected_result=result.role_results.get(phase)
        row={'task_id':task_id,'config':config,'topic':topic,'mode':manifest['mode'],
             'answer':result.final_answer,'numeric_error':error,'tier_correct':tier_correct,
             'selected_finished':bool(selected_result and selected_result.stopped_reason=='model_finished' and not selected_result.error),
             'component_status':result.extras['component_status'],'failed_components':result.extras['failed_components'],
             'selected_phase':phase,'tokens':result.total_tokens,'elapsed_seconds':round(time.perf_counter()-started,2),
             'phase_traces':{k:r.trace_path for k,r in result.role_results.items()},'eval_trace':eval_trace}
        rows.append(row)
        with (out/'runs.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        manifest.update(completed_runs=len(rows),requests=client.attempts if client else 0,tokens=client.usage.total_tokens if client else 0)
        save_manifest()
        print(json.dumps({k:row[k] for k in ('task_id','config','selected_finished','numeric_error','component_status')},ensure_ascii=False),flush=True)
    summaries=[summarize(rows,c) for c in ('single','multi')]
    old=[json.loads(line) for line in (PROJECT_ROOT/'runs/benchmark/ablation_20261016_v2_full/ablation_runs.jsonl').read_text(encoding='utf-8').splitlines()]
    old_comparison=[{'task_id':r['task_id'],'config':r['config'],'numeric_error':r['score']['numeric_error'],
                     'tier_correct':r['score']['tier_correct']} for r in old if (r['task_id'],r['config']) in order]
    pairs=[]
    for task_id in selected:
        a=next(r for r in rows if r['task_id']==task_id and r['config']=='single')
        b=next(r for r in rows if r['task_id']==task_id and r['config']=='multi')
        pairs.append({'task_id':task_id,'single_error':a['numeric_error'],'multi_error':b['numeric_error'],
                      'multi_better':b['numeric_error']<a['numeric_error'] if a['numeric_error'] is not None and b['numeric_error'] is not None else None})
    (out/'scores.json').write_text(json.dumps({'summaries':summaries,'paired_tasks':pairs,'old_same_tasks':old_comparison},ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 两题单/多Agent小规模复测','',
      '保留原single与五角色multi，固定两题与输出角色；同一题给出相同可观测事实和全局先验，每角色最多两轮。',
      '本轮协议与旧全量实验不完全相同，前后差异不能直接归因为某一修复；先看本轮单/多Agent配对结果。','',
      '| 配置 | 数值覆盖率 | MAE | 分档准确率 | 选中阶段完成率 | 全组件完成率 |','|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f"| {s['config']} | {s['numeric_coverage']:.1%} | {s['mae'] if s['mae'] is not None else 'NA'} | {s['tier_accuracy']:.1%} | {s['selected_completion_rate']:.1%} | {s['all_component_completion_rate']:.1%} |")
    lines+=['','API请求：'+str(client.attempts if client else 0)+'；tokens：'+str(client.usage.total_tokens if client else 0),
            '仅2题、单次运行。缺少数值时不填零误差；不得只挑较好角色或题目。dry-run不产生质量结论。',
            '旧同题结果仅作诊断，完整记录见scores.json；原100次任务实验未修改。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest['status']='completed' if all(r['selected_finished'] for r in rows) else 'completed_with_failures'
    save_manifest()
    print(json.dumps({'summaries':summaries,'requests':client.attempts if client else 0,'tokens':client.usage.total_tokens if client else 0,'output':str(out)},ensure_ascii=False))


if __name__=='__main__':
    main()
