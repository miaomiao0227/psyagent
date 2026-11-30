"""Frozen, checkpointed ablation evaluation; no gold-based answer selection."""
from __future__ import annotations
import hashlib
import json
import re
import shutil
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import DataConfig, LLMConfig, PROJECT_ROOT, RunConfig
from ..data import MeasurementView
from ..agents.providers import LLMProvider, NativeToolProvider, ProviderError
from ..agents.trace import TraceRecorder, load_trace
from ..tools import registry
from .dataset import load_benchmark
from .evaluator import TaskScore, aggregate, score_run

PROTOCOL_VERSION = 'ablation-v2-fixed-output'
RESPONSE_FORMAT = '''
【统一最终输出协议】最后一条响应只输出一个JSON对象，不要代码围栏。
结构：{"answer":"直接回答任务的中文结论；查询题请完整列出要求的事件和数值",
"prediction":{"neg_ratio":null,"tier":"unknown","confidence":"unknown"},
"evidence":["工具名、参数和支持结论的具体事实"],"limitations":["局限"]}。
仅估计题填写prediction：neg_ratio是你对该事件的0~1数值估计；tier为high/mid/low；confidence为high/medium/low。
无法估计可填null/unknown并说明原因。不要把群体均值、分位数或别的指标填写为该事件预测。
遵循角色工具权限；无法完成的子任务明确说明，不要编造。工具计算值可直接引用，估计值必须标明推断。
'''

def primary_role(task):
    # Frozen routing by public task category, never by gold answer or scoring.
    if task['kind'] == 'estimation':
        return 'measurer'
    return {'极值查询':'attributor', '画像查询':'collector', '元信息':'collector',
            '检索':'collector', '统计':'measurer'}.get(task.get('category'), 'collector')


def prepare_tasks():
    tasks = load_benchmark()
    ref = registry.call('get_label_reference', MeasurementView(), {'field':'neg_ratio'})
    if not ref.ok:
        raise ValueError(ref.error)
    q = ref.data['quantiles']
    for t in tasks:
        if t['kind'] == 'estimation':
            t['question'] = t['question'].replace('全样本 3027 个事件', '评论数不少于30的事件')
            v = t['true_value']
            tier = 'high' if v >= q['P75'] else 'low' if v <= q['P25'] else 'mid'
            t['tier'] = t['gold_answer']['tier'] = tier
        elif t['task_id'] in ('det_lowest_bigv','det_keyword_search','det_longest_span','det_widest_geo'):
            t['question'] = '候选范围为评论数不少于100条的事件。' + t['question']
            if t['task_id'] == 'det_keyword_search':
                r = registry.call('search_events', MeasurementView(), {'keyword':'地震','min_comments':100,'limit':50})
                if not r.ok or r.data['has_more']:
                    raise ValueError('keyword benchmark requires full pagination')
                t['gold_answer'] = {'count':r.data['total_matched'], 'topics':[e['topic'] for e in r.data['events']]}
        t['primary_role'] = primary_role(t)
        t['response_protocol'] = PROTOCOL_VERSION
    return tasks


class MeteredProvider(LLMProvider):
    """Budget gate and per-response durable usage independent of shared client counters."""
    def __init__(self, provider, out_dir, limit):
        self.provider, self.out_dir, self.limit = provider, out_dir, limit
        self.total = 0
        self.lock = threading.Lock()
    @property
    def model(self):
        return self.provider.model
    def complete(self, messages, tools=None, temperature=None, tag=''):
        with self.lock:
            if self.total >= self.limit:
                raise ProviderError('全实验token预算已耗尽')
        started = time.time()
        try:
            resp = self.provider.complete(messages, tools=tools, temperature=temperature, tag=tag)
        except Exception as exc:
            with self.lock:
                with (self.out_dir/'llm_usage.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps({'tag':tag,'error':str(exc),'elapsed':time.time()-started},ensure_ascii=False)+'\n')
            raise
        with self.lock:
            self.total += int(resp.usage.get('total_tokens') or 0)
            with (self.out_dir/'llm_usage.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'tag':tag,'model':self.model,'usage':resp.usage,'elapsed':time.time()-started},ensure_ascii=False)+'\n')
        return resp


def score_final(task, res, config):
    """Score only the fixed selected final response, with tools from all phases."""
    phases = dict(res.role_results)
    if res.critic_result:
        phases['critic'] = res.critic_result
    phases.update(res.phase_results)
    rec = TraceRecorder(role=f'eval_{config}', objective=res.objective,
                        model=res.extras.get('model',''),
                        extras={'task_id':task['task_id'], 'protocol':PROTOCOL_VERSION,
                                'selected_phase':res.extras.get('selected_phase')})
    sources = []
    for r in phases.values():
        path = Path(r.trace_path)
        source = path.parent.parent/'tool_results'/path.name
        if source.is_file():
            sources.append(str(source))
        tr = load_trace(path)
        for step in tr['steps']:
            sr = rec.add_step(len(rec.steps)+1, thought='',usage={})
            for tc in step.get('tool_calls',[]):
                rec.add_tool_call(sr,tc['tool'],tc.get('arguments') or {},tc.get('ok',False),error=tc.get('error',''))
    rec.add_source_results(sources)
    stopped = 'partial_failure' if res.extras.get('failed_components') else 'model_finished'
    rec.finish(res.final_answer, stopped)
    sc = score_run(task, rec.path, role=res.extras.get('selected_phase',''), config=config)
    sc.total_tokens, sc.tool_calls, sc.elapsed_seconds = res.total_tokens,res.total_tool_calls,res.elapsed_seconds
    from ..llm import parse_json_loose
    try:
        submitted = parse_json_loose(res.final_answer)
        assert submitted.get('answer')
    except Exception:
        sc.answer_ok=False
        sc.notes.append('最终答案未遵循统一JSON协议')
    if task['kind']=='estimation':
        from ..llm import parse_json_loose
        try:
            obj = parse_json_loose(res.final_answer)
            assert isinstance(obj.get('prediction'),dict)
        except Exception:
            sc.numeric_error=None
            sc.tier_predicted='unknown'
            sc.tier_correct=False
            sc.answer_ok=False
            sc.notes.append('统一预测JSON缺失或解析失败；不回退到正文数字')
    if stopped != 'model_finished':
        sc.notes.append('组件失败: '+str(res.extras.get('failed_components')))
    return sc, str(rec.path)


def run_ablation(configs,task_ids=None,max_workers=5,verbose=True,out_dir=None,engine='native',
                 max_total_tokens=12000000,max_role_tokens=40000):
    from ..agents.orchestrator import CONFIGS, Orchestrator
    if engine != 'native':
        raise ValueError('消融编排当前仅支持native，不把未接入引擎伪装为已运行')
    tasks = prepare_tasks()
    if task_ids is not None:
        unknown=set(task_ids)-{t['task_id'] for t in tasks}
        if unknown:
            raise ValueError(f'未知任务: {sorted(unknown)}')
        tasks=[t for t in tasks if t['task_id'] in task_ids]
    if not tasks or not configs or any(c not in CONFIGS for c in configs):
        raise ValueError('任务或配置为空/无效')
    d=Path(out_dir) if out_dir else RunConfig.runs_dir/'benchmark'/datetime.now().strftime('ablation_%Y%m%d_%H%M%S_%f')
    if (d/'manifest.json').exists():
        raise ValueError(f'已有实验目录，请使用新目录以保留原结果: {d}')
    d.mkdir(parents=True,exist_ok=True)
    (d/'benchmark_tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    source_files=['psyagent/agents/orchestrator.py','psyagent/agents/core.py','psyagent/agents/providers.py',
                  'psyagent/agents/trace.py','psyagent/tools/__init__.py','psyagent/benchmark/runner.py',
                  'psyagent/benchmark/evaluator.py','psyagent/benchmark/dataset.py','scripts/11_run_ablation.py','psyagent/llm.py']
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for rel in source_files:
        dest=d/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PROJECT_ROOT/rel,dest)
    manifest={'protocol':PROTOCOL_VERSION,'started_at':datetime.now().isoformat(), 'status':'running',
              'model':LLMConfig.model,'base_url':LLMConfig.base_url,'temperature':0,
              'configs':configs,'task_ids':[t['task_id'] for t in tasks],'max_workers':max_workers,
              'max_total_tokens':max_total_tokens,'max_role_tokens':max_role_tokens,
              'task_sha256':digest(d/'benchmark_tasks.json'),
              'data_sha256':{str(p):digest(p) for p in [DataConfig.events_master(),DataConfig.daily_series(),DataConfig.geo_series()]},
              'source_sha256':{rel:digest(PROJECT_ROOT/rel) for rel in source_files},
              'selection_rule':'single=solo; multi=public-category primary; critic=critic; debate=primary rebuttal else critic; full=reporter',
              'limitations':['one repeat; small benchmark','group-label reference prior includes evaluation events',
                             'numeric traceability is heuristic','budget checked before requests; in-flight responses can overshoot']}
    def write_manifest():
        (d/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    write_manifest()
    provider=MeteredProvider(NativeToolProvider(),d,max_total_tokens)
    orch=Orchestrator(provider,registry,MeasurementView(),max_workers=max_workers,verbose=False,max_role_tokens=max_role_tokens)
    all_scores=[];all_runs=[];started=time.time()
    print(f'模型={provider.model}；任务={len(tasks)}；配置={configs}；输出={d}',flush=True)
    try:
        for ci,config in enumerate(configs,1):
            scores=[]
            for i,task in enumerate(tasks,1):
                if provider.total >= max_total_tokens:
                    raise RuntimeError('全实验预算耗尽，检查点已保存，未继续请求')
                topic=(task.get('meta') or {}).get('topic','')
                # Never derive a topic from gold_answer or ranking of target labels.
                if not topic:
                    match=re.search('「([^」]+)」',task['question'])
                    topic=match.group(1) if match and orch.view.has_topic(match.group(1)) else ''
                try:
                    res=orch.run(config,topic,question=task['question'],primary_role=task['primary_role'],
                                 response_format=RESPONSE_FORMAT,extras={'task_id':task['task_id'],'model':provider.model})
                    sc,trace=score_final(task,res,config)
                    row={'task_id':task['task_id'],'config':config,'topic':topic,'score':asdict(sc),
                         'primary_trace':trace,'final_answer':res.final_answer,'debate':res.debate,
                         'component_status':res.extras['component_status'],
                         'failed_components':res.extras['failed_components'],
                         'selected_phase':res.extras.get('selected_phase'),
                         'orchestration_tokens':res.total_tokens,'total_tool_calls':res.total_tool_calls,
                         'phase_traces':{**{k:r.trace_path for k,r in res.role_results.items()},
                                         **{k:r.trace_path for k,r in res.phase_results.items()},
                                         **({'critic':res.critic_result.trace_path} if res.critic_result else {})}}
                except Exception as exc:
                    sc=TaskScore(task_id=task['task_id'],kind=task['kind'],config=config,
                                 stopped_reason='orchestration_error',notes=[f'{type(exc).__name__}: {exc}'])
                    row={'task_id':task['task_id'],'config':config,'score':asdict(sc),'error':str(exc)}
                scores.append(sc);all_runs.append(row)
                with (d/'ablation_runs.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(row,ensure_ascii=False)+'\n')
                snapshot=all_scores+[aggregate(config,scores)]
                (d/'ablation_scores.json').write_text(json.dumps([x.to_dict(True) for x in snapshot],ensure_ascii=False,indent=2),encoding='utf-8')
                manifest.update(completed_runs=len(all_runs),metered_tokens=provider.total)
                write_manifest()
                print(f'[{ci}/{len(configs)} {config} {i}/{len(tasks)}] {task["task_id"]} answer={sc.answer_ok} stop={sc.stopped_reason} tokens={sc.total_tokens} tier={sc.tier_predicted}/{sc.tier_gold}',flush=True)
            all_scores.append(aggregate(config,scores))
        manifest['status']='completed_with_failures' if any(x.failure_rate for x in all_scores) else 'completed'
    except BaseException as exc:
        manifest['status']='interrupted';manifest['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest.update(finished_at=datetime.now().isoformat(),elapsed_seconds=round(time.time()-started,2),metered_tokens=provider.total)
        write_manifest()
    return all_scores,d

def run_config_on_tasks(config,tasks,provider,view,bench=None,max_workers=5,verbose=True,progress=True):
    """Compatibility API using the same fixed-output evaluation protocol."""
    from ..agents.orchestrator import Orchestrator
    orch=Orchestrator(provider,registry,view,max_workers=max_workers,verbose=False)
    scores=[];rows=[]
    for task in tasks:
        topic=(task.get('meta') or {}).get('topic','')
        res=orch.run(config,topic,question=task['question'],primary_role=primary_role(task),
                     response_format=RESPONSE_FORMAT,extras={'task_id':task['task_id']})
        sc,path=score_final(task,res,config)
        scores.append(sc)
        rows.append({'task_id':task['task_id'],'config':config,'score':asdict(sc),
                     'primary_trace':path,'final_answer':res.final_answer})
    return aggregate(config,scores),rows
