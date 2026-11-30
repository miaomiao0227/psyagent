"""Offline failure attribution for a frozen ablation run. Never calls an LLM."""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,sys,urllib.request
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agents import build_roles
from psyagent.agents.orchestrator import build_single_role
from psyagent.agents.trace import load_trace
from psyagent.llm import parse_json_loose

def deny_network(*args,**kwargs):
    raise RuntimeError('Offline analysis forbids HTTP requests')

def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    urllib.request.urlopen=deny_network
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args();src=args.experiment.resolve();out=args.out_dir.resolve()
    if (out/'failure_analysis.json').exists():raise SystemExit('Use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    tasks={t['task_id']:t for t in read_json(src/'benchmark_tasks.json')}
    rows=[json.loads(x) for x in (src/'ablation_runs.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    # Use the archived evaluator, not a newer scorer; historical scores stay unchanged.
    spec=importlib.util.spec_from_file_location('psyagent.benchmark._frozen_audit',src/'source/psyagent/benchmark/evaluator.py')
    ev=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ev;spec.loader.exec_module(ev)
    def evaluate(task,answer):
        try:obj=parse_json_loose(answer)
        except Exception:return {'answer_ok':False,'tier':'unknown','value':None,'numeric_error':None,'format_ok':False}
        valid=bool(obj.get('answer'))
        if task['kind']=='deterministic':
            submitted=obj.get('answer','');submitted=submitted if isinstance(submitted,str) else json.dumps(submitted,ensure_ascii=False)
            ok,_=ev._score_deterministic(task['gold_answer'],submitted)
            return {'answer_ok':bool(ok and valid),'tier':'','value':None,'numeric_error':None,'format_ok':valid}
        if not isinstance(obj.get('prediction'),dict):return {'answer_ok':False,'tier':'unknown','value':None,'numeric_error':None,'format_ok':False}
        tier,value,_=ev.extract_tier_and_value(answer)
        error=abs(value-task['true_value']) if value is not None else None
        ok=error<=float(task.get('tolerance') or 0.08) if error is not None else tier==task['gold_answer']['tier']
        return {'answer_ok':bool(ok and valid),'tier':tier,'value':value,'numeric_error':error,'format_ok':valid}
    roles=build_roles();roles['solo']=build_single_role()
    phase_rows=[];transitions=[];examples=[];role_stats=defaultdict(Counter);stop_counts=Counter();error_counts=Counter();tool_errors=Counter();configs=defaultdict(Counter)
    tokens=0;budget_final=0;capability_mismatch=0;unadvertised=0;repeated_blocked=0
    for row in rows:
        task=tasks[row['task_id']];phases={};scores={};names=set()
        for name,path in row['phase_traces'].items():
            tr=load_trace(Path(path));summary=tr['summary'];answer=summary.get('final_answer','');status=summary.get('stopped_reason','')
            phases[name]=(tr,summary);base=name.split(':')[-1];role=roles.get(base)
            score=evaluate(task,answer);scores[name]=score
            last=tr['steps'][-1] if tr['steps'] else {}
            after_final=status=='token_budget_exceeded' and last.get('finish_reason')=='stop'
            budget_final+=int(after_final)
            mismatch=bool(role) and any(not (set([p['tool']]+p.get('acceptable',[]))&set(role.tools)) for p in task.get('expected_plan',[]))
            capability_mismatch+=int(mismatch)
            blocked=0;failed=0;outside=0;call_keys=Counter()
            for step in tr['steps']:
                for tc in step.get('tool_calls',[]):
                    tool=tc.get('tool','');key=(tool,json.dumps(tc.get('arguments',{}),ensure_ascii=False,sort_keys=True));call_keys[key]+=1
                    if not tc.get('ok'):
                        failed+=1;err=tc.get('error','');tool_errors[(tool,err[:180])]+=1
                        if '重复调用' in err:blocked+=1
                    if role and tool not in role.tools:outside+=1
            unadvertised+=outside;repeated_blocked+=blocked
            stop_counts[status]+=1;role_stats[base][status]+=1;role_stats[base]['total']+=1;role_stats[base]['tokens']+=summary.get('total_tokens',0)
            tokens+=summary.get('total_tokens',0)
            if summary.get('error'):error_counts[summary['error'][:200]]+=1
            item={'config':row['config'],'task_id':row['task_id'],'kind':task['kind'],'phase':name,'selected':name==row['selected_phase'],
                  'status':status,'tokens':summary.get('total_tokens',0),'tool_calls':summary.get('n_tool_calls',0),'tool_errors':failed,
                  'repeated_blocks':blocked,'calls_outside_schema':outside,'expected_tool_gap':mismatch,'budget_after_final_response':after_final,
                  **score,'trace':path}
            phase_rows.append(item)
            if status!='model_finished':examples.append({**item,'error':summary.get('error',''),'answer_excerpt':answer[:600]})
        primary=task['primary_role'];pairs=[]
        if 'critic' in phases and primary in phases:pairs.append(('critic_review',primary,'critic'))
        rebuttal='rebuttal:'+primary
        if rebuttal in phases and 'critic' in phases:pairs.append(('debate_response','critic',rebuttal))
        if 'reporter' in phases:
            before=rebuttal if rebuttal in phases else 'critic' if 'critic' in phases else primary
            pairs.append(('report_integration',before,'reporter'))
        for stage,before,after in pairs:
            a,b=scores[before],scores[after]
            transition='kept_correct' if a['answer_ok'] and b['answer_ok'] else 'regressed' if a['answer_ok'] else 'corrected' if b['answer_ok'] else 'both_incorrect'
            transitions.append({'config':row['config'],'task_id':row['task_id'],'kind':task['kind'],'stage':stage,'before':before,'after':after,
                                'transition':transition,'before_error':a['numeric_error'],'after_error':b['numeric_error'],
                                'before_status':phases[before][1]['stopped_reason'],'after_status':phases[after][1]['stopped_reason'],
                                'before_trace':row['phase_traces'][before],'after_trace':row['phase_traces'][after]})
        configs[row['config']]['tasks']+=1
        configs[row['config']]['tasks_with_incomplete_components']+=bool(row.get('failed_components'))
        selected=phases.get(row['selected_phase'])
        configs[row['config']]['selected_phase_incomplete']+=bool(selected and selected[1]['stopped_reason']!='model_finished')
        configs[row['config']]['final_answer_incorrect']+=not row['score']['answer_ok']
    assert tokens==sum(r['orchestration_tokens'] for r in rows)
    transition_counts={stage:dict(Counter(t['transition'] for t in transitions if t['stage']==stage)) for stage in sorted({t['stage'] for t in transitions})}
    issue_totals={'phase_stops':dict(stop_counts),'budget_after_final_response':budget_final,'phases_with_expected_tool_gap':capability_mismatch,
                  'calls_outside_advertised_schema':unadvertised,'duplicate_call_blocks':repeated_blocked}
    report={'api_calls_made':0,'source_experiment':str(src),'input_sha256':hashlib.sha256((src/'ablation_runs.jsonl').read_bytes()).hexdigest(),
            'runs':len(rows),'phases':len(phase_rows),'tokens':tokens,'by_config':{k:dict(v) for k,v in configs.items()},
            'by_role':{k:dict(v) for k,v in role_stats.items()},'issues':issue_totals,'transition_counts':transition_counts,
            'tool_error_groups':[{'tool':k[0],'error':k[1],'count':v} for k,v in tool_errors.most_common()],
            'provider_errors':dict(error_counts),'limitations':['Transitions are within-run diagnostics, not causal treatment effects.',
             'Expected-tool gaps reflect frozen benchmark plans, not proof that no alternative reasoning is possible.',
             'The historical scorer is reused as-is; analysis does not modify original scores.']}
    (out/'failure_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'failure_cases.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(out/'phase_diagnostics.csv',phase_rows);write_csv(out/'stage_transitions.csv',transitions)
    L=['# 离线失败归因','',f'读取{len(rows)}个运行、{len(phase_rows)}个阶段；原实验不变；新增API调用：0。','',
       '## 完成与答题质量','', '| 配置 | 任务数 | 至少一组件未完成 | 最终选中阶段未完成 | 最终答案评分未通过 |','|---|---:|---:|---:|---:|']
    for k,v in configs.items():L.append(f"| {k} | {v['tasks']} | {v['tasks_with_incomplete_components']} | {v['selected_phase_incomplete']} | {v['final_answer_incorrect']} |")
    L+=['','## 阶段终止原因','',*['- '+k+': '+str(v) for k,v in stop_counts.items()],
        f'- 预算超限中，最后响应已自然结束（finish_reason=stop）：{budget_final}次。不能全部解释为无限循环。',
        f'- 角色工具与该任务预期工具存在缺口：{capability_mismatch}个阶段（诊断标志，不等于因果证明）。',
        f'- 未列在角色Schema中的工具调用：{unadvertised}次。Schema声明之外还需要运行时权限校验。',
        f'- 同工具同参数重复拦截：{repeated_blocked}次。','',
        '## 审查、辩论与报告前后变化','', '| 阶段 | 保持正确 | 纠正 | 退化 | 前后均错 |','|---|---:|---:|---:|---:|']
    for k,v in transition_counts.items():L.append(f"| {k} | {v.get('kept_correct',0)} | {v.get('corrected',0)} | {v.get('regressed',0)} | {v.get('both_incorrect',0)} |")
    L+=['','这些是同一运行内的阶段对照，受前序未完成、摘要截断和角色工具权限影响，不能当作独立因果实验。',
        '上下文孤立tool消息引发的HTTP 400已在上一轮实验后修复，本报告保留原始错误。',
        '', '## 优先修复', '',
        '1. 在执行器强制检查角色工具权限；非法或重复调用不得实际执行。',
        '2. 连续无进展时要求明确收敛，不再盲目尝试；保留原预算/步数护栏和未完成状态。',
        '3. 统一“观测值不能编造”与“允许标明预测”的提示；实验输出协议进入system层。',
        '4. 结构化保留答案与预测后再压缩叙述，避免按字符截掉名单、数值或不确定性。',
        '5. 保留原五组消融配置；是否增加任务路由或按需辩论，应作为独立新配置验证。',
        '', '明细：phase_diagnostics.csv、stage_transitions.csv、failure_cases.json、failure_analysis.json。']
    (out/'failure_report.md').write_text('\n'.join(L),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['runs','phases','api_calls_made','by_config','issues','transition_counts']},ensure_ascii=False,indent=2))
    print('REPORT',out/'failure_report.md')

if __name__=='__main__':main()
