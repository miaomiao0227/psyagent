"""Two-event repair smoke; explicit --dry-run or --allow-api is required."""
from __future__ import annotations
import argparse,hashlib,json,sys,time,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agents import FakeProvider,NativeToolProvider
from psyagent.agents.orchestrator import Orchestrator
from psyagent.benchmark.runner import MeteredProvider,RESPONSE_FORMAT
from psyagent.config import LLMConfig
from psyagent.data import MeasurementView
from psyagent.tools import registry
from psyagent.llm import parse_json_loose

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    modes=ap.add_mutually_exclusive_group(required=True)
    modes.add_argument('--dry-run',action='store_true',help='No API; only test orchestration with explicitly fake responses')
    modes.add_argument('--allow-api',action='store_true',help='Makes paid API calls; requires user authorization')
    ap.add_argument('--tasks-dir',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--task-ids',nargs='+',default=['reserved_00','reserved_16'])
    ap.add_argument('--max-total-tokens',type=int,default=40000)
    ap.add_argument('--max-role-tokens',type=int,default=20000)
    args=ap.parse_args()
    if args.max_total_tokens<1 or args.max_role_tokens<1:ap.error('Budgets must be positive')
    tasks=json.loads((args.tasks_dir/'reserved_validation_tasks.json').read_text(encoding='utf-8'))
    lookup={t['task_id']:t for t in tasks}
    if len(set(args.task_ids))!=len(args.task_ids) or set(args.task_ids)-set(lookup):ap.error('Invalid/duplicate task IDs')
    selected=[lookup[k] for k in args.task_ids]
    if len(selected)>2:ap.error('This smoke allows at most two events; use a separate approved evaluation for more')
    if args.allow_api and not LLMConfig.is_ready():ap.error('LLM_API_KEY is missing')
    if args.dry_run:
        def blocked(*a,**k):raise RuntimeError('HTTP is forbidden in dry-run')
        urllib.request.urlopen=blocked
    out=args.out_dir.resolve()
    if (out/'manifest.json').exists():ap.error('Use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    manifest={'mode':'dry-run' if args.dry_run else 'real-api','config':'single','task_ids':args.task_ids,
              'model':'fake-model' if args.dry_run else LLMConfig.model,'base_url':None if args.dry_run else LLMConfig.base_url,
              'max_total_tokens':args.max_total_tokens,'max_role_tokens':args.max_role_tokens,
              'budget_semantics':'Checked before requests and after responses; a single response can exceed a limit',
              'status':'running','api_requests_made':0,'tokens':0}
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    save();started=time.time();view=MeasurementView();results=[]
    metered=MeteredProvider(NativeToolProvider(),out,args.max_total_tokens) if args.allow_api else None
    # Gold is local evaluation data and is never included in objectives or tool arguments.
    gold={r['task_id']:r for r in json.loads((args.tasks_dir/'reserved_validation_gold.json').read_text(encoding='utf-8'))}
    for task in selected:
        if metered and metered.total>=args.max_total_tokens:
            manifest['status']='budget_exhausted';break
        topic=task['meta']['topic']
        if not view.has_topic(topic):raise ValueError(f'Topic missing: {topic}')
        provider=metered
        if args.dry_run:
            provider=FakeProvider(plan=[('get_event_profile',{'topic':topic}),('get_label_reference',{'field':'neg_ratio'})],
                                  final_answer=json.dumps({'answer':'明确的dry-run：仅验证编排，不是真实分析。','prediction':{'neg_ratio':None,'tier':'unknown','confidence':'unknown'},'evidence':[]},ensure_ascii=False))
        res=Orchestrator(provider,registry,view,max_workers=1,verbose=False,max_role_tokens=args.max_role_tokens).run(
            'single',topic,question=task['question'],primary_role='measurer',response_format=RESPONSE_FORMAT,
            extras={'task_id':task['task_id'],'validation_mode':manifest['mode']})
        row={'task_id':task['task_id'],'topic':topic,'mode':manifest['mode'],'final_answer':res.final_answer,
             'trace':res.primary_trace,'component_status':res.extras['component_status'],
             'failed_components':res.extras['failed_components'],'reported_tokens':res.total_tokens}
        if args.allow_api:
            try:pred=parse_json_loose(res.final_answer).get('prediction') or {}
            except Exception:pred={}
            value=pred.get('neg_ratio');valid=isinstance(value,(int,float)) and not isinstance(value,bool) and 0<=value<=1
            row['numeric_error']=abs(float(value)-gold[task['task_id']]['true_value']) if valid else None
            row['tier_correct']=pred.get('tier')==gold[task['task_id']]['tier']
        results.append(row)
        with (out/'validation_runs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        manifest.update(completed_runs=len(results),tokens=metered.total if metered else 0)
        save();print(task['task_id'],manifest['mode'],res.extras['component_status'],flush=True)
    if manifest['status']=='running':manifest['status']='completed_with_failures' if any(r['failed_components'] for r in results) else 'completed'
    if metered:
        manifest['api_requests_made']=sum(1 for line in (out/'llm_usage.jsonl').read_text(encoding='utf-8').splitlines() if line.strip())
    manifest['elapsed_seconds']=round(time.time()-started,2);save()
    note='Dry-run only: fake responses do not measure LLM quality; no API requests were made.' if args.dry_run else 'Two cases validate wiring only, not statistical improvement.'
    (out/'README.md').write_text('# Repair smoke\n\n'+note+'\n\nSee manifest.json and validation_runs.jsonl.\n',encoding='utf-8')
    print('OUTPUT',out,'API_REQUESTS',manifest['api_requests_made'])
    return 0 if manifest['status']=='completed' else 1

if __name__=='__main__':sys.exit(main())
