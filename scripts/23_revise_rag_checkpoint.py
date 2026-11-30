"""Resume one saved smoke at the revision node; reuse its request/token ledger."""
import argparse
import dataclasses
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agentic_rag import CappedClient,RagWorkflow,validation,save_artifacts
from psyagent.agents.providers import NativeToolProvider
from psyagent.llm import Usage


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',type=Path,required=True)
    ap.add_argument('--allow-api',action='store_true')
    args=ap.parse_args()
    if not args.allow_api:
        ap.error('需要显式--allow-api；此操作仅消耗原4次请求配额的剩余1次')
    saved=json.loads((args.run_dir/'result.json').read_text(encoding='utf-8'))
    prior=saved['usage']
    if prior['request_attempts']!=3 or any(t.get('stage')=='revision' for t in saved['trace']):
        ap.error('只允许从3次请求且未修订的运行继续，不重复调用')
    first=args.run_dir/'first_pass'
    first.mkdir(exist_ok=True)
    for name in ['result.json','trace.jsonl','report.md','index.html','checkpoint_verification.json']:
        if not (first/name).exists():
            shutil.copy2(args.run_dir/name,first/name)
    client=CappedClient(args.run_dir/'api_responses')
    client.usage=Usage(**{f.name:prior[f.name] for f in dataclasses.fields(Usage) if f.name in prior})
    client.attempts=prior['request_attempts']
    if any(t.get('model') not in ('',client.model,None) for t in saved['trace']):
        raise ValueError('当前模型与原运行不一致，停止')
    workflow=RagWorkflow(NativeToolProvider(client))
    from langgraph.checkpoint.sqlite import SqliteSaver
    meta=json.loads((args.run_dir/'checkpoint_verification.json').read_text(encoding='utf-8'))
    config={'configurable':{'thread_id':meta['thread_id']},'recursion_limit':12}
    final=None
    failure=None
    with SqliteSaver.from_conn_string(str(args.run_dir/'checkpoints.sqlite')) as saver:
        graph=workflow.graph(saver)
        state=dict(graph.get_state(config).values)
        if state['draft']!=saved['draft'] or state.get('revised'):
            raise ValueError('检查点已变化，停止以避免重复调用')
        review=workflow.normalize_review(state['review'])
        check=validation(state['draft'],state['facts'],state['prediction'],state['evidence'])
        if review['approved'] and check['ok']:
            raise ValueError('没有需要修订的问题，不调用API')
        facts={**state['facts'],'n_provinces_definition':'清洗后的IP属地类别，可包含境外，不等同中国省级地区数'}
        graph.update_state(config,{'facts':facts,'review':review,'validation':check,'status':'revision_requested',
            'trace':state['trace']+[{'stage':'checkpoint_revision_requested','reason':'引用来源类型和属地口径检查',
                                    'previous_requests':client.attempts,'validation':check}]},as_node='critic')
        try:
            final=graph.invoke(None,config)
        except Exception as exc:
            final=dict(graph.get_state(config).values)
            final.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            failure=final['error']
        snapshot=graph.get_state(config)
        (args.run_dir/'checkpoint_verification.json').write_text(json.dumps({**meta,
            'persisted':bool(snapshot.values),'status':final['status'],'next_nodes':list(snapshot.next),
            'resumed_from_existing_checkpoint':True,'earlier_collector_and_analyst_not_repeated':True},ensure_ascii=False,indent=2),encoding='utf-8')
    usage=dataclasses.asdict(client.usage)
    usage['request_attempts']=client.attempts
    save_artifacts(final,args.run_dir,usage)
    print(json.dumps({'status':final['status'],'requests_total':client.attempts,'tokens_total':client.usage.total_tokens,
                     'validation':final.get('validation'),'failure':failure,'out_dir':str(args.run_dir)},ensure_ascii=False))
    return 0 if final['status']=='completed_with_revision' else 1


if __name__=='__main__':
    raise SystemExit(main())
