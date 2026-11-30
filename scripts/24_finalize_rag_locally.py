"""Explicit provenance/unit correction of the saved first-pass report. No LLM/network."""
import copy
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agentic_rag import RagWorkflow,validation,save_artifacts


def repair_draft(original,facts):
    draft=copy.deepcopy(original)
    count=int(facts['metrics']['n_provinces'])
    before=f'{count}个省级地区'
    after=f'{count}个IP属地类别（含境外等记录，不等同国内省份数）'
    draft['summary']=draft['summary'].replace(before,after)
    changes=[]
    for i,c in enumerate(draft['claims']):
        prior=copy.deepcopy(c)
        c['text']=c['text'].replace(before,after)
        if c['text'].startswith('事件统计：'):
            c.update(kind='local_fact',citations=['event_profile'])
        elif c['text'].startswith('模型预测：'):
            c.update(kind='model_prediction',citations=['local_model'])
        elif c['text'].startswith('报道事实：'):
            c['kind']='external_fact'
        elif c['text'].startswith('媒体观点：'):
            c['kind']='interpretation'
        else:
            raise ValueError('存在不能按明确前缀修复的claim，停止，不猜测归属')
        changes.append({'claim_index':i,'before':prior,'after':copy.deepcopy(c)})
    return draft,changes


def main():
    import argparse
    from langgraph.checkpoint.sqlite import SqliteSaver
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',type=Path,required=True)
    args=ap.parse_args()
    result=json.loads((args.run_dir/'result.json').read_text(encoding='utf-8'))
    assert result['usage']['request_attempts']==4,'不符合本次4请求记录'
    if result.get('programmatic_repair'):
        raise ValueError('已修复，禁止重复覆盖')
    archive=args.run_dir/'truncated_revision'
    archive.mkdir(exist_ok=True)
    for n in ['result.json','report.md','trace.jsonl','index.html','checkpoint_verification.json']:
        shutil.copy2(args.run_dir/n,archive/n)
    meta=json.loads((args.run_dir/'checkpoint_verification.json').read_text(encoding='utf-8'))
    with SqliteSaver.from_conn_string(str(args.run_dir/'checkpoints.sqlite')) as saver:
        # No Provider instance is constructed; only the finish method is used.
        workflow=RagWorkflow(None)
        graph=workflow.graph(saver)
        config={'configurable':{'thread_id':meta['thread_id']}}
        snapshot=graph.get_state(config)
        state=dict(snapshot.values)
        draft,changes=repair_draft(state['draft'],state['facts'])
        check=validation(draft,state['facts'],state['prediction'],state['evidence'])
        if not check['ok']:
            raise ValueError('本地修复仍未通过校验:'+str(check))
        repair={'method':'explicit claim prefix/source mapping and exact geography wording replacement',
                'changes':changes,'api_calls':0,'semantic_rereview':False,
                'llm_revision_failed':result.get('error'),'original_review':state['review']}
        state.update(draft=draft,validation=check,programmatic_repair=repair)
        state['trace']+= [{'stage':'programmatic_provenance_repair','changes':changes,'validation':check,
                          'api_calls':0,'semantic_rereview':False}]
        state.update(workflow.finish(state))
        graph.update_state(config,{k:v for k,v in state.items() if k!='error'},as_node='finish')
        restored=graph.get_state(config)
        assert restored.values['status']=='completed_with_programmatic_repair'
        meta.update(status=state['status'],next_nodes=list(restored.next),
                    local_repair_saved=True,semantic_rereview=False)
        (args.run_dir/'checkpoint_verification.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    save_artifacts(state,args.run_dir,result['usage'])
    (args.run_dir/'programmatic_repair.json').write_text(json.dumps(repair,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':state['status'],'validation':check,'total_requests':4,
                     'total_tokens':result['usage']['total_tokens'],'local_api_calls':0},ensure_ascii=False))


if __name__=='__main__':
    raise SystemExit(main())
