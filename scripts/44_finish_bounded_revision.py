"""One explicit final revision after a real critic; never resets shared budget.

Preserves all original responses and checkpoints. This is a normalized replay
with a live revision, not a fresh accuracy benchmark. No post-revision LLM judge.
"""
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from langgraph.checkpoint.sqlite import SqliteSaver
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import PaidSession, audit, canonical_claims, generated_claims, compact_packet, render, load, dump


def main():
    root=PROJECT_ROOT/'runs/workbench'; out=root/'paired_final_v4'; api=root/'paired_v1/api'
    if out.exists(): raise ValueError('finalization exists; no implicit second revision')
    out.mkdir(); old=root/'paired_replayed_v3'
    shutil.copytree(old/'case_0_single',out/'case_0_single')
    request=load(old/'case_0_collaborative/request.json')
    thread=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    with sqlite3.connect(str(old/'case_0_collaborative/checkpoint.sqlite')) as conn:
        checkpoint=SqliteSaver(conn).get_tuple({'configurable':{'thread_id':thread}})
        state=checkpoint.checkpoint['channel_values']
    dest=out/'case_0_collaborative'; dest.mkdir()
    # Only source facts relevant to the shortened revision; full evidence remains on disk.
    evidence=compact_packet({'evidence':state['evidence']})['evidence']
    packet_evidence=[]
    for e in evidence:
        if e['id'] in ('get_event_profile','predict_sentiment','analyze_temporal','analyze_geography') or e['kind']=='external_summary':
            p=e['payload']
            if e['id']=='predict_sentiment': p={k:p[k] for k in ('value','model')}
            packet_evidence.append({'id':e['id'],'kind':e['kind'],'payload':p})
    packet={'topic':state['topic'],'evidence':packet_evidence,
        'instruction':'只写2条interpretation，每条少于40字，summary少于60字；不要写measurement/extract。'
            '不要评价点赞集中度，不将IP类别说成省份，不声称处罚结果确实不存在。不做因果推断。'
            '只使用本次evidence的id；保留uncertainty:true。模型值不是实测。',
        'critic_issues':state['validation'].get('semantic_review',{}).get('issues',[])}
    session=PaidSession(api,continue_ledger=True)
    try:
        response_index=session.attempts+1
        narrative=session.ask('报告修订员',packet)
        claims=canonical_claims(state['evidence'])+generated_claims(narrative)
        validation=audit(claims,state['evidence'],state['topic'])
        validation.update({'human_review_required':True,'external_context_available':True,
            'semantic_status':'not semantically re-reviewed after this revision',
            'semantic_review_before_revision':state['validation'].get('semantic_review'),
            'critic_limitations':'same-model judge; earlier critique used a reduced evidence packet and is not a gold label'})
        trace=state['trace']+[{'node':'bounded_manual_revision','at':time.time(),'response':response_index,'mode':'real_llm_revision'}]
        result={**request,**state,'mode':'recorded_real_llm_replay_with_live_critic_and_revision',
            'claims':claims,'narrative':narrative,'trace':trace,'validation':validation,
            'status':'awaiting_human_review' if validation['passed'] else 'validation_failed',
            'claim_generation':'canonical tool measurements/extracts plus unmodified LLM interpretations',
            'response_provenance':{'collector':9,'original_report':10,'critic':11,'revision':response_index},
            'limitations':['单事件格式归一化回放＋真实核查与修订，不是全新配对准确率实验。',
                '修订后没有追加模型语义复核，必须人工审核。','critic可能因证据裁剪或字段命名误判，不作为真值。',
                '未发送原始评论，数字与摘录来自程序工具。']}
        dump(dest/'result.json',result); render(result,dest/'index.html')
        (dest/'trace.jsonl').write_text(''.join(json.dumps(t,ensure_ascii=False)+'\n' for t in trace),encoding='utf-8')
    except Exception as exc:
        dump(dest/'failure.json',{'error_type':type(exc).__name__,'message':str(exc)})
    rows=[]
    for strategy in ['single','collaborative']:
        path=out/('case_0_'+strategy)
        if (path/'result.json').exists():
            r=load(path/'result.json'); rows.append({'topic':r['topic'],'strategy':strategy,'status':r['status'],'validation':r['validation'],'out':str(path)})
        else: rows.append({'topic':state['topic'],'strategy':strategy,'status':'failed','out':str(path)})
    dump(out/'summary.json',{'runs':rows,'api':load(api/'api_ledger.json'),
        'scope':'normalized recorded responses + live critic/revision; NOT fresh paired inference/accuracy evidence'})
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
