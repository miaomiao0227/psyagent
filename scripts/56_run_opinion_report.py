"""Run a real report, store its immutable draft, never auto-approve it."""
import argparse,hashlib,json,sys,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.config import PROJECT_ROOT
from psyagent.storage import Store,Job,Report,digest,payload_hash,now
from psyagent.opinion_workflow import Session
from psyagent.opinion_case import run_opinion_case

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--topic',required=True);p.add_argument('--real-llm',action='store_true')
    a=p.parse_args();store=Store();store.initialize();identity=str(uuid.uuid4())
    out=PROJECT_ROOT/'runs/platform/jobs'/identity/'graph'
    with store.Session.begin() as s:s.add(Job(id=identity,event_id=digest(a.topic),state='running',mode='real_llm_opinion_report' if a.real_llm else 'local_descriptive_analytics',created_at=now()))
    try:
        session=Session(out/'api',max_calls=4,max_total_tokens=50000) if a.real_llm else None
        result=run_opinion_case(a.topic,out,store,session)
        with store.Session.begin() as s:
            s.add(Report(id=str(uuid.uuid4()),job_id=identity,version=1,state='draft',payload=result,sha256=payload_hash(result),created_at=now()))
            job=s.get(Job,identity);job.state='awaiting_review';job.corpus_sha256=result['corpus_sha256']
        print(json.dumps({'job_id':identity,'topic':a.topic,'mode':result['mode'],'validation':result['validation'],'semantic_review':result.get('semantic_review'),'out':str(out)},ensure_ascii=False),flush=True)
    except Exception as exc:
        with store.Session.begin() as s:
            job=s.get(Job,identity);job.state='failed';job.error=type(exc).__name__+': '+str(exc)[:400]
        raise
