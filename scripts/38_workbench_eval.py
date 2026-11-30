"""Freeze candidate rankings, evaluate local reranking, rule checker and API contracts."""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import audit, canonical_claims, dump, run_case
from psyagent.reliability import CircuitBreaker, CircuitOpen


def checker_eval():
    evidence=[{'id':'get_event_profile','topic':'test','kind':'statistic','payload':{'n_comments':100}},
              {'id':'predict_sentiment','topic':'test','kind':'model_prediction','payload':{'value':.2}},
              {'id':'news','topic':'test','kind':'external_summary','payload':{'text':'公开报道摘要。'}}]
    good=canonical_claims(evidence)
    tests=[('valid',good,True)]
    def change(name,fn):
        claims=copy.deepcopy(good); fn(claims); tests.append((name,claims,False))
    change('wrong_number',lambda c:c[0].update(value=101))
    change('invented_citation',lambda c:c[0].update(evidence_ids=['invented']))
    change('no_citation',lambda c:c[0].update(evidence_ids=[]))
    change('fabricated_extract',lambda c:c[-1].update(excerpt='捏造的新闻'))
    change('boolean_number',lambda c:c[0].update(value=True))
    change('nan_number',lambda c:c[1].update(value=float('nan')))
    change('unknown_field',lambda c:c[0].update(field='neg_ratio'))
    change('missing_measurement',lambda c:c.pop(0))
    change('duplicate_claim_id',lambda c:c[1].update(id=c[0]['id']))
    change('unmarked_interpretation',lambda c:c.append({'id':'cx','kind':'interpretation','text':'原因推断','evidence_ids':['news']}))
    tests.append(('empty',[],False))
    wrong=copy.deepcopy(evidence); wrong[0]['topic']='another'
    rows=[{'name':n,'expected_pass':p,'actual_pass':audit(c,evidence,'test')['passed']} for n,c,p in tests]
    rows.append({'name':'wrong_event','expected_pass':False,'actual_pass':audit(good,wrong,'test')['passed']})
    negatives=[r for r in rows if not r['expected_pass']]
    return {'fixtures':len(rows),'correct':sum(r['actual_pass']==r['expected_pass'] for r in rows),
        'invalid_rejection_rate':sum(not r['actual_pass'] for r in negatives)/len(negatives),
        'scope':'synthetic adversarial rule tests, not natural-language factual accuracy','rows':rows}


def reliability_eval():
    now=[0]; breaker=CircuitBreaker(threshold=2,cooldown=5,clock=lambda:now[0]); attempted=[]
    def fail(): attempted.append(1); raise TimeoutError('injected')
    rows=[]
    for _ in range(2):
        try: breaker.call(fail)
        except TimeoutError: pass
    try: breaker.call(fail)
    except CircuitOpen: rows.append({'name':'open_blocks_request','passed':len(attempted)==2})
    now[0]=6
    rows.append({'name':'half_open_recovers','passed':breaker.call(lambda:'ok')=='ok' and breaker.opened_at is None})
    seq=[TimeoutError('transient'),'ok']; retried=[]
    def transient():
        x=seq.pop(0); retried.append(1)
        if isinstance(x,Exception): raise x
        return x
    rows.append({'name':'bounded_transient_retry','passed':CircuitBreaker().call(transient,retries=1,sleeper=lambda _:None)=='ok' and len(retried)==2})
    def invalid(): raise ValueError('invalid config')
    try: CircuitBreaker().call(invalid,retries=3)
    except ValueError: rows.append({'name':'permanent_error_not_retried','passed':True})
    return {'cases':len(rows),'passed':sum(r['passed'] for r in rows),'rows':rows,
            'scope':'fault-injection tests; live paid validation intentionally disables retries'}


def retrieval_eval(out):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    suite=PROJECT_ROOT/'runs/evaluation/retrieval_v2_20261017'
    baseline=json.loads((suite/'scores.json').read_text(encoding='utf-8'))
    old=next(r for r in baseline['results'] if r['method']=='hybrid')
    corpus=json.loads((suite/'corpus.json').read_text(encoding='utf-8'))['documents']
    docs={d['doc_id']:d for d in corpus}
    manifest={'method':'fixed RRF top20 -> BGE reranker v2 m3 INT8','model':'BAAI/bge-reranker-v2-m3-int8',
        'candidate_pool':len(docs),'candidate_scope':'all events; no oracle topic filter',
        'limitations':'existing test labels already inspected historically; exploratory benchmark, not fresh blinded holdout',
        'source_sha256':{n:hashlib.sha256((suite/n).read_bytes()).hexdigest() for n in ['scores.json','queries.json','corpus.json']}}
    dump(out/'rerank_manifest.json',manifest)
    model=TextCrossEncoder(manifest['model'],cache_dir=str(PROJECT_ROOT/'runs/reranker_models'),local_files_only=True,threads=2)
    rows=[]; start=time.perf_counter()
    for q in old['per_query']:
        if q['split']!='test': continue
        ids=q['ranking'][:20]
        scores=list(model.rerank(q['query'],[docs[i]['title']+' '+docs[i]['content'] for i in ids]))
        ranking=[i for _,i in sorted(zip(scores,ids),reverse=True)]
        gold=set(q['relevant_doc_ids']); first=next((n for n,i in enumerate(ranking,1) if i in gold),None)
        rows.append({'query_id':q['query_id'],'ranking':ranking,'scores':[float(s) for s in scores],
            'recall_at_3':len(gold&set(ranking[:3]))/len(gold),'rr':1/first if first else 0,
            'rr_at_3':1/first if first and first<=3 else 0})
        dump(out/'rerank_progress.json',{'completed':len(rows),'elapsed_s':time.perf_counter()-start})
    return {**manifest,'test_n':len(rows),'recall_at_3':sum(r['recall_at_3'] for r in rows)/len(rows),
        'mrr':sum(r['rr'] for r in rows)/len(rows),'mrr_at_3':sum(r['rr_at_3'] for r in rows)/len(rows),
        'hybrid_baseline':{k:old[k] for k in ['recall_at_3','mrr','mrr_at_3']},
        'elapsed_s':time.perf_counter()-start,'api_calls':0,'per_query':rows}


def api_eval():
    from fastapi.testclient import TestClient
    from psyagent.workbench_api import app
    with TestClient(app) as client:
        rows=[]
        def check(n,v): rows.append({'name':n,'passed':bool(v)})
        check('home',client.get('/').status_code==200)
        check('topics',len(client.get('/api/topics').json()['topics'])==3027)
        check('unknown_event_rejected',client.post('/api/jobs',json={'topic':'does-not-exist'}).status_code==422)
        check('invalid_job_id',client.get('/api/jobs/invalid').status_code==404)
        response=client.post('/api/jobs',json={'topic':'河南媒体评杨丞琳道歉'})
        job=response.json()['id']; check('job_created',response.status_code==202)
        for _ in range(120):
            status=client.get('/api/jobs/'+job).json()['status']
            if status not in ('queued','running'): break
            time.sleep(.25)
        check('job_completed',status=='awaiting_human_review')
        if status in ('queued','running'):
            raise RuntimeError('job did not finish within 30s; not starting an unbounded SSE test')
        check('report_ready',client.get('/api/jobs/'+job+'/report').status_code==200)
        stream=client.get('/api/jobs/'+job+'/events').text
        check('sse_progress_and_done','event: progress' in stream and 'event: done' in stream)
        resumed=client.get('/api/jobs/'+job+'/events',headers={'Last-Event-ID':'999'}).text
        check('sse_offset','event: progress' not in resumed and 'event: done' in resumed)
        check('review_bound_to_hash','result_sha256' in client.post('/api/jobs/'+job+'/review',json={'decision':'approved','comment':'接口测试记录，不代表人工审核真实完成'}).json())
        check('completed_resume_rejected',client.post('/api/jobs/'+job+'/resume').status_code==409)
        check('invalid_review_rejected',client.post('/api/jobs/'+job+'/review',json={'decision':'arbitrary','comment':'test'}).status_code==422)
        return {'checks':len(rows),'passed':sum(r['passed'] for r in rows),'job_id':job,'rows':rows,
            'scope':'in-process ASGI integration, no external API; review fixture explicitly marked as test'}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--rerank',action='store_true'); ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/workbench/evaluation_v1')
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    metrics={'checker':checker_eval(),'reliability':reliability_eval(),'api':api_eval(),'api_calls':0}
    dump(args.out_dir/'metrics.json',metrics)
    if args.rerank: dump(args.out_dir/'rerank_scores.json',retrieval_eval(args.out_dir))
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    if metrics['checker']['correct']!=metrics['checker']['fixtures'] or metrics['api']['passed']!=metrics['api']['checks'] or metrics['reliability']['passed']!=metrics['reliability']['cases']: sys.exit(1)


if __name__=='__main__': main()
