import json,sys,hashlib,time
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evals.validate_inputs import validate_inputs
from evals.run_retrieval_eval import Retriever,candidate_pool,score_ranking,aggregate,distribution,random_baseline,stream_seed,assert_denominator
from psyagent.hybrid_rag import HybridIndex
def dump(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def jsonl(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
def fuse(a,b,c,w):
 scores={}
 for ranking,weight in zip([a,b],w):
  for rank,(cid,_) in enumerate(ranking,1):scores[cid]=scores.get(cid,0)+weight/(c+rank)
 return sorted(scores.items(),key=lambda x:(-x[1],x[0]))
def bootstrap(rows,base,groups):
 # Queries on the same target event are correlated: resample events, not rows.
 rng=np.random.default_rng(42);names=sorted(set(groups));ix={g:np.flatnonzero(np.array(groups)==g) for g in names}
 hit=np.array([r['hit'] for r in rows]);rr=np.array([r['rr'] for r in rows]);bh=np.array([r['hit'] for r in base]);br=np.array([r['rr'] for r in base]);samples=[]
 for _ in range(10000):
  idx=np.concatenate([ix[g] for g in rng.choice(names,len(names),replace=True)])
  samples.append([hit[idx].mean(),rr[idx].mean(),(hit-bh)[idx].mean(),(rr-br)[idx].mean()])
 return dict(zip(['recall','mrr','delta_recall_vs_bm25','delta_mrr_vs_bm25'],np.quantile(samples,[.025,.975],axis=0).T.tolist()))
def main():
 review=ROOT/'review/retrieval_sensitivity_20261117';out=ROOT/'results/retrieval_sensitivity_20261117'
 if out.exists():raise ValueError('Refusing overwrite of experiment output')
 inp=json.loads((review/'review_input.json').read_text('utf-8'));plan=json.loads((review/'plan.json').read_text('utf-8'))
 assert hashlib.sha256((review/'corpus.jsonl').read_bytes()).hexdigest()==plan['corpus_sha256']
 approval={'source':'user chat','verbatim':'都正确','approved_items':len(inp['items']),'approval_recorded_at':datetime.now().isoformat(),'input_sha256':hashlib.sha256((review/'review_input.json').read_bytes()).hexdigest()}
 dump(out/'approval.json',approval)
 meta={x['qid']:x for x in inp['items']};validated={};manifest={'plan':plan,'approval':approval,'phase':'frozen_before_ranking','api_calls':0,'model':HybridIndex.MODEL,'pool_scope':'cross-event: full corpus excluding query.event_id','bootstrap_unit':'target evidence event','known_limits':['Previously inspected corpus; not blind new-event evaluation','Three templated tasks per event, with explicit target titles','Development/test isolation is target event only; source events and corpus overlap','Gold follows approved proposed chunks, not independent double annotation','Corpus date is fact-card date, not underlying comment date; no date-filter ablation']}
 for split in ['dev','test']:
  folder=out/'inputs'/split;folder.mkdir(parents=True)
  (folder/'corpus.jsonl').write_bytes((review/'corpus.jsonl').read_bytes())
  qs=[{'qid':x['qid'],'event_id':x['event_id'],'query':x['query'],'mode':'cross-event','gold':x['final_gold']} for x in inp['items'] if x['planned_split']==split]
  jsonl(folder/'queries.jsonl',qs);jsonl(folder/'annotations.jsonl',[{'qid':q['qid'],'annotator':'user_chat_approval','decision':'approved','note':'Explicit approval of all candidates in chat; original candidate package preserved.'} for q in qs])
  validated[split]=validate_inputs(folder/'corpus.jsonl',folder/'queries.jsonl',folder/'annotations.jsonl',setting='cross-event')
  manifest[split]={'n_queries':len(qs),'target_events':sorted({meta[q['qid']]['target_event_id'] for q in qs}),'hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.jsonl')}}
 assert not set(manifest['dev']['target_events'])&set(manifest['test']['target_events'])
 dump(out/'manifest.json',manifest)
 from fastembed import TextEmbedding
 model=TextEmbedding(HybridIndex.MODEL,cache_dir=str(ROOT/'runs/embedding_models'),threads=2,local_files_only=True)
 corpus=validated['dev']['corpus'];t=time.perf_counter();v=np.array(list(model.passage_embed([x['text'] for x in corpus])),dtype=float);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12);vectors={c['chunk_id']:x for c,x in zip(corpus,v)};manifest['corpus_embedding_seconds']=time.perf_counter()-t
 lexical={m:Retriever(m) for m in ['keyword','bm25']};cache={}
 def rankings(q):
  if q['qid'] in cache:return cache[q['qid']]
  pool=candidate_pool(corpus,q);t=time.perf_counter();qv=np.array(next(model.query_embed([q['query']])),dtype=float);qv/=max(np.linalg.norm(qv),1e-12)
  dense=sorted([(c['chunk_id'],float(vectors[c['chunk_id']]@qv)) for c in pool],key=lambda x:(-x[1],x[0]));embedding_seconds=time.perf_counter()-t
  t=time.perf_counter();bm=lexical['bm25'].rank(q['query'],pool);bm_seconds=time.perf_counter()-t
  cache[q['qid']]={'pool':pool,'bm25':bm,'embedding':dense,'keyword':lexical['keyword'].rank(q['query'],pool),'embedding_query_and_rank_seconds':embedding_seconds,'bm25_rank_seconds':bm_seconds}
  return cache[q['qid']]
 def score(q,rank,method):return {'qid':q['qid'],'method':method,'target_event':meta[q['qid']]['target_event_id'],'type':meta[q['qid']]['type'],'gold':q['gold'],**score_ranking(q['gold'],rank,3)}
 dev=validated['dev']['queries'];grid=[]
 for constant in plan['rrf_constants']:
  for weights in plan['weight_pairs']:
   rows=[score(q,fuse(rankings(q)['bm25'],rankings(q)['embedding'],constant,weights),'hybrid') for q in dev];stat=aggregate(rows)
   grid.append({'constant':constant,'weights':weights,**stat})
 # Predeclared: MRR, Recall, then preference for c=60/equal weights; final stable grid order.
 selected=max(grid,key=lambda r:(r['mrr_at_k'],r['recall_at_k'],int(r['constant']==60 and r['weights']==[1,1])))
 dump(out/'dev_sensitivity.json',grid);dump(out/'selected_before_test.json',{'selected':selected,'test_scoring_started':False,'selected_at':datetime.now().isoformat()})
 allrows=[];metrics=[]
 for split in ['dev','test']:
  queries=validated[split]['queries'];pools={q['qid']:rankings(q)['pool'] for q in queries};rand,p95,_=random_baseline(queries,pools,3,stream_seed(42,split))
  bymethod={m:[] for m in ['keyword','bm25','embedding','hybrid_default','hybrid_selected']}
  for q in queries:
   x=rankings(q);ranks={m:x[m] for m in ['keyword','bm25','embedding']};ranks['hybrid_default']=fuse(x['bm25'],x['embedding'],60,[1,1]);ranks['hybrid_selected']=fuse(x['bm25'],x['embedding'],selected['constant'],selected['weights'])
   for m,rank in ranks.items():bymethod[m].append({'split':split,**score(q,rank,m)})
  for m,rows in bymethod.items():
   stat=aggregate(rows);assert_denominator({'setting':split,'retriever':m,**stat});groups=[r['target_event'] for r in rows]
   metric={'split':split,'method':m,**stat,'pool_distribution':distribution([len(pools[q['qid']]) for q in queries]),'gold_distribution':distribution([len(q['gold']) for q in queries]),'random_recall_mean':rand,'random_recall_p95':p95,'cluster_bootstrap_95ci':bootstrap(rows,bymethod['bm25'],groups),'type_metrics':{typ:aggregate([r for r in rows if r['type']==typ]) for typ in sorted({r['type'] for r in rows})}}
   metrics.append(metric);allrows+=rows
   if stat['recall_at_k']>.9:print('WARNING: 候选池过小或gold标注过宽',split,m,flush=True)
  cases=[]
  for i,q in enumerate(queries):
   b=bymethod['bm25'][i];d=bymethod['embedding'][i];f=bymethod['hybrid_selected'][i]
   cases.append({'qid':q['qid'],'query':q['query'],'type':meta[q['qid']]['type'],'bm25_only_hit':bool(b['hit'] and not d['hit']),'embedding_only_hit':bool(d['hit'] and not b['hit']),'hybrid_rr_delta':f['rr']-b['rr'],'bm25':b,'embedding':d,'hybrid_selected':f,'gold_text':[c['text'] for c in corpus if c['chunk_id'] in q['gold']]})
  dump(out/(split+'_error_analysis.json'),cases)
 jsonl(out/'per_query.jsonl',allrows);dump(out/'metrics.json',metrics)
 dump(out/'timing.json',{'scope':'Single warm process; embedding includes query encoding, BM25 includes candidate-specific index creation; not production latency benchmark','per_query':{qid:{k:v for k,v in x.items() if k.endswith('seconds')} for qid,x in cache.items()}})
 manifest['phase']='completed';manifest['selected']=selected;dump(out/'manifest.json',manifest)
 lines=['# RRF敏感性与独立冻结问题对照','','本地评测；开发27题、测试30题，目标证据事件隔离。语料与模板已被观察，不是新事件盲测。','',f"开发集选定 c={selected['constant']}, 权重={selected['weights']}。测试集不用于调参。",'','|split|method|N|Recall@3|MRR@3|ΔMRR对BM25的事件聚类95% CI|','|---|---|---:|---:|---:|---|']
 for r in metrics:lines.append(f"|{r['split']}|{r['method']}|{r['n_queries']}|{r['recall_at_k']:.4f}|{r['mrr_at_k']:.4f}|{r['cluster_bootstrap_95ci']['delta_mrr_vs_bm25']}|")
 lines+=['','置信区间按目标事件聚类抽样10000次；测试仅10个目标事件，检验力有限。候选池、gold与随机基线见metrics.json。未做过滤消融，也未进行在线端到端延迟验收。']
 (out/'report.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'selected':selected,'test':[r for r in metrics if r['split']=='test']},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
