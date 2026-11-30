"""Source-body retrieval pilot. Candidate gold is user-approved, not blindly repaired."""
import sys,json,hashlib,time
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evals.run_retrieval_eval import Retriever,score_ranking,aggregate,assert_denominator,distribution
from evals.run_retrieval_sensitivity import fuse
from psyagent.hybrid_rag import HybridIndex
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
 src=ROOT/'review/rag_source_redesign_20261117';out=ROOT/'results/source_rag_pilot_20261117'
 if out.exists():raise ValueError('Refuse overwrite')
 review=json.loads((src/'review_input.json').read_text('utf-8'));corpus=json.loads((src/'corpus.json').read_text('utf-8'));byid={c['chunk_id']:c for c in corpus}
 docs=json.loads((src/'source_manifest.json').read_text('utf-8'));family={d['doc_id']:('nuclear' if 'mfa.gov.cn' in d['url'] else 'rail_and_social_news' if 'moj.gov.cn' in d['url'] else 'sports_statistics' if 'c112436' in d['url'] else 'taiwan_press' if 'gwytb' in d['url'] else 'gym_collapse_and_safety') for d in docs if d['status']=='downloaded'}
 approved=[];excluded=[]
 for q in review['items']:
  if not q['final_gold']:
   excluded.append({'qid':q['qid'],'reason':'no_located_gold_before_freeze','query':q['query']});continue
  assert all(g in byid for g in q['final_gold'])
  approved.append({**q,'gold':q['final_gold'],'family':family[q['source_doc_id']],'split':'dev' if family[q['source_doc_id']] in ('nuclear','sports_statistics') else 'test'})
 assert len(approved)+len(excluded)==24
 assert not {q['family'] for q in approved if q['split']=='dev'}&{q['family'] for q in approved if q['split']=='test'}
 manifest={'approval':'user chat: 都对','n_approved_candidates':24,'n_evaluable':len(approved),'n_excluded_no_gold':len(excluded),'exclusions':excluded,'scope':'exploratory source-body pilot; source-family split, small independent family count','api_calls_added':0,'model':HybridIndex.MODEL,'candidate_rule':'all 113 body chunks for every query; no title injection or entity prefilter','gold_rule':'approved explicit gold retained; no post-ranking expansion','limitations':['Gold recall may be incomplete, especially overlapping passages and multiple sources; requires evidence-completeness audit for certification','Only two test source families, so do not claim generalization or significance','Corpus and candidate queries have been inspected; not blind heldout deployment data','Four draft quote-contract flags retained for audit; two without gold excluded before freeze','Publication dates unknown; no time-filter scoring'],'rrf_grid':{'constants':[20,60,100],'weights':[[1,1],[2,1],[1,2]]},'selection':'development MRR, then Recall, then prefer default60/equal; stable grid order final tie','corpus_sha256':hashlib.sha256((src/'corpus.json').read_bytes()).hexdigest(),'review_sha256':hashlib.sha256((src/'review_input.json').read_bytes()).hexdigest(),'split_counts':dict(Counter(q['split'] for q in approved))}
 dump(out/'manifest.json',manifest);dump(out/'frozen_questions.json',approved);dump(out/'corpus.json',corpus)
 from fastembed import TextEmbedding
 model=TextEmbedding(HybridIndex.MODEL,cache_dir=str(ROOT/'runs/embedding_models'),threads=2,local_files_only=True)
 v=np.array(list(model.passage_embed([c['text'] for c in corpus])),dtype=float);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
 lex={m:Retriever(m) for m in ['keyword','bm25']};cache={}
 def rank(q):
  if q['qid'] not in cache:
   t=time.perf_counter();vec=np.array(next(model.query_embed([q['query']])),dtype=float);vec/=max(np.linalg.norm(vec),1e-12);dense=sorted([(c['chunk_id'],float(s)) for c,s in zip(corpus,v@vec)],key=lambda x:(-x[1],x[0]));dense_time=time.perf_counter()-t
   t=time.perf_counter();bm=lex['bm25'].rank(q['query'],corpus);bm_time=time.perf_counter()-t
   cache[q['qid']]={'keyword':lex['keyword'].rank(q['query'],corpus),'bm25':bm,'embedding':dense,'dense_seconds':dense_time,'bm25_seconds':bm_time}
  return cache[q['qid']]
 def row(q,m,r):return {'qid':q['qid'],'split':q['split'],'track':q['track'],'family':q['family'],'method':m,'gold':q['gold'],**score_ranking(q['gold'],r,3)}
 dev=[q for q in approved if q['split']=='dev'];grid=[]
 for c in [20,60,100]:
  for w in [[1,1],[2,1],[1,2]]:grid.append({'constant':c,'weights':w,**aggregate([row(q,'hybrid',fuse(rank(q)['bm25'],rank(q)['embedding'],c,w)) for q in dev])})
 best=max(grid,key=lambda x:(x['mrr_at_k'],x['recall_at_k'],int(x['constant']==60 and x['weights']==[1,1])))
 dump(out/'dev_sensitivity.json',grid);dump(out/'selected_before_test.json',best)
 metrics=[];rows=[];analyses=[]
 rng=np.random.default_rng(42);randoms=[]
 for _ in range(1000):randoms.append(np.mean([bool(set(rng.choice(list(byid),3,replace=False))&set(q['gold'])) for q in approved if q['split']=='test']))
 for split in ['dev','test']:
  qs=[q for q in approved if q['split']==split];by_method={m:[] for m in ['keyword','bm25','embedding','hybrid_default','hybrid_selected']}
  for q in qs:
   r=rank(q);ranks={m:r[m] for m in ['keyword','bm25','embedding']};ranks['hybrid_default']=fuse(r['bm25'],r['embedding'],60,[1,1]);ranks['hybrid_selected']=fuse(r['bm25'],r['embedding'],best['constant'],best['weights'])
   for m,ranking in ranks.items():by_method[m].append(row(q,m,ranking))
   analyses.append({'qid':q['qid'],'query':q['query'],'split':split,'track':q['track'],'source':q['source_url'],'proposed_quote':q['quote'],'gold':q['gold'],'gold_text':[byid[g]['text'] for g in q['gold']],'results':{m:{**score_ranking(q['gold'],ranking,3),'top3_text':[byid[cid]['text'] for cid,s in ranking[:3]]} for m,ranking in ranks.items()}})
  for m,rs in by_method.items():
   stat=aggregate(rs);assert_denominator({'setting':split,'retriever':m,**stat});base=by_method['bm25'];delta=[r['rr']-b['rr'] for r,b in zip(rs,base)]
   metric={'split':split,'method':m,**stat,'n_source_families':len({q['family'] for q in qs}),'delta_mrr_vs_bm25':sum(delta)/len(delta),'ci':None,'ci_reason':'Too few independent source families; do not attach a misleading significance claim','by_track':{t:aggregate([r for r in rs if r['track']==t]) for t in sorted({q['track'] for q in qs})},'pool_size':len(corpus),'gold_distribution':distribution([len(q['gold']) for q in qs])}
   metrics.append(metric);rows+=rs
 dump(out/'metrics.json',metrics);dump(out/'per_query.json',rows);dump(out/'error_analysis.json',analyses);dump(out/'random_baseline.json',{'test_random_recall_mean':float(np.mean(randoms)),'p95':float(np.quantile(randoms,.95)),'iterations':1000,'seed':42})
 for r in rows:
  first=next((i for i,c in enumerate(r['top_k_ids'],1) if c in r['gold']),None);assert first==r['first_relevant_rank'] and r['rr']==(1/first if first else 0)
 dump(out/'verification.json',{'per_query_recomputed':len(rows),'all_denominators_correct':True,'n_missing_gold_excluded':len(excluded),'all_methods_same_candidate_pool':True,'api_calls_added':0})
 lines=['# 真实正文检索探索实验','','24条批准候选中2条无可定位gold，冻结前排除；22条可评测。不是旧57题或人工双盲基准。',f"开发集{len(dev)}题；测试集{len(approved)-len(dev)}题。按来源事件族分组，测试仅两个族，不能宣称统计显著或开放域泛化。",f"选择参数：常数{best['constant']}，权重{best['weights']}。",'','|split|method|N|Recall@3|MRR@3|','|---|---|---:|---:|---:|']
 for m in metrics:lines.append(f"|{m['split']}|{m['method']}|{m['n_queries']}|{m['recall_at_k']:.4f}|{m['mrr_at_k']:.4f}|")
 lines+=['','原文快照、片段、gold和逐题Top3见对应JSON。候选全库113个正文chunk，不注入标题，不按事件名预筛。未将未经定位的证据伪造为gold；现有gold是否穷尽全部等价片段仍待进一步审计。','本轮只报告探索结果；不更新简历、Word、题库或默认线上策略。']
 (out/'report.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({'selected':best,'test':[x for x in metrics if x['split']=='test']},ensure_ascii=False))
if __name__=='__main__':main()
