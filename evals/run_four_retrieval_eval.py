"""Four retrievers on the existing human-approved corpus, with one strict protocol."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from evals.validate_inputs import validate_inputs
from evals.run_retrieval_eval import (Retriever,candidate_pool,score_ranking,aggregate,distribution,
    random_baseline,paired_bootstrap,assert_denominator,stream_seed)
from psyagent.hybrid_rag import HybridIndex

def rank_four(query,pool,lexical,vectors,query_vector):
    keyword=lexical['keyword'].rank(query,pool);bm25=lexical['bm25'].rank(query,pool)
    semantic=sorted([(c['chunk_id'],float(vectors[c['chunk_id']]@query_vector)) for c in pool],key=lambda x:(-x[1],x[0]))
    fused={}
    for ranking in (bm25,semantic):
        for i,(cid,_) in enumerate(ranking,1):fused[cid]=fused.get(cid,0)+1/(60+i)
    return {'keyword':keyword,'bm25':bm25,'embedding':semantic,
        'hybrid':sorted(fused.items(),key=lambda x:(-x[1],x[0]))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--k',type=int,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    if (a.out/'metrics.json').exists():raise ValueError('never overwrite evaluation')
    from fastembed import TextEmbedding
    model=TextEmbedding(HybridIndex.MODEL,cache_dir=str(ROOT/'runs/embedding_models'),threads=2,local_files_only=True)
    metrics=[];allrows=[];manifest={}
    for setting in ['same-event','cross-event']:
        folder=a.suite/setting
        v=validate_inputs(folder/'corpus.jsonl',folder/'queries.jsonl',folder/'annotations.jsonl',setting=setting)
        corpus=v['corpus'];queries=v['queries']
        # Do not infer event assignment or relevance from the embedding model.
        values=np.array(list(model.passage_embed([c['text'] for c in corpus])),dtype=float)
        values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
        vectors={c['chunk_id']:value for c,value in zip(corpus,values)}
        qvalues=np.array(list(model.query_embed([q['query'] for q in queries])),dtype=float)
        qvalues/=np.maximum(np.linalg.norm(qvalues,axis=1,keepdims=True),1e-12)
        pools={q['qid']:candidate_pool(corpus,q) for q in queries}
        random_mean,random_p95,_=random_baseline(queries,pools,a.k,stream_seed(a.seed,setting))
        rows={m:[] for m in ['keyword','bm25','embedding','hybrid']}
        lexical={m:Retriever(m) for m in ['keyword','bm25']}
        for q,qv in zip(queries,qvalues):
            for method,ranking in rank_four(q['query'],pools[q['qid']],lexical,vectors,qv).items():
                rows[method].append({'setting':setting,'retriever':method,'qid':q['qid'],'gold':q['gold'],**score_ranking(q['gold'],ranking,a.k)})
        base=aggregate(rows['keyword']);sizes=distribution([len(pools[q['qid']]) for q in queries]);golds=distribution([len(q['gold']) for q in queries])
        for method,rs in rows.items():
            stat=aggregate(rs);assert_denominator({'setting':setting,'retriever':method,**stat})
            ci=paired_bootstrap(rows['keyword'],rs,stream_seed(a.seed,'ci',setting),iterations=10000)
            metric={'setting':setting,'retriever':method,'k':a.k,**stat,'pool_size_distribution':sizes,'gold_per_query_distribution':golds,
                'recall_random_baseline':random_mean,'recall_random_p95':random_p95,
                'delta_recall_vs_keyword':stat['recall_at_k']-base['recall_at_k'],'delta_mrr_vs_keyword':stat['mrr_at_k']-base['mrr_at_k'],
                'bootstrap_95ci_recall':ci['bm25'][0],'bootstrap_95ci_mrr':ci['bm25'][1],
                'bootstrap_95ci_delta_recall':ci['delta'][0],'bootstrap_95ci_delta_mrr':ci['delta'][1]}
            if stat['recall_at_k']>.9:print('[WARNING] 候选池过小或 gold 标注过宽',json.dumps({'pool':sizes,'gold':golds},ensure_ascii=False))
            metrics.append(metric);allrows.extend(rs);print(json.dumps(metric,ensure_ascii=False),flush=True)
        manifest[setting]={'counts':v['counts'],'hashes':{f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in ['corpus.jsonl','queries.jsonl','annotations.jsonl']}}
    a.out.mkdir(parents=True,exist_ok=True)
    result={'metrics':metrics,'manifest':manifest,'model':HybridIndex.MODEL,'rrf_constant':60,'api_calls':0,'k':a.k,'seed':a.seed,
        'scope':'existing human-reviewed extractive development queries; repeated four-method comparison, not a new blind test; rewrite control pending'}
    (a.out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (a.out/'per_query.jsonl').open('w',encoding='utf-8') as f:
        for row in allrows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    lines=['# 人工复核集四组检索实验','',result['scope'],'','| setting | method | N | Recall@3 | MRR@3 | Recall 95% CI |','|---|---|---:|---:|---:|---|']
    for r in metrics:lines.append(f"| {r['setting']} | {r['retriever']} | {r['n_queries']} | {r['recall_at_k']:.4f} | {r['mrr_at_k']:.4f} | {r['bootstrap_95ci_recall']} |")
    (a.out/'report.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':main()
