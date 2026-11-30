"""Chunk-level, full-query-denominator evaluation. No generated production data."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import random
import re
import sys
import uuid
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ('same-event', 'cross-event')
RETRIEVERS = ('keyword', 'bm25')


try:
    from .validate_inputs import validate_inputs, InputValidationError
except ImportError:
    from validate_inputs import validate_inputs, InputValidationError


def candidate_pool(corpus,query):
    if query['mode'] not in MODES: raise ValueError('invalid mode')
    same=query['mode']=='same-event'
    return [c for c in corpus if (c['event_id']==query['event_id'])==same]


def chinese_bigrams(text):
    """jieba first; overlapping Han bigrams inside each token, never across tokens."""
    import jieba
    jieba.setLogLevel(logging.ERROR)
    # Cache in the system-designated temp directory when writable, not in corpus.
    tokens=[]
    for word in jieba.lcut(text,HMM=False):
        for run in re.findall(r'[\u3400-\u4dbf\u4e00-\u9fff]+',word):
            tokens.extend(run[i:i+2] for i in range(len(run)-1))
    return tokens


class Retriever:
    def __init__(self,method,*,k1=1.5,b=.75):
        if method not in RETRIEVERS: raise ValueError('unknown retriever')
        self.method=method; self.k1=k1; self.b=b; self.cache={}; self.token_cache={}

    def rank(self,query,pool):
        if self.method=='keyword':
            hits=[(c['chunk_id'],c['text'].count(query)) for c in pool]
            return sorted((h for h in hits if h[1]>0),key=lambda h:(-h[1],h[0]))
        if not pool: return []
        from rank_bm25 import BM25Okapi
        tokens=chinese_bigrams(query)
        if not tokens: return []
        key=tuple(c['chunk_id'] for c in pool)
        if key not in self.cache:
            for c in pool:
                if c['chunk_id'] not in self.token_cache: self.token_cache[c['chunk_id']]=chinese_bigrams(c['text'])
            texts=[self.token_cache[c['chunk_id']] for c in pool]
            self.cache[key]=BM25Okapi(texts,k1=self.k1,b=self.b) if any(texts) else None
        index=self.cache[key]
        if index is None: return []
        scores=index.get_scores(tokens)
        # Native scores retained, including negative/zero IDF for matching terms.
        # No-term-overlap chunks are not fabricated retrieval hits or Top-k fillers.
        terms=set(tokens)
        return sorted(((c['chunk_id'],float(s)) for c,s in zip(pool,scores)
                       if terms.intersection(self.token_cache[c['chunk_id']])),key=lambda h:(-h[1],h[0]))


def score_ranking(gold,ranking,k):
    gold=set(gold); top=[cid for cid,_ in ranking[:k]]
    first=next((rank for rank,cid in enumerate(top,1) if cid in gold),None)
    return {'top_k_ids':top,'first_relevant_rank':first,'hit':int(first is not None),
            'rr':1/first if first is not None else 0.0}


def assert_denominator(metric):
    if metric['mrr_denominator']!=metric['n_queries_approved'] or metric['n_queries']!=metric['n_queries_approved']:
        raise RuntimeError('ACCEPTANCE FAILED: mrr_denominator != n_queries_approved')
    print(f"[PASS] {metric['setting']}/{metric['retriever']}: mrr_denominator = n_queries_approved = {metric['n_queries_approved']}")


def aggregate(rows):
    if not rows: raise ValueError('cannot aggregate an empty query group')
    n=len(rows)
    return {'n_queries':n,'n_queries_approved':n,'mrr_denominator':n,'recall_at_k':sum(r['hit'] for r in rows)/n,
            'mrr_at_k':sum(r['rr'] for r in rows)/n}


def stream_seed(seed,*labels):
    return int.from_bytes(hashlib.sha256(json.dumps([seed,*labels],ensure_ascii=False).encode()).digest(),'big')


def distribution(values):
    import numpy as np
    return {'n':len(values),'mean':float(np.mean(values)),
            'p10':float(np.quantile(values,.10,method='linear')),
            'p90':float(np.quantile(values,.90,method='linear')),
            'frequency':dict(sorted(Counter(values).items()))}


def random_baseline(queries,pools,k,seed):
    import numpy as np
    rng=random.Random(seed); simulations=[]
    for _ in range(1000):
        hits=0
        for q in queries:
            ids=[c['chunk_id'] for c in pools[q['qid']]]
            hits+=bool(set(rng.sample(ids,min(k,len(ids)))) & set(q['gold']))
        simulations.append(hits/len(queries))
    return float(np.mean(simulations)),float(np.quantile(simulations,.95,method='linear')),simulations


def paired_bootstrap(keyword,bm25,seed,iterations=10000):
    import numpy as np
    if [r['qid'] for r in keyword]!=[r['qid'] for r in bm25]: raise RuntimeError('bootstrap query pairing mismatch')
    values=np.array([[a['hit'],a['rr'],b['hit'],b['rr']] for a,b in zip(keyword,bm25)],dtype=float)
    rng=np.random.default_rng(seed); samples=np.empty((iterations,4))
    for i in range(iterations): samples[i]=values[rng.integers(0,len(values),size=len(values))].mean(axis=0)
    ci=lambda a:[float(x) for x in np.quantile(a,[.025,.975],method='linear')]
    return {'keyword':(ci(samples[:,0]),ci(samples[:,1])), 'bm25':(ci(samples[:,2]),ci(samples[:,3])),
        'delta':(ci(samples[:,2]-samples[:,0]),ci(samples[:,3]-samples[:,1]))}


def evaluate(corpus,queries,*,k,seed,k1=1.5,b=.75,bootstrap_iterations=10000):
    retrievers={m:Retriever(m,k1=k1,b=b) for m in RETRIEVERS}
    metrics=[]; per_query=[]; diagnostics={}; audit_rankings={}
    for setting in MODES:
        group=[q for q in queries if q['mode']==setting]
        if not group:
            print(f'[NOT RUN] {setting}: no supplied queries; no fabricated metrics')
            continue
        pools={q['qid']:candidate_pool(corpus,q) for q in group}
        sizes=distribution([len(pools[q['qid']]) for q in group]); golds=distribution([len(q['gold']) for q in group])
        eligible=distribution([len(set(q['gold'])&{c['chunk_id'] for c in pools[q['qid']]}) for q in group])
        rb,rp,simulations=random_baseline(group,pools,k,stream_seed(seed,'random',setting))
        rows_by_method={}
        for method,retriever in retrievers.items():
            rows=[]
            for q in group:
                ranking=retriever.rank(q['query'],pools[q['qid']])
                row={'setting':setting,'retriever':method,'k':k,'qid':q['qid'],'gold':q['gold'],
                    **score_ranking(q['gold'],ranking,k),'query_len':len(q['query']),'gold_len':len(q['gold'])}
                rows.append(row); audit_rankings[(q['qid'],method)]=[cid for cid,_ in ranking[:3]]
            rows_by_method[method]=rows; per_query.extend(rows)
        ci=paired_bootstrap(rows_by_method['keyword'],rows_by_method['bm25'],stream_seed(seed,'bootstrap',setting),bootstrap_iterations)
        keyword_metrics=aggregate(rows_by_method['keyword'])
        for method in RETRIEVERS:
            stat=aggregate(rows_by_method[method])
            metric={'setting':setting,'retriever':method,'k':k,**stat,
                'pool_size_mean':sizes['mean'],'pool_size_p10':sizes['p10'],'pool_size_p90':sizes['p90'],
                'gold_per_query_mean':golds['mean'],'recall_random_baseline':rb,'recall_random_p95':rp,
                'delta_recall_vs_keyword':stat['recall_at_k']-keyword_metrics['recall_at_k'],
                'delta_mrr_vs_keyword':stat['mrr_at_k']-keyword_metrics['mrr_at_k'],
                'bootstrap_95ci_recall':ci[method][0],'bootstrap_95ci_mrr':ci[method][1],
                'bootstrap_95ci_delta_recall_vs_keyword':ci['delta'][0] if method=='bm25' else [0.,0.],
                'bootstrap_95ci_delta_mrr_vs_keyword':ci['delta'][1] if method=='bm25' else [0.,0.],
                'denominator_definition':'all approved queries with setting-valid gold, including every retrieval miss',
                'pool_size_distribution':sizes,'gold_per_query_distribution':golds,'eligible_gold_distribution':eligible}
            assert_denominator(metric)
            if stat['recall_at_k']>.90:
                print('[WARNING] 候选池过小或 gold 标注过宽: '+json.dumps({
                    'setting':setting,'retriever':method,'recall_at_k':stat['recall_at_k'],
                    'pool_size':sizes,'gold_per_query':golds},ensure_ascii=False))
            metrics.append(metric)
        diagnostics[setting]={'candidate_chunk_ids':{qid:[c['chunk_id'] for c in pool] for qid,pool in pools.items()},
            'gold_counts':{q['qid']:len(q['gold']) for q in group},'random_recall_simulations':simulations}
    return metrics,per_query,diagnostics,audit_rankings


def audit_sample(corpus,queries,rankings,seed):
    by_id={c['chunk_id']:c for c in corpus}
    selected=random.Random(stream_seed(seed,'audit')).sample(queries,min(20,len(queries)))
    print(f'[AUDIT] randomly selected {len(selected)} of {len(queries)} queries (maximum 20)')
    for q in selected:
        print(f"\nqid={q['qid']} mode={q['mode']} event_id={q['event_id']}\nQUERY: {q['query']}")
        for cid in q['gold']: print(f'GOLD [{cid}]: {by_id[cid]["text"]}')
        for method in RETRIEVERS:
            print(f'TOP-3 {method}:')
            for cid in rankings[(q['qid'],method)]: print(f'[{cid}]: {by_id[cid]["text"]}')


def write_outputs(out,metrics,rows,diagnostics,metadata,validation):
    # The independent validator is authoritative, not just the row count created
    # by a retriever. A lost query must fail before any metric file is created.
    for metric in metrics:
        metric['n_queries_approved']=validation['counts']['n_queries_approved']
        assert_denominator(metric)
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    def dump(name,obj): (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for m in metrics:
        m.update({key:value for key,value in validation['counts'].items() if key!='n_queries_approved'})
    payload={'metadata':metadata,'validation':{key:validation[key] for key in ('counts','excluded','adjudications','cross_event_mismatch_policy')},'metrics':metrics}
    dump('retrieval_metrics.json',payload)
    # Canonical denominator-explicit copies; the fixed-name JSON is a compatibility
    # envelope whose every metric also explicitly declares the approved denominator.
    suffix=validation['setting']+'_denominator_n_queries_approved'
    dump(f'retrieval_metrics_{suffix}.json',payload)
    fields=['setting','retriever','k','qid','gold','top_k_ids','first_relevant_rank','hit','query_len','gold_len']
    with (out/'per_query.csv').open('w',encoding='utf-8-sig',newline='') as target:
        writer=csv.DictWriter(target,fieldnames=fields); writer.writeheader()
        for row in rows:
            values={key:row[key] for key in fields}
            for key in ('gold','top_k_ids'): values[key]=json.dumps(values[key],ensure_ascii=False)
            writer.writerow(values)
    (out/f'per_query_{suffix}.csv').write_bytes((out/'per_query.csv').read_bytes())
    dump('retrieval_diagnostics.json',diagnostics)
    dump('validation_report.json',{key:value for key,value in validation.items() if key not in ('corpus','queries','all_queries')})


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus',type=Path,default=ROOT/'data/eval/corpus.jsonl')
    ap.add_argument('--queries',type=Path,default=ROOT/'data/eval/queries.jsonl')
    ap.add_argument('--annotations',type=Path,default=ROOT/'data/eval/annotations.jsonl')
    ap.add_argument('--query-events',type=Path,help='optional explicit JSON object qid -> event_id; inline wins')
    ap.add_argument('--setting',choices=MODES,required=True)
    ap.add_argument('--k',type=int); ap.add_argument('--seed',type=int)
    ap.add_argument('--k1',type=float,default=1.5); ap.add_argument('--b',type=float,default=.75)
    ap.add_argument('--bootstrap-samples',type=int,default=10000)
    ap.add_argument('--output-dir',type=Path,default=ROOT/'results')
    ap.add_argument('--audit',action='store_true')
    args=ap.parse_args(argv)
    try:
        # Validate actual data before imports or result-directory creation.
        validation=validate_inputs(args.corpus,args.queries,args.annotations,setting=args.setting,query_events=args.query_events)
        corpus=validation['corpus']; queries=validation['queries']; annotations=validation['annotations']
        print('[VALIDATED] '+json.dumps(validation['counts'],ensure_ascii=False))
        if not queries: raise InputValidationError(f'{args.queries}:1: qid=<all excluded>: no approved queries with setting-valid gold; no metrics generated')
        config_location=f'{args.queries}:1: qid=<configuration>: '
        if args.k is None or args.k<=0: raise InputValidationError(config_location+'explicit positive --k required (no invented default)')
        if args.seed is None or args.seed<0: raise InputValidationError(config_location+'explicit nonnegative --seed required (no invented default)')
        if not math.isfinite(args.k1) or args.k1<=0 or not math.isfinite(args.b) or not 0<=args.b<=1: raise InputValidationError(config_location+'invalid BM25 k1/b')
        if args.bootstrap_samples<=0: raise InputValidationError(config_location+'--bootstrap-samples must be positive')
        protected=['retrieval_metrics.json','per_query.csv','retrieval_diagnostics.json','validation_report.json']
        if any((args.output_dir/n).exists() for n in protected): raise InputValidationError('result files already exist; choose a new --output-dir, never mix runs')
        metrics,rows,diagnostics,rankings=evaluate(corpus,queries,k=args.k,seed=args.seed,k1=args.k1,b=args.b,bootstrap_iterations=args.bootstrap_samples)
        sources=[args.corpus,args.queries,args.annotations]+([args.query_events] if args.query_events else [])
        metadata={'experiment_id':str(uuid.uuid4()),'created_at':datetime.now(timezone.utc).isoformat(),
            'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'parameters':{'k':args.k,'seed':args.seed,'k1':args.k1,'b':args.b,'bootstrap_samples':args.bootstrap_samples,
                'random_simulations':1000},
            'versions':{name:importlib.metadata.version(name) for name in ('jieba','rank-bm25','numpy')},
            'definitions':{'recall':'query hit count / ALL approved queries with setting-valid gold','mrr':'truncated reciprocal rank sum / ALL approved queries with setting-valid gold',
                'random_p95':'95th percentile of 1000 whole-query-set Monte Carlo recalls, not a CI of their mean',
                'bootstrap':'query-resampled paired percentile 95% interval; linear quantiles',
                'tokenization':'jieba HMM=False; overlapping Han bigrams within each token; no cross-token concatenation',
                'keyword':'case-sensitive literal query substring; Python str.count non-overlapping occurrences; zero counts omitted',
                'bm25':'BM25Okapi fitted on entire scenario pool; rank only chunks sharing a query bigram; native zero/negative scores retained; never pad no-overlap chunks',
                'ties':'chunk_id ascending, independent of gold','text_normalization':'query.strip only; corpus unchanged','query_len':'Unicode code points of stripped query'},
            'annotation_records':annotations,'not_implemented_from_full_spec':['event/date filter ablations require additional filter inputs',
                'extractive declarations and cross-event rewritten controls require additional supplied query metadata'],
            'scope':'requested retrieval implementation; not certification of all TODOs in EVAL_SPEC.md'}
        if args.audit: audit_sample(corpus,queries,rankings,args.seed)
        write_outputs(args.output_dir,metrics,rows,diagnostics,metadata,validation)
        print('[PASS] outputs written: '+str(args.output_dir))
        return 0
    except (InputValidationError,ImportError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr)
        return 2


if __name__=='__main__': sys.exit(main())
