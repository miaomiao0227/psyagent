"""Evaluate frozen global candidate pool: keyword/BM25/BGE/RRF, no LLM calls."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.hybrid_rag import HybridIndex


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--suite',type=Path,default=PROJECT_ROOT/'runs/evaluation/retrieval_v2_20261017')
    args=ap.parse_args()
    out=args.suite
    if (out/'scores.json').exists():
        ap.error('评测已存在，不基于结果反复调参；使用新冻结版本')
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    for n,sha in manifest['hashes'].items():
        if hashlib.sha256((out/n).read_bytes()).hexdigest()!=sha:
            raise ValueError('冻结评测文件变化')
    index=HybridIndex(out/'corpus.json')
    index.prepare()
    queries=json.loads((out/'queries.json').read_text(encoding='utf-8'))
    results=[]
    for method in ['keyword_overlap','bm25','embedding','hybrid']:
        rows=[]
        start=time.perf_counter()
        for q in queries:
            ranking=index.rank(q['query'],method=method)
            ids=[c['doc_id'] for c in ranking]
            gold=set(q['relevant_doc_ids'])
            first=next((j for j,d in enumerate(ids,1) if d in gold),None)
            rows.append({**q,'ranking':ids,'top_score':ranking[0]['score'] if ranking else 0,
              'recall_at_3':len(gold&set(ids[:3]))/len(gold) if gold else None,
              'rr':1/first if first else 0.0,'rr_at_3':1/first if first and first<=3 else 0.0})
        dev=[r for r in rows if r['split'] in ('dev','dev_negative')]
        # Threshold is fitted only on dev answerable/no-answer examples, reported separately from ranking metrics.
        thresholds=sorted({r['top_score'] for r in dev}|{0.0})
        thresholds+=[max(thresholds)+1e-6]
        def balanced(th):
            pos=[r for r in dev if r['split']=='dev']
            neg=[r for r in dev if r['split']=='dev_negative']
            return .5*(sum(r['top_score']>=th for r in pos)/len(pos)+sum(r['top_score']<th for r in neg)/len(neg))
        threshold=max(thresholds,key=lambda t:(balanced(t),t))
        scored=[r for r in rows if r['split']=='test']
        neg=[r for r in rows if r['split']=='test_negative']
        result={'method':method,'test_n':len(scored),
          'recall_at_3':sum(r['recall_at_3'] for r in scored)/len(scored),
          'mrr':sum(r['rr'] for r in scored)/len(scored),
          'mrr_at_3':sum(r['rr_at_3'] for r in scored)/len(scored),
          'dev_fitted_threshold':threshold,'test_no_answer_accuracy':sum(r['top_score']<threshold for r in neg)/len(neg),
          'test_answerable_acceptance':sum(r['top_score']>=threshold for r in scored)/len(scored),
          'elapsed_seconds':round(time.perf_counter()-start,3),'per_query':rows}
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='per_query'},ensure_ascii=False),flush=True)
    (out/'scores.json').write_text(json.dumps({'results':results,'embedding_model':index.MODEL,'api_calls':0},ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 扩展检索评测','',f"20事件、{manifest['documents']}文档，全部事件混合为候选池；4个开发事件与16个测试事件互斥。", 
      '64条计分查询；资料以真实统计卡片为主、相关性按字段规则构造，未独立人工复标，不代表开放域新闻RAG。','',
      '| 方法 | Recall@3 | MRR | MRR@3 | 无答案准确率 | 可回答接受率 |','|---|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['method']} | {r['recall_at_3']:.4f} | {r['mrr']:.4f} | {r['mrr_at_3']:.4f} | {r['test_no_answer_accuracy']:.4f} | {r['test_answerable_acceptance']:.4f} |")
    lines+=['','Embedding使用本地BGE-small-zh-v1.5 512维向量；混合检索采用固定RRF(k=60)。',
      'Recall/MRR为未做拒答截断的排序指标；无答案阈值仅由开发集拟合，拒答指标与排序指标分开。',
      '不因测试结果切换权重或挑选模型。全部排名见scores.json，语料/标注哈希见manifest.json。API调用0。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
