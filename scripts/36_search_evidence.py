"""Portable, offline BGE/BM25 search demonstration. No chat API."""
import argparse
import html
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.hybrid_rag import HybridIndex


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--query',default='关于河南媒体评杨丞琳道歉，哪里能核对讨论持续时间与地域分布？')
    ap.add_argument('--method',choices=['keyword_overlap','bm25','embedding','hybrid'],default='hybrid')
    ap.add_argument('--topic',default=None)
    ap.add_argument('--corpus',type=Path,default=PROJECT_ROOT/'runs/evaluation/retrieval_v2_20261017/corpus.json')
    ap.add_argument('--out-dir',type=Path,default=PROJECT_ROOT/'runs/retrieval_demo/latest')
    args=ap.parse_args()
    index=HybridIndex(args.corpus)
    result=index.retrieve(args.query,topic=args.topic,method=args.method)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    body='<h1>本地语义与混合检索</h1><p>'+html.escape(args.query)+'</p><p>方法：'+args.method+'；聊天API调用：0</p>'
    for i,c in enumerate(result['hits'],1):
        body+='<section><h2>'+str(i)+'. '+html.escape(c['title'])+'</h2><p>'+html.escape(c['text'])+'</p><small>来源：'+html.escape(c.get('local_path',c['url']))+'；doc_id：'+c['doc_id']+'</small></section>'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>本地检索演示</title><style>body{max-width:1000px;margin:40px auto;padding:20px;background:#101b2d;color:#e2eafa;font:16px/1.8 system-ui}section{background:#1a2940;border-radius:12px;padding:20px;margin:20px 0}small{color:#9ab7d6}</style>'+body+'</html>'
    (args.out_dir/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps({'method':args.method,'api_calls':0,'hits':[{k:c[k] for k in ['doc_id','title','score']} for c in result['hits']],
                      'page':str(args.out_dir/'index.html')},ensure_ascii=False))


if __name__=='__main__':
    main()
