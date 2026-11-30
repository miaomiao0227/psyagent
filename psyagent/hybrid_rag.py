"""Local BGE semantic retrieval and reciprocal-rank fusion; no hosted embedding API."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from .config import PROJECT_ROOT
from .rag import EvidenceIndex


class HybridIndex:
    MODEL='BAAI/bge-small-zh-v1.5'
    def __init__(self,corpus,cache_dir=None,method='hybrid'):
        self.lexical=EvidenceIndex(corpus)
        self.cache=Path(cache_dir or PROJECT_ROOT/'runs/retrieval_cache')
        self.cache.mkdir(parents=True,exist_ok=True)
        self.model=None
        self.vectors=None
        self.method=method

    def _model(self):
        if self.model is None:
            from fastembed import TextEmbedding
            portable=PROJECT_ROOT/'runs/embedding_models/bge-small-zh-v1.5'
            options={'specific_model_path':str(portable)} if portable.is_dir() else {}
            self.model=TextEmbedding(self.MODEL,cache_dir=str(PROJECT_ROOT/'runs/embedding_models'),threads=2,local_files_only=True,**options)
        return self.model

    def prepare(self):
        key=hashlib.sha256((self.lexical.corpus_sha256+self.MODEL+'passage-v1').encode()).hexdigest()
        path=self.cache/(key+'.npz')
        if path.exists():
            self.vectors=np.load(path,allow_pickle=False)['vectors']
        else:
            texts=[c['title']+'\n'+c['text'] for c in self.lexical.chunks]
            values=np.array(list(self._model().passage_embed(texts,batch_size=16)),dtype=np.float32)
            self.vectors=values/np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
            np.savez_compressed(path,vectors=self.vectors)
        if len(self.vectors)!=len(self.lexical.chunks):
            raise ValueError('向量缓存与分块数量不匹配')

    def rank(self,query,topic=None,as_of='',method='hybrid'):
        if not isinstance(query,str) or not query.strip() or len(query)>300:
            raise ValueError('query需为1～300字符')
        if as_of:
            datetime.strptime(as_of,'%Y-%m-%d')
        if method in ('bm25','keyword_overlap'):
            topics=[topic] if topic else sorted({d['topic'] for d in self.lexical.documents.values()})
            rows=[c for t in topics for c in self.lexical.rank(query,t,as_of,method)]
            return sorted(rows,key=lambda c:(-c['score'],c['doc_id']))
        if method not in ('embedding','hybrid'):
            raise ValueError('未知检索方法')
        if self.vectors is None:
            self.prepare()
        q=np.asarray(next(self._model().query_embed([query])),dtype=np.float32)
        q=q/max(float(np.linalg.norm(q)),1e-12)
        scores=self.vectors@q
        candidates=[]
        for i,c in enumerate(self.lexical.chunks):
            if (topic is None or c['topic']==topic) and (not as_of or c['published_at']<=as_of):
                candidates.append({**c,'score':float(scores[i])})
        candidates.sort(key=lambda c:(-c['score'],c['chunk_id']))
        dense=[]
        seen=set()
        for c in candidates:
            if c['doc_id'] not in seen:
                dense.append(c)
                seen.add(c['doc_id'])
        if method=='embedding':
            return dense
        sparse=self.rank(query,topic,as_of,'bm25')
        # Fixed RRF hyperparameter, never selected on the test labels.
        merged={}
        for ranking in (sparse[:30],dense[:30]):
            for rank,c in enumerate(ranking,1):
                key=c['doc_id']
                if key not in merged:
                    merged[key]={**c,'score':0.0}
                merged[key]['score']+=1/(60+rank)
        return sorted(merged.values(),key=lambda c:(-c['score'],c['doc_id']))

    def retrieve(self,query,topic=None,as_of='',top_k=3,method=None):
        method=method or self.method
        if not 1<=top_k<=5:
            raise ValueError('top_k需为1～5')
        return {'query':query,'hits':self.rank(query,topic,as_of,method)[:top_k],
                'retriever':method,'model':self.MODEL if method in ('embedding','hybrid') else None,
                'corpus_sha256':self.lexical.corpus_sha256,'note':'本地模型与项目资料检索；相似度不是事实可信度。'}

    def manifest(self):
        return {**self.lexical.manifest(),'retrieval_method':self.method,
                'embedding_model':self.MODEL,'embedding_dimensions':512,'fusion':'fixed RRF k=60',
                'model_execution':'local ONNX CPU; local_files_only=True'}
