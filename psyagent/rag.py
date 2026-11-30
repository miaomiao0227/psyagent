"""Local, reproducible Chinese lexical RAG. No embedding API required."""
from __future__ import annotations
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from .config import PROJECT_ROOT


def terms(text):
    chunks = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z0-9]+', text.lower())
    return [s[i:i+2] for s in chunks for i in range(len(s)-1)] + [s for s in chunks if s.isascii()]


class EvidenceIndex:
    def __init__(self, corpus=None):
        self.corpus = Path(corpus or PROJECT_ROOT/'data/evidence/evidence_seed.json')
        raw = self.corpus.read_bytes()
        self.corpus_sha256 = hashlib.sha256(raw).hexdigest()
        docs = json.loads(raw)['documents']
        self.documents = {d['doc_id']: d for d in docs}
        if len(self.documents) != len(docs):
            raise ValueError('证据doc_id重复')
        self.chunks=[]
        seen=set()
        for d in docs:
            if not d['url'].startswith('https://'):
                local=d.get('local_path','')
                path=Path(local)
                valid_local=(local and not path.is_absolute() and '..' not in path.parts and
                             d['url']==f"project://{local}#{d['doc_id']}" and (PROJECT_ROOT/path).is_file())
                if not valid_local:
                    raise ValueError('证据必须提供https来源或可核验的项目文件来源')
            for start in range(0,len(d['content']),128):
                text=d['content'][start:start+160]
                digest=hashlib.sha256(text.encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                c={k:v for k,v in d.items() if k!='content'}
                c.update(chunk_id=f"{d['doc_id']}:{start}",text=text,sha256=digest)
                self.chunks.append(c)
        self.tf=[Counter(terms(c['title']+' '+c['text'])) for c in self.chunks]
        self.df=Counter(t for counts in self.tf for t in counts)
        self.avg_len=sum(sum(c.values()) for c in self.tf)/max(len(self.tf),1)

    def rank(self, query, topic, as_of='', method='bm25'):
        if not isinstance(query,str) or not query.strip() or len(query)>300:
            raise ValueError('query需为1～300字符')
        if as_of:
            datetime.strptime(as_of,'%Y-%m-%d')
        if method not in ('bm25','keyword_overlap'):
            raise ValueError('未知检索方法')
        scored=[]
        for c,counts in zip(self.chunks,self.tf):
            if c['topic']!=topic or (as_of and c['published_at']>as_of):
                continue
            score=0.0
            length=sum(counts.values())
            for t in set(terms(query)):
                freq=counts[t]
                if freq:
                    if method=='keyword_overlap':
                        score+=1
                    else:
                        idf=math.log(1+(len(self.chunks)-self.df[t]+.5)/(self.df[t]+.5))
                        score+=idf*freq*2.2/(freq+1.2*(.25+.75*length/max(self.avg_len,1)))
            if score>0:
                scored.append((score,c))
        scored.sort(key=lambda x:(-x[0],x[1]['chunk_id']))
        # Avoid returning several overlapping chunks from the same publisher document.
        hits=[]
        used=set()
        for score,c in scored:
            if c['doc_id'] in used:
                continue
            used.add(c['doc_id'])
            hits.append({**c,'score':round(score,5)})
        return hits

    def retrieve(self, query, topic, top_k=3, as_of=''):
        if not isinstance(top_k,int) or isinstance(top_k,bool) or not 1<=top_k<=5:
            raise ValueError('top_k需为1～5')
        hits=self.rank(query,topic,as_of=as_of)[:top_k]
        return {'query':query,'hits':hits,'retriever':'BM25+Chinese bigrams',
                'as_of':as_of,'corpus_sha256':self.corpus_sha256,
                'note':'材料为人工核验的公开资料摘要，不是原文逐字引述；检索分数不代表真实性。'}

    def manifest(self):
        return {'corpus_sha256':self.corpus_sha256,'documents':len(self.documents),'chunks':len(self.chunks),
                'built_at':datetime.now(timezone.utc).isoformat(),'method':'BM25,160字符分块/32字符重叠/精确去重/doc去重/事件和日期过滤',
                'sources':list(self.documents.values())}
