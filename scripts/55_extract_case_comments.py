"""Extract selected real cases once; never invent platform comment identifiers."""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,date
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from psyagent.config import PROJECT_ROOT,DataConfig

def extract(raw,out,topics):
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'manifest.json'
    if manifest.exists(): raise ValueError('existing extraction must not be overwritten')
    files=sorted(raw.glob('data*.xlsx'))
    if not files: raise FileNotFoundError(raw)
    handles={t:(out/(hashlib.sha256(t.encode()).hexdigest()[:12]+'.jsonl')).open('w',encoding='utf-8') for t in topics}
    counts={t:0 for t in topics}; sources=[]; start=time.monotonic()
    try:
        for path in files:
            book=pd.ExcelFile(path,engine='calamine')
            scanned=0
            for sheet in book.sheet_names:
                frame=book.parse(sheet,dtype=object).where(lambda x:x.notna(),None)
                rows=frame.itertuples(index=False,name=None)
                header=list(frame.columns)
                if not header: continue
                idx={str(v):i for i,v in enumerate(header)}
                required=['归属话题','评论文本','情感分数','评论时间','微博id','评论点赞数','评论者ip属地']
                if any(k not in idx for k in required): raise ValueError('missing columns '+path.name)
                for line,row in enumerate(rows,2):
                    scanned+=1
                    topic=str(row[idx['归属话题']])
                    if topic not in handles: continue
                    def get(k):
                        v=row[idx[k]]
                        return v.isoformat() if isinstance(v,(date,datetime)) else v
                    text=str(get('评论文本') or '').strip()
                    record={'id':hashlib.sha256(f'{path.name}|{sheet}|{line}'.encode()).hexdigest(),
                        'topic':topic,'text':text,'score':get('情感分数'),'date':str(get('评论时间') or ''),
                        'post_id':str(get('微博id') or ''),'likes':get('评论点赞数'),'province':str(get('评论者ip属地') or ''),
                        'source_file':path.name,'source_sheet':sheet,'source_row':line,
                        'id_kind':'local_source_row_sha256_not_platform_comment_id'}
                    handles[topic].write(json.dumps(record,ensure_ascii=False,default=str)+'\n');counts[topic]+=1
            book.close()
            sources.append({'file':path.name,'bytes':path.stat().st_size,'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'rows':scanned})
            print(json.dumps({'file':path.name,'scanned':scanned,'selected':counts},ensure_ascii=False),flush=True)
    finally:
        for f in handles.values(): f.close()
    value={'topics':{t:{'path':handles[t].name,'rows':counts[t]} for t in topics},'sources':sources,
        'elapsed_seconds':round(time.monotonic()-start,2),'origin':'existing historical workbooks; not newly crawled',
        'sentiment_origin':'existing 情感分数; not independently human-labelled'}
    manifest.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    if any(v==0 for v in counts.values()): raise ValueError('selected case absent from original data')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,default=DataConfig.raw_dir())
    p.add_argument('--out',type=Path,default=PROJECT_ROOT/'runs/report_v3/comments_fast')
    p.add_argument('--topics',nargs='+',default=['日本核污染水排海正式开始','自证未偷拍仍遭曝光涉事女子已道歉'])
    a=p.parse_args();extract(a.raw,a.out,a.topics)
