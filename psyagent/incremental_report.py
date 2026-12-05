"""Bounded genuine capture snapshots; never invent sentiment scores."""
import hashlib,json
from pathlib import Path
from sqlalchemy import select
from .storage import Comment,digest
from .opinion_analysis import analyze,redact,save_analysis_value

from .sentiment import METHOD, classify

def capture_comments(store,topic,*,source_batch=None,max_rows=5000):
    filters=[Comment.event_id==digest(topic),Comment.details['origin'].as_string()=='live_weibo_keyword_capture']
    from sqlalchemy import func
    filters.append(func.coalesce(Comment.details['event_scope_review']['status'].as_string(),'')!='excluded')
    if source_batch is not None:filters.append(Comment.details['source_batch'].as_string()==source_batch)
    with store.Session() as session:
        records=list(session.scalars(select(Comment).where(*filters).order_by(Comment.id).limit(max_rows+1)))
        if len(records)>max_rows:raise ValueError('capture exceeds configured batch bound; choose source_batch, no silent sampling')
        rows=[{**r.details,'id':r.id,'topic':topic,'text':redact(r.text)} for r in records]
    if not rows:raise ValueError('no captured comments for this event/batch')
    return rows

def prepare_capture(topic,store,out,source_batch=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=capture_comments(store,topic,source_batch=source_batch)
    snapshot=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
    (out/'comments_snapshot.jsonl').write_text(snapshot,encoding='utf-8')
    labels={row['id']: classify(row['text']) for row in rows}
    value=analyze(rows,allow_unlabelled=True,sentiment_labels=labels,sentiment_method=METHOD)
    value['scope']='微博关键词增量采集批次，仅代表本批次评论；待判评论不进入情感分母'
    value['data_source']={'kind':'live_capture','batches':sorted({r['source_batch'] for r in rows}),'rows':len(rows),'snapshot_sha256':hashlib.sha256(snapshot.encode()).hexdigest()}
    save_analysis_value(value,out)
    return value



