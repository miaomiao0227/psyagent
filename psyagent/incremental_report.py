"""Bounded genuine capture snapshots; never invent sentiment scores."""
import hashlib,json
from pathlib import Path
from sqlalchemy import func, select
from .storage import Comment,digest
from .opinion_analysis import analyze,redact,save_analysis_value

from .sentiment import METHOD, classify

CAPTURE_SOURCES = {"live_capture": "weibo", "douyin": "douyin", "kuaishou": "kuaishou"}

def comment_source_filters(source):
    platform = CAPTURE_SOURCES[source]
    origin = "live_weibo_keyword_capture" if platform == "weibo" else "video_comment_import"
    filters = [Comment.details["origin"].as_string() == origin,
               func.coalesce(Comment.details["event_scope_review"]["status"].as_string(), "") != "excluded"]
    if platform != "weibo":
        filters.append(Comment.details["platform"].as_string() == platform)
    return filters

def capture_comments(store,topic,*,source_batch=None,max_rows=5000,source='live_capture'):
    filters=[Comment.event_id==digest(topic), *comment_source_filters(source)]
    if source_batch is not None:filters.append(Comment.details['source_batch'].as_string()==source_batch)
    with store.Session() as session:
        records=list(session.scalars(select(Comment).where(*filters).order_by(Comment.id).limit(max_rows+1)))
        if len(records)>max_rows:raise ValueError('capture exceeds configured batch bound; choose source_batch, no silent sampling')
        rows=[{**r.details,'id':r.id,'topic':topic,'text':redact(r.text)} for r in records]
    if not rows:raise ValueError('no captured comments for this event/batch')
    return rows

def prepare_capture(topic,store,out,source_batch=None,source='live_capture'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=capture_comments(store,topic,source_batch=source_batch,source=source)
    snapshot=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
    (out/'comments_snapshot.jsonl').write_text(snapshot,encoding='utf-8')
    labels={row['id']: classify(row['text']) for row in rows}
    value=analyze(rows,allow_unlabelled=True,sentiment_labels=labels,sentiment_method=METHOD)
    platform=CAPTURE_SOURCES[source]
    value['scope']=f'{platform} 增量评论样本，仅代表当前来源；待判评论不进入情感分母'
    value['data_source']={'kind':'live_capture','platform':platform,'batches':sorted({r['source_batch'] for r in rows}),'rows':len(rows),'snapshot_sha256':hashlib.sha256(snapshot.encode()).hexdigest()}
    save_analysis_value(value,out)
    return value




