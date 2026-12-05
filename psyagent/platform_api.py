"""Incremental business API. Import/crawl -> DB snapshot -> existing graph -> review.

Browser uses paid LLM only when explicitly selected. Production DB is explicit;
no silent fallback. Existing workbench and scripts remain available independently.
"""
from __future__ import annotations
import asyncio
import copy
import json
import threading
import uuid
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,StreamingResponse,HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from sqlalchemy import select
from .config import PROJECT_ROOT
from .storage import Store,Event,Job,Report,Review,now,digest,payload_hash
from .evidence_workbench import run_case,EvidenceRetriever,dump
from .platform_reporting import render_report


class EventInput(BaseModel):
    topic:str=Field(min_length=2,max_length=255)


class AnalyzeInput(BaseModel):
    topic:str=Field(min_length=1,max_length=255)
    rerank:bool=False
    use_llm:bool=False
    comment_source:str=Field(default='prepared',pattern='^(prepared|live_capture)$')


class CrawlInput(BaseModel):
    topic:str=Field(min_length=1,max_length=255)
    url:str=Field(min_length=1,max_length=2000)

class WeiboInput(BaseModel):
    topic:str=Field(min_length=1,max_length=255)
    keyword:str=Field(min_length=1,max_length=100)
    pages:int=Field(default=2,ge=1,le=50)
    comments_per_post:int=Field(default=20,ge=1,le=100)
    start_date:str
    end_date:str
    event_anchor:str=Field(min_length=1,max_length=100)
    exclude_term:str=Field(default='',max_length=100)


class ImportInput(BaseModel):
    filename:str=Field(min_length=1,max_length=255)
    content:str=Field(min_length=1,max_length=5*1024*1024)


class ReviewInput(BaseModel):
    reviewer:str=Field(min_length=1,max_length=120)
    decision:str=Field(pattern='^(approved|needs_revision)$')
    comment:str=Field(min_length=1,max_length=2000)
    expected_sha256:str=Field(min_length=64,max_length=64)
    semantic_acknowledged:bool=False


def parse_import(filename,content):
    if filename.lower().endswith('.jsonl'):
        rows=[json.loads(line) for line in content.splitlines() if line.strip()]
    elif filename.lower().endswith('.json'):
        data=json.loads(content)
        rows=data['documents'] if isinstance(data,dict) and 'documents' in data else data
    else: raise ValueError('currently accepts document JSON or JSONL; no invented spreadsheet mapping')
    if not isinstance(rows,list) or not rows or any(not isinstance(row,dict) for row in rows):
        raise ValueError('expected a nonempty document list')
    return rows


def create_app(store=None,state_root=None):
    state_root=Path(state_root or PROJECT_ROOT/'runs/platform')
    @asynccontextmanager
    async def lifespan(app):
        app.state.store=store or Store()
        app.state.store.initialize()
        app.state.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='psy-research')
        app.state.cancels={}
        app.state.futures={}
        app.state.weibo_process=None
        state_root.mkdir(parents=True,exist_ok=True)
        with app.state.store.Session.begin() as s:
            for job in s.scalars(select(Job).where(Job.state.in_(['queued','running']))): job.state='interrupted'
        yield
        app.state.pool.shutdown(wait=True,cancel_futures=True)
    app=FastAPI(title='PsyAgent 舆情研判平台',version='2.0',lifespan=lifespan)
    dist=PROJECT_ROOT/'webapp/dist'
    if (dist/'assets').is_dir(): app.mount('/assets',StaticFiles(directory=dist/'assets'),name='assets')

    def db(): return app.state.store
    def latest(s,job_id):
        report=s.scalar(select(Report).where(Report.job_id==job_id).order_by(Report.version.desc()))
        if report is None: raise HTTPException(409,'report not ready')
        return report
    def html_for(row):
        if 'analysis' in row.payload:
            from .opinion_report import render
            return render(row.payload,state_root/'jobs'/row.job_id/'graph/wordcloud.png',row.state,row.version)
        return render_report(row.payload,row.state,row.version)
    def get_job(job_id):
        with db().Session() as s:
            job=s.get(Job,str(job_id))
            if job is None: raise HTTPException(404,'unknown job')
            return job
    def job_info(job):
        with db().Session() as s:
            ev=s.get(Event,job.event_id)
            return {'id':job.id,'topic':ev.topic,'state':job.state,'mode':job.mode,'created_at':job.created_at,
                'corpus_sha256':job.corpus_sha256,'error':job.error}

    @app.get('/')
    def home():
        if (dist/'index.html').exists(): return FileResponse(dist/'index.html')
        return HTMLResponse('<h1>Frontend build required</h1><p>Run npm ci and npm run build in webapp.</p>',status_code=503)

    @app.get('/api/health')
    def health():
        return {'status':'ok','database':db().engine.dialect.name,'paid_api_enabled_in_browser':True,'paid_api_default':False}

    @app.get('/api/overview')
    def overview(): return db().overview()

    @app.post('/api/events')
    def register_event(body:EventInput):
        topic=body.topic.strip()
        if len(topic)<2 or topic.isdecimal():raise HTTPException(422,'a descriptive event name is required')
        eid=digest(topic)
        with db().Session.begin() as session:
            exists=session.get(Event,eid)
            if exists is not None:return {'id':eid,'topic':exists.topic,'created':False}
            session.add(Event(id=eid,topic=topic,facts={'n_comments':0,'data_origin':'incremental_registration'}))
        return {'id':eid,'topic':topic,'created':True,'state':'awaiting_capture'}

    @app.get('/api/events')
    def events(): return {'events':db().events()}

    @app.get('/api/evidence')
    def evidence(topic:str):
        rows=db().documents(topic)
        return {'documents':rows,'count':len(rows)}

    @app.post('/api/import/documents')
    def ingest(body:ImportInput):
        try: return db().ingest(parse_import(body.filename,body.content))
        except (ValueError,json.JSONDecodeError) as exc:
            db().record_failure('file_import',exc)
            raise HTTPException(422,str(exc)) from exc

    @app.post('/api/collect')
    def collect(body:CrawlInput):
        from .crawler import collect as crawl
        with db().Session() as s:
            if s.get(Event,digest(body.topic)) is None: raise HTTPException(422,'unknown dataset topic')
        try:
            doc=crawl(body.url,body.topic)
            metrics=db().ingest([doc],kind='web_collect')
            return {'metrics':metrics,'source':doc['url'],'characters':len(doc['content']),'title':doc['title']}
        except (ValueError,OSError,RuntimeError) as exc:
            db().record_failure('web_collect',exc)
            raise HTTPException(422,type(exc).__name__+': collection did not complete; no substitute evidence inserted') from exc

    @app.post('/api/collect/weibo',status_code=202)
    def collect_weibo(body:WeiboInput):
        from .event_scope import EventScope
        try:
            EventScope(body.start_date,body.end_date,[body.event_anchor],[body.exclude_term])
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        if body.topic not in {e['topic'] for e in db().events()}:raise HTTPException(422,'unknown or quarantined event')
        process=app.state.weibo_process
        if process and process.poll() is None:raise HTTPException(409,'another keyword collection is active')
        collector=PROJECT_ROOT/'.venv-crawler/Scripts/python.exe'
        if not collector.exists():raise HTTPException(409,'collector environment not installed on this host')
        import socket
        with socket.socket() as probe:
            probe.settimeout(.2)
            if probe.connect_ex(('127.0.0.1',9237))==0:raise HTTPException(409,'collector login window already active; finish it first')
        identity=str(uuid.uuid4());directory=PROJECT_ROOT/'runs/weibo_capture'/identity;directory.mkdir(parents=True)
        args=[sys.executable,str(PROJECT_ROOT/'scripts/58_collect_weibo.py'),'--keyword',body.keyword,'--topic',body.topic,
            '--pages',str(body.pages),'--comments-per-post',str(body.comments_per_post),'--out',str(directory),'--start-date',body.start_date,'--end-date',body.end_date,
            '--event-anchor',body.event_anchor]
        if body.exclude_term.strip(): args.extend(['--exclude-term',body.exclude_term])
        # Keep helper hidden; the isolated QR-login browser itself remains visible.
        with (directory/'worker.log').open('w',encoding='utf-8') as log:
            app.state.weibo_process=subprocess.Popen(args,cwd=PROJECT_ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        return {'id':identity,'state':'awaiting_login','message':'请在独立浏览器窗口扫码；每50页停止并保存会话检查点。'}

    @app.get('/api/collect/weibo/{capture_id}')
    def capture_status(capture_id:uuid.UUID):
        directory=PROJECT_ROOT/'runs/weibo_capture'/str(capture_id)
        if not directory.is_dir():raise HTTPException(404,'unknown capture')
        for name in ['status.json','checkpoint.json']:
            path=directory/name
            if path.exists():
                try:return json.loads(path.read_text(encoding='utf-8'))
                except json.JSONDecodeError:return {'state':'updating'}
        return {'state':'starting'}

    def execute(job_id,topic,rerank,resume=False,use_llm=False,comment_source='prepared'):
        cancel=app.state.cancels[job_id]
        with db().Session.begin() as s:
            job=s.get(Job,job_id)
            if cancel.is_set() or job.state=='cancelled': return
            job.state='running'
        directory=state_root/'jobs'/job_id
        try:
            from .opinion_case import analysis_dir,run_opinion_case
            if comment_source=='live_capture' or (analysis_dir(topic)/'analysis.json').exists():
                if resume: raise ValueError('comment research requires a new version; old tool graph resume remains available separately')
                from .opinion_workflow import Session
                session=Session(directory/'graph/api',max_calls=4,max_total_tokens=50000) if use_llm else None
                result=run_opinion_case(topic,directory/'graph',db(),session,cancelled=cancel.is_set,comment_source=comment_source)
                if cancel.is_set(): raise InterruptedError('cancelled')
                with db().Session.begin() as s:
                    s.add(Report(id=str(uuid.uuid4()),job_id=job_id,version=1,state='draft',payload=result,sha256=payload_hash(result),created_at=now()))
                    job=s.get(Job,job_id);job.state='awaiting_review';job.corpus_sha256=result['corpus_sha256']
                return
            corpus=directory/'evidence_snapshot.json'
            if not resume:
                dump(directory/'request.json',{'topic':topic,'rerank':rerank})
                info=db().export_corpus(topic,corpus)
                with db().Session.begin() as s: s.get(Job,job_id).corpus_sha256=info['corpus_sha256']
            retriever=EvidenceRetriever(corpus=corpus,reranker=rerank)
            result=run_case(topic,directory/'graph',retriever=retriever,resume=resume,cancelled=cancel.is_set)
            if cancel.is_set(): raise InterruptedError('cancelled')
            with db().Session.begin() as s:
                s.add(Report(id=str(uuid.uuid4()),job_id=job_id,version=1,state='draft',payload=result,
                    sha256=payload_hash(result),created_at=now()))
                s.get(Job,job_id).state='awaiting_review'
        except Exception as exc:
            with db().Session.begin() as s:
                job=s.get(Job,job_id); job.state='cancelled' if cancel.is_set() else 'failed'
                job.error=type(exc).__name__+': '+str(exc)[:500]

    @app.post('/api/jobs',status_code=202)
    def analyze(body:AnalyzeInput):
        if body.topic.strip().isdecimal(): raise HTTPException(422,'numeric-only topic is quarantined pending source verification')
        from .opinion_case import analysis_dir
        prepared=(analysis_dir(body.topic)/'analysis.json').exists()
        if body.comment_source=='live_capture':
            from .incremental_report import capture_comments
            try:capture_comments(db(),body.topic)
            except ValueError as exc:raise HTTPException(422,str(exc))
            prepared=True
        if body.use_llm and not prepared: raise HTTPException(422,'real report mode requires prepared comment evidence')
        with db().Session.begin() as s:
            event=s.get(Event,digest(body.topic))
            if event is None: raise HTTPException(422,'unknown dataset topic')
            if not db().documents(body.topic): raise HTTPException(422,'import evidence for the selected topic first')
            job_id=str(uuid.uuid4())
            mode='real_llm_opinion_report' if body.use_llm else 'incremental_descriptive_analytics' if body.comment_source=='live_capture' else 'local_descriptive_analytics' if prepared else 'offline_evidence_pipeline'
            s.add(Job(id=job_id,event_id=event.id,state='queued',mode=mode,created_at=now()))
        app.state.cancels[job_id]=threading.Event()
        app.state.futures[job_id]=app.state.pool.submit(execute,job_id,body.topic,body.rerank,False,body.use_llm,body.comment_source)
        return {'id':job_id,'events_url':f'/api/jobs/{job_id}/events'}

    @app.get('/api/jobs')
    def jobs():
        with db().Session() as s:
            rows=list(s.scalars(select(Job).order_by(Job.created_at.desc()).limit(50)))
        return {'jobs':[job_info(job) for job in rows]}

    @app.get('/api/jobs/{job_id}')
    def job(job_id:uuid.UUID): return job_info(get_job(job_id))

    @app.post('/api/jobs/{job_id}/cancel')
    def cancel(job_id:uuid.UUID):
        identity=str(job_id); get_job(identity)
        with db().Session.begin() as s:
            row=s.get(Job,identity)
            if row.state not in ('running','queued'): raise HTTPException(409,'job is not active')
            app.state.cancels.setdefault(identity,threading.Event()).set(); row.state='cancelled'
        if identity in app.state.futures: app.state.futures[identity].cancel()
        return {'state':'cancelled','stop_boundary':'next graph node; in-flight tools finish within their timeouts'}

    @app.post('/api/jobs/{job_id}/resume',status_code=202)
    def resume(job_id:uuid.UUID):
        identity=str(job_id); row=get_job(identity)
        if row.state not in ('failed','interrupted','cancelled'): raise HTTPException(409,'job cannot resume')
        directory=state_root/'jobs'/identity
        if not (directory/'graph/checkpoint.sqlite').exists(): raise HTTPException(409,'no graph checkpoint')
        request_path=directory/'request.json'
        if not request_path.exists(): raise HTTPException(409,'request configuration unavailable; start a new analysis')
        saved=json.loads(request_path.read_text(encoding='utf-8'))
        app.state.cancels[identity]=threading.Event()
        with db().Session.begin() as s: s.get(Job,identity).state='queued'
        app.state.futures[identity]=app.state.pool.submit(execute,identity,saved['topic'],saved['rerank'],True)
        return {'id':identity,'state':'queued'}

    @app.get('/api/jobs/{job_id}/report')
    def report(job_id:uuid.UUID):
        get_job(job_id)
        with db().Session() as s:
            row=latest(s,str(job_id))
            return {'id':row.id,'version':row.version,'state':row.state,'sha256':row.sha256,'payload':row.payload}

    @app.get('/api/jobs/{job_id}/preview',response_class=HTMLResponse)
    def preview(job_id:uuid.UUID):
        get_job(job_id)
        with db().Session() as s:
            row=latest(s,str(job_id)); return html_for(row)

    @app.get('/api/jobs/{job_id}/wordcloud')
    def wordcloud(job_id:uuid.UUID):
        get_job(job_id);path=state_root/'jobs'/str(job_id)/'graph/wordcloud.png'
        if not path.exists():raise HTTPException(404,'word cloud not available')
        return FileResponse(path,media_type='image/png')

    @app.get('/api/jobs/{job_id}/download-pdf')
    def download_pdf(job_id:uuid.UUID):
        get_job(job_id)
        with db().Session() as s:
            row=latest(s,str(job_id))
            if row.state!='published':raise HTTPException(409,'approve report before final export')
            if 'analysis' not in row.payload:raise HTTPException(409,'PDF available for comment research reports')
            from .opinion_report import export_pdf
            directory=state_root/'jobs'/str(job_id)/'graph'
            target=directory/f'published-v{row.version}.pdf'
            if not target.exists():export_pdf(row.payload,directory/'wordcloud.png',target,row.state,row.version)
            return FileResponse(target,media_type='application/pdf',filename=f'psyagent-{job_id}-v{row.version}.pdf')

    @app.get('/api/jobs/{job_id}/word-frequencies')
    def word_frequencies(job_id:uuid.UUID):
        get_job(job_id);path=state_root/'jobs'/str(job_id)/'graph/word_frequencies.csv'
        if not path.exists():raise HTTPException(404,'word frequencies not available')
        return FileResponse(path,media_type='text/csv',filename='word-frequencies.csv')

    @app.post('/api/jobs/{job_id}/review')
    def review(job_id:uuid.UUID,body:ReviewInput):
        if not body.reviewer.strip() or not body.comment.strip(): raise HTTPException(422,'reviewer and rationale required')
        with db().Session.begin() as s:
            # Lock current job so concurrent review cannot publish duplicate versions.
            job=s.scalar(select(Job).where(Job.id==str(job_id)).with_for_update())
            if job is None: raise HTTPException(404,'unknown job')
            row=latest(s,job.id)
            if row.sha256!=body.expected_sha256: raise HTTPException(409,'stale report; reload before review')
            if row.state=='published': raise HTTPException(409,'already published; create a new analysis to change it')
            semantic=row.payload.get('semantic_review') or {}
            if body.decision=='approved' and semantic.get('approved') is False and not body.semantic_acknowledged:
                raise HTTPException(409,'semantic flags require explicit human acknowledgement and resolution rationale')
            if body.decision=='approved' and not row.payload['validation']['passed']:
                raise HTTPException(409,'deterministic checks failed; cannot publish')
            s.add(Review(id=str(uuid.uuid4()),report_id=row.id,reviewer=body.reviewer,decision=body.decision,
                comment=body.comment,report_sha256=row.sha256,created_at=now()))
            if body.decision=='needs_revision':
                job.state='needs_revision'; return {'state':'needs_revision'}
            payload=copy.deepcopy(row.payload); payload['publication']={'reviewer':body.reviewer,'comment':body.comment,
                'approved_at':now(),'parent_sha256':row.sha256,'semantic_flags_acknowledged':body.semantic_acknowledged}
            published=Report(id=str(uuid.uuid4()),job_id=job.id,version=row.version+1,state='published',payload=payload,
                sha256=payload_hash(payload),created_at=now())
            s.add(published); job.state='published'
            return {'state':'published','report_id':published.id,'version':published.version,'url':'/api/published/'+published.id}

    @app.get('/api/published/{report_id}',response_class=HTMLResponse)
    def published(report_id:uuid.UUID):
        with db().Session() as s:
            row=s.get(Report,str(report_id))
            if row is None or row.state!='published': raise HTTPException(404,'published report not found')
            return html_for(row)

    @app.get('/api/jobs/{job_id}/download')
    def download(job_id:uuid.UUID):
        get_job(job_id)
        with db().Session() as s:
            row=latest(s,str(job_id))
            if row.state!='published': raise HTTPException(409,'approve report before final export')
            return HTMLResponse(html_for(row),headers={'Content-Disposition':f'attachment; filename="psyagent-{job_id}-v{row.version}.html"'})

    @app.get('/api/jobs/{job_id}/events')
    async def progress(job_id:uuid.UUID,request:Request):
        get_job(job_id); trace=state_root/'jobs'/str(job_id)/'graph/trace.jsonl'
        try: offset=max(0,int(request.headers.get('last-event-id','-1'))+1)
        except ValueError: offset=0
        async def stream():
            nonlocal offset
            while not await request.is_disconnected():
                text=trace.read_text(encoding='utf-8') if trace.exists() else ''
                lines=text.splitlines()
                if text and not text.endswith('\n'): lines=lines[:-1]
                for i in range(offset,len(lines)):
                    try: json.loads(lines[i])
                    except json.JSONDecodeError: break
                    yield f'id: {i}\nevent: progress\ndata: {lines[i]}\n\n'; offset=i+1
                info=job_info(get_job(job_id))
                if info['state'] not in ('queued','running'):
                    yield 'event: done\ndata: '+json.dumps(info,ensure_ascii=False)+'\n\n'; return
                yield ': heartbeat\n\n'; await asyncio.sleep(.4)
        return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-cache'})

    @app.get('/api/evaluation')
    def evaluation():
        current=PROJECT_ROOT/'results/four_retrieval_clean_v3/metrics.json'
        if current.exists():
            value=json.loads(current.read_text(encoding='utf-8'));grouped={}
            for metric in value['metrics']:grouped.setdefault(metric['setting'],[]).append(metric)
            return {'parameters':{'k':value['k'],'seed':value['seed']},'results_by_setting':grouped,
                'source_review_sha256':'human_review_20261017_01 + cleaning_manifest.json','scope':value['scope']}
        path=PROJECT_ROOT/'results/human_review_20261017_01/summary.json'
        if not path.exists(): return {'status':'not_run','results_by_setting':{}}
        return json.loads(path.read_text(encoding='utf-8'))
    @app.get('/research-validation',response_class=HTMLResponse)
    def research_validation_page():
        path=PROJECT_ROOT/'HR_DEMO/13_多Agent_Harness与微调/index.html'
        if not path.exists(): raise HTTPException(404,'validation demo not packaged')
        return HTMLResponse(path.read_text(encoding='utf-8'))

    @app.get('/api/research-validation')
    def research_validation_metrics():
        path=PROJECT_ROOT/'HR_DEMO/13_多Agent_Harness与微调/summary.json'
        if not path.exists(): raise HTTPException(404,'validation metrics not packaged')
        return json.loads(path.read_text(encoding='utf-8'))

    @app.get('/research-validation-assets/{name}')
    def validation_asset(name:str):
        allowed={'summary.json','report_details.json','reliability_verification.json','concentrated_gpu_results.json'}
        if name not in allowed: raise HTTPException(404,'unknown validation artifact')
        file=PROJECT_ROOT/'HR_DEMO/13_多Agent_Harness与微调'/name
        if not file.exists(): raise HTTPException(404,'artifact missing')
        return FileResponse(file)

    def has_capture(topic):
        from sqlalchemy import func
        from .storage import Comment
        with db().Session() as session:
            return bool(session.scalar(select(func.count()).select_from(Comment).where(Comment.event_id==digest(topic),Comment.details['origin'].as_string()=='live_weibo_keyword_capture')))

    @app.get('/api/report-options')
    def report_options():
        from .opinion_case import analysis_dir
        from .storage import Comment
        from sqlalchemy import func
        with db().Session() as session:
            counts=dict(session.execute(select(Comment.event_id,func.count()).where(Comment.details['origin'].as_string()=='live_weibo_keyword_capture').group_by(Comment.event_id)).all())
        rows=[]
        for event in db().events():
            path=analysis_dir(event['topic'])/'analysis.json'
            if path.exists() or event['id'] in counts:
                n=json.loads(path.read_text(encoding='utf-8'))['n_comments'] if path.exists() else counts[event['id']]
                rows.append({'topic':event['topic'],'n_comments':n,'has_prepared':path.exists(),
                    'has_evidence':bool(db().documents(event['topic'])),'has_capture':bool(counts.get(event['id']))})
        return {'events':rows,'modes':['local_descriptive_analytics','real_llm_opinion_report']}

    @app.get('/api/jobs/{job_id}/preview-pdf')
    def preview_pdf(job_id:uuid.UUID):
        get_job(job_id)
        with db().Session() as session:
            row=latest(session,str(job_id))
            if 'analysis' not in row.payload:raise HTTPException(409,'full comment report required')
            from .opinion_report import export_pdf
            directory=state_root/'jobs'/str(job_id)/'graph'
            path=directory/f'preview-v{row.version}.pdf'
            if not path.exists():
                temp=directory/f'preview-{uuid.uuid4()}.pdf'
                try:
                    export_pdf(row.payload,directory/'wordcloud.png',temp,row.state,row.version)
                    temp.replace(path)
                finally:
                    if temp.exists():temp.unlink()
            return FileResponse(path,media_type='application/pdf',filename=f'psyagent-draft-{job_id}.pdf')

    return app


app=create_app()


