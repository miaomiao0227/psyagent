"""Loopback-only demo API. Browser endpoints never trigger paid APIs.

Jobs and append-only human reviews persist on disk. LangGraph checkpoints resume
interrupted jobs. SSE follows persisted traces and supports Last-Event-ID.
"""
from __future__ import annotations
import asyncio
import json
import threading
import uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from .config import PROJECT_ROOT
from .evidence_workbench import run_case, dump, load, EvidenceRetriever

ROOT=PROJECT_ROOT/'runs/workbench/jobs'
ROOT.mkdir(parents=True,exist_ok=True)
app=FastAPI(title='PsyAgent Evidence Workbench',version='1.0')
lock=threading.Lock()


class JobInput(BaseModel):
    topic:str=Field(min_length=1,max_length=150)
    rerank:bool=False


class ReviewInput(BaseModel):
    decision:str=Field(pattern='^(approved|needs_revision)$')
    comment:str=Field(min_length=1,max_length=2000)


def directory(job_id):
    try: uuid.UUID(job_id)
    except ValueError: raise HTTPException(404,'unknown job')
    path=ROOT/job_id
    if not path.is_dir(): raise HTTPException(404,'unknown job')
    return path


def worker(path,topic,resume=False,rerank=False):
    with lock:
        try:
            dump(path/'job.json',{'topic':topic,'status':'running','mode':'offline_evidence_pipeline','rerank':rerank})
            result=run_case(topic,path,resume=resume,retriever=EvidenceRetriever(reranker=rerank))
            dump(path/'job.json',{'topic':topic,'status':result['status'],'mode':result['mode'],'rerank':rerank})
        except Exception as exc:
            dump(path/'job.json',{'topic':topic,'status':'failed','error_type':type(exc).__name__,'message':str(exc)})


@app.get('/')
def home(): return FileResponse(PROJECT_ROOT/'web/workbench.html')


@app.get('/api/topics')
def topics():
    from .data import MeasurementView
    return {'topics':MeasurementView().topics()}


@app.post('/api/jobs',status_code=202)
def create_job(body:JobInput):
    from .data import MeasurementView
    if not MeasurementView().has_topic(body.topic): raise HTTPException(422,'topic not in dataset')
    job_id=str(uuid.uuid4()); path=ROOT/job_id; path.mkdir()
    dump(path/'job.json',{'topic':body.topic,'status':'queued'})
    threading.Thread(target=worker,args=(path,body.topic,False,body.rerank),daemon=True).start()
    return {'id':job_id,'events':f'/api/jobs/{job_id}/events'}


@app.get('/api/jobs/{job_id}')
def get_job(job_id:str):
    path=directory(job_id)
    return load(path/'job.json')


@app.get('/api/jobs/{job_id}/report')
def report(job_id:str):
    path=directory(job_id)/'index.html'
    if not path.exists(): raise HTTPException(409,'report not ready')
    return FileResponse(path)


@app.post('/api/jobs/{job_id}/resume',status_code=202)
def resume(job_id:str):
    path=directory(job_id); job=load(path/'job.json')
    if job['status'] not in ('failed','interrupted'): raise HTTPException(409,'only interrupted/failed jobs can resume')
    if not (path/'checkpoint.sqlite').exists(): raise HTTPException(409,'no checkpoint')
    dump(path/'job.json',{**job,'status':'queued'})
    threading.Thread(target=worker,args=(path,job['topic'],True,job.get('rerank',False)),daemon=True).start()
    return {'id':job_id,'status':'queued'}


@app.post('/api/jobs/{job_id}/review')
def review(job_id:str,body:ReviewInput):
    path=directory(job_id)
    result_path=path/'result.json'
    if not result_path.exists(): raise HTTPException(409,'report not ready')
    result=json.loads(result_path.read_text(encoding='utf-8'))
    if body.decision=='approved' and not result['validation']['passed']:
        raise HTTPException(409,'failed deterministic checks cannot be approved')
    import hashlib,time
    entry={**body.model_dump(),'at':time.time(),'result_sha256':hashlib.sha256(result_path.read_bytes()).hexdigest()}
    with (path/'reviews.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(entry,ensure_ascii=False)+'\n')
    return entry


@app.get('/api/jobs/{job_id}/events')
async def events(job_id:str,request:Request):
    path=directory(job_id)
    try: offset=max(0,int(request.headers.get('last-event-id','-1'))+1)
    except ValueError: offset=0
    async def stream():
        nonlocal offset
        while not await request.is_disconnected():
            trace=path/'trace.jsonl'
            text=trace.read_text(encoding='utf-8') if trace.exists() else ''
            lines=text.splitlines()
            if text and not text.endswith('\n'): lines=lines[:-1]
            # A managed-volume fallback may expose a partial last line; never emit invalid JSON.
            valid=[]
            for line in lines:
                try: json.loads(line)
                except json.JSONDecodeError: break
                valid.append(line)
            lines=valid
            for i in range(offset,len(lines)):
                yield f'id: {i}\nevent: progress\ndata: {lines[i]}\n\n'
            offset=len(lines)
            job=load(path/'job.json')
            if job['status'] not in ('queued','running'):
                yield 'event: done\ndata: '+json.dumps(job,ensure_ascii=False)+'\n\n'; return
            yield ': heartbeat\n\n'
            await asyncio.sleep(.5)
    return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-cache'})


@app.on_event('startup')
def recover():
    for path in ROOT.glob('*/job.json'):
        job=json.loads(path.read_text(encoding='utf-8'))
        if job['status'] in ('queued','running'):
            dump(path,{**job,'status':'interrupted'})
