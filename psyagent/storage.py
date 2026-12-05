"""Transactional business store, with explicit MySQL/SQLite selection.

SQLite is only an explicitly selected local/test backend; MySQL errors never
silently fall back. Original data views and frozen evaluation files are untouched.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import uuid
from datetime import datetime,timezone
from pathlib import Path
from sqlalchemy import (create_engine,Column,String,Text,Integer,JSON,ForeignKey,
                        UniqueConstraint,select,func,delete,event)
from sqlalchemy.orm import declarative_base,sessionmaker
from sqlalchemy.engine import URL
from .config import PROJECT_ROOT,_load_dotenv

Base=declarative_base()
def now(): return datetime.now(timezone.utc).isoformat()
def digest(value): return hashlib.sha256(value.encode('utf-8')).hexdigest()
def payload_hash(value): return digest(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False))


class Event(Base):
    __tablename__='psy_events'
    id=Column(String(64),primary_key=True)
    topic=Column(String(255),nullable=False,unique=True)
    facts=Column(JSON,nullable=False)


class Document(Base):
    __tablename__='psy_documents'
    id=Column(String(64),primary_key=True)
    event_id=Column(String(64),ForeignKey('psy_events.id'),nullable=False,index=True)
    title=Column(String(512),nullable=False)
    source=Column(Text,nullable=False)
    source_key=Column(String(64),nullable=False,unique=True)
    content=Column(Text,nullable=False)
    content_sha256=Column(String(64),nullable=False,index=True)
    published_at=Column(String(10),nullable=True)
    captured_at=Column(String(40),nullable=False)
    details=Column(JSON,nullable=False)


class DocumentVersion(Base):
    __tablename__='psy_document_versions'
    id=Column(String(64),primary_key=True)
    document_id=Column(String(64),ForeignKey('psy_documents.id'),nullable=False,index=True)
    content=Column(Text,nullable=False)
    content_sha256=Column(String(64),nullable=False)
    captured_at=Column(String(40),nullable=False)
    details=Column(JSON,nullable=False)


class Chunk(Base):
    __tablename__='psy_chunks'
    id=Column(String(100),primary_key=True)
    document_id=Column(String(64),ForeignKey('psy_documents.id'),nullable=False,index=True)
    event_id=Column(String(64),ForeignKey('psy_events.id'),nullable=False,index=True)
    text=Column(Text,nullable=False)
    offset=Column(Integer,nullable=False)


class Operation(Base):
    __tablename__='psy_operations'
    id=Column(String(36),primary_key=True)
    kind=Column(String(32),nullable=False)
    state=Column(String(32),nullable=False)
    metrics=Column(JSON,nullable=False)
    created_at=Column(String(40),nullable=False)


class Job(Base):
    __tablename__='psy_jobs'
    id=Column(String(36),primary_key=True)
    event_id=Column(String(64),ForeignKey('psy_events.id'),nullable=False)
    state=Column(String(32),nullable=False)
    mode=Column(String(48),nullable=False)
    corpus_sha256=Column(String(64),nullable=True)
    created_at=Column(String(40),nullable=False)
    error=Column(Text,nullable=True)


class Report(Base):
    __tablename__='psy_reports'
    __table_args__=(UniqueConstraint('job_id','version'),)
    id=Column(String(36),primary_key=True)
    job_id=Column(String(36),ForeignKey('psy_jobs.id'),nullable=False,index=True)
    version=Column(Integer,nullable=False)
    state=Column(String(32),nullable=False)
    payload=Column(JSON,nullable=False)
    sha256=Column(String(64),nullable=False)
    created_at=Column(String(40),nullable=False)


class Review(Base):
    __tablename__='psy_reviews'
    id=Column(String(36),primary_key=True)
    report_id=Column(String(36),ForeignKey('psy_reports.id'),nullable=False)
    reviewer=Column(String(120),nullable=False)
    decision=Column(String(32),nullable=False)
    comment=Column(Text,nullable=False)
    report_sha256=Column(String(64),nullable=False)
    created_at=Column(String(40),nullable=False)


class Comment(Base):
    __tablename__='psy_comments'
    id=Column(String(64),primary_key=True)
    event_id=Column(String(64),ForeignKey('psy_events.id'),nullable=False,index=True)
    text=Column(Text,nullable=False)
    details=Column(JSON,nullable=False)


def configured_url():
    _load_dotenv(PROJECT_ROOT/'.env.database')
    if os.environ.get('PSYAGENT_DATABASE_URL'): return os.environ['PSYAGENT_DATABASE_URL']
    required=('DB_HOST','DB_PORT','DB_NAME','DB_USER','DB_PASSWORD')
    missing=[k for k in required if k not in os.environ or (k!='DB_PASSWORD' and not os.environ[k])]
    if missing: raise RuntimeError('Database configuration missing: '+', '.join(missing)+'. Fill .env.database locally.')
    return URL.create('mysql+pymysql',username=os.environ['DB_USER'],password=os.environ['DB_PASSWORD'],
        host=os.environ['DB_HOST'],port=int(os.environ['DB_PORT']),database=os.environ['DB_NAME'],query={'charset':'utf8mb4'})


class Store:
    def __init__(self,url=None):
        url=configured_url() if url is None else url
        options={'connect_args':{'check_same_thread':False,'timeout':30}} if str(url).startswith('sqlite') else {'pool_pre_ping':True,'connect_args':{'connect_timeout':10}}
        self.engine=create_engine(url,**options)
        if self.engine.dialect.name=='sqlite':
            @event.listens_for(self.engine,'connect')
            def foreign_keys(conn,_): conn.execute('PRAGMA foreign_keys=ON')
        self.Session=sessionmaker(bind=self.engine,expire_on_commit=False)

    def initialize(self): Base.metadata.create_all(self.engine)

    def seed_events(self,view):
        inserted=0
        with self.Session.begin() as s:
            known=set(s.scalars(select(Event.id)))
            for topic in view.topics():
                eid=digest(topic)
                if eid in known: continue
                ev=view.get_event(topic)
                facts={k:v for k,v in ev.facts.items() if isinstance(v,(int,float)) and math.isfinite(v)}
                s.add(Event(id=eid,topic=topic,facts={'n_comments':ev.n_comments,'metrics':facts,'t_start':ev.t_start,'t_end':ev.t_end}))
                inserted+=1
        return {'events_inserted':inserted}

    def events(self):
        with self.Session() as s:
            return [{'id':e.id,'topic':e.topic,'n_comments':e.facts['n_comments']} for e in s.scalars(select(Event).order_by(Event.topic)) if not e.topic.strip().isdecimal()]

    def repair_event_facts(self,view):
        changed=[]
        with self.Session.begin() as s:
            for e in s.scalars(select(Event)):
                if e.facts.get('data_origin')=='incremental_registration':continue
                ev=view.get_event(e.topic)
                facts={k:v for k,v in ev.facts.items() if isinstance(v,(int,float)) and math.isfinite(v)}
                current={'n_comments':ev.n_comments,'metrics':facts,'t_start':ev.t_start,'t_end':ev.t_end}
                if e.facts!=current:
                    changed.append({'topic':e.topic,'before':e.facts,'after':current});e.facts=current
            s.add(Operation(id=str(uuid.uuid4()),kind='event_facts_repair',state='completed',metrics={'changed':changed},created_at=now()))
        return changed

    def import_comments(self,rows):
        inserted=0;touched=set()
        with self.Session.begin() as s:
            known=set(s.scalars(select(Comment.id)))
            event_ids=set(s.scalars(select(Event.id)))
            for row in rows:
                if row['id'] in known: continue
                if not row['text'].strip(): continue
                eid=digest(row['topic'])
                if eid not in event_ids: raise ValueError('unknown comment event')
                s.add(Comment(id=row['id'],event_id=eid,text=row['text'],details={k:v for k,v in row.items() if k!='text'}))
                known.add(row['id']);inserted+=1;touched.add(eid)
            s.flush()
            for eid in touched:
                ev=s.get(Event,eid)
                if ev.facts.get('data_origin')=='incremental_registration':
                    ev.facts={**ev.facts,'n_comments':s.scalar(select(func.count()).select_from(Comment).where(Comment.event_id==eid))}
            s.add(Operation(id=str(uuid.uuid4()),kind='comment_import',state='completed',metrics={'inserted':inserted},created_at=now()))
        return {'inserted':inserted}

    def ingest(self,documents,kind='file_import'):
        # Validate the whole batch before any write, then use one transaction.
        from datetime import date
        for d in documents:
            for key in ('topic','title','url','content'):
                if not isinstance(d.get(key),str) or not d[key].strip(): raise ValueError('document requires '+key)
            if len(d['title'])>512: raise ValueError('title exceeds 512 characters')
            if d.get('published_at'):
                if date.fromisoformat(d['published_at']).isoformat()!=d['published_at']: raise ValueError('invalid publication date')
            if not d['url'].startswith('https://'): raise ValueError('only https source URLs accepted')
        stats={'input':len(documents),'inserted':0,'updated':0,'duplicates':0,'chunks_written':0}
        with self.Session.begin() as s:
            for d in documents:
                eid=digest(d['topic'])
                if s.get(Event,eid) is None: raise ValueError('unknown dataset topic: '+d['topic'])
                source_key=digest(eid+'|'+d['url']); content_sha=digest(d['content']); captured=now()
                row=s.scalar(select(Document).where(Document.source_key==source_key))
                duplicate=s.scalar(select(Document).where(Document.event_id==eid,Document.content_sha256==content_sha))
                if row is not None and row.content_sha256==content_sha:
                    stats['duplicates']+=1; continue
                if row is None and duplicate is not None:
                    details=dict(duplicate.details); aliases=list(details.get('source_aliases',[]))
                    if d['url'] not in aliases: aliases.append(d['url'])
                    details['source_aliases']=aliases; duplicate.details=details
                    stats['duplicates']+=1; continue
                details={k:d[k] for k in ('publisher','capture_method','evidence_kind') if k in d}
                if row is None:
                    row=Document(id=source_key,event_id=eid,source_key=source_key,source=d['url'])
                    s.add(row); stats['inserted']+=1
                else:
                    s.execute(delete(Chunk).where(Chunk.document_id==row.id)); stats['updated']+=1
                row.title=d['title']; row.content=d['content']; row.content_sha256=content_sha
                row.published_at=d.get('published_at') or None; row.captured_at=captured; row.details=details
                s.flush()
                vid=digest(row.id+'|'+content_sha)
                if s.get(DocumentVersion,vid) is None:
                    s.add(DocumentVersion(id=vid,document_id=row.id,content=d['content'],content_sha256=content_sha,
                        captured_at=captured,details={'published_at':row.published_at,**details}))
                for start in range(0,len(d['content']),128):
                    s.add(Chunk(id=f'{row.id}:{start}:{content_sha[:8]}',document_id=row.id,event_id=eid,
                        text=d['content'][start:start+160],offset=start)); stats['chunks_written']+=1
            s.add(Operation(id=str(uuid.uuid4()),kind=kind,state='completed',metrics=stats,created_at=now()))
        return stats

    def record_failure(self,kind,error):
        with self.Session.begin() as s:
            s.add(Operation(id=str(uuid.uuid4()),kind=kind,state='failed',created_at=now(),metrics={'error_type':type(error).__name__}))

    def documents(self,topic=None):
        with self.Session() as s:
            query=select(Document,Event.topic).join(Event,Document.event_id==Event.id)
            if topic: query=query.where(Event.topic==topic)
            return [{'doc_id':d.id,'topic':t,'title':d.title,'url':d.source,
                     'published_at':d.published_at,'captured_at':d.captured_at,'content':d.content,
                     'content_sha256':d.content_sha256,**d.details} for d,t in s.execute(query.order_by(Document.id)) if d.details.get('event_scope_review',{}).get('status')!='excluded']

    def export_corpus(self,topic,path):
        rows=self.documents(topic)
        docs=[]
        for d in rows:
            # Unknown publication date is explicitly capture-dated, never backdated.
            docs.append({**d,'published_at':d['published_at'] or d['captured_at'][:10],
                'date_kind':'publication' if d['published_at'] else 'capture',
                'publisher':d.get('publisher','imported source'),'source_group':d['url'],
                'capture_method':d.get('capture_method','user supplied document'),
                'evidence_kind':d.get('evidence_kind','imported_public_material')})
        if not docs: raise ValueError('no evidence documents for this topic; import sources first')
        value={'documents':docs}; path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        return {'documents':len(docs),'chunks':sum((len(d['content'])+127)//128 for d in docs),
                'corpus_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

    def overview(self):
        with self.Session() as s:
            counts={name:s.scalar(select(func.count()).select_from(model)) for name,model in
                  [('events',Event),('documents',Document),('chunks',Chunk),('jobs',Job),('reports',Report),('comments',Comment)]}
            counts['events_available']=len(self.events())
            counts['events_quarantined']=counts['events']-counts['events_available']
            ops=list(s.scalars(select(Operation).order_by(Operation.created_at.desc()).limit(30)))
            counts.update({'backend':self.engine.dialect.name,'operations':[{'id':o.id,'kind':o.kind,'state':o.state,'metrics':o.metrics,'created_at':o.created_at} for o in ops]})
            return counts


