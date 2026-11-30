"""New business-layer tests; explicit SQLite test DB, not a MySQL verification."""
import copy
import json
import socket
import time
from pathlib import Path
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select,func
from psyagent.storage import Store,Event,Document,DocumentVersion,Report,digest
from psyagent.platform_api import create_app,parse_import
from psyagent.crawler import public_address


@pytest.fixture
def store(tmp_path):
    db=Store('sqlite:///'+(tmp_path/'business.db').as_posix()); db.initialize()
    with db.Session.begin() as s:
        s.add(Event(id=digest('河南媒体评杨丞琳道歉'),topic='河南媒体评杨丞琳道歉',facts={'n_comments':909}))
    yield db
    db.engine.dispose()


@pytest.fixture
def doc(): return {'topic':'河南媒体评杨丞琳道歉','title':'测试用材料','url':'https://example.com/fixture',
    'content':'这是仅用于测试的公开材料正文，不会作为真实采集数据。','published_at':'2023-12-11'}


def test_import_idempotent_and_revisions(store,doc):
    first=store.ingest([doc]); second=store.ingest([doc])
    assert first['inserted']==1 and second['duplicates']==1
    changed={**doc,'content':doc['content']+'测试修订'}
    assert store.ingest([changed])['updated']==1
    with store.Session() as s:
        assert s.scalar(select(func.count()).select_from(Document))==1
        assert s.scalar(select(func.count()).select_from(DocumentVersion))==2


def test_batch_unknown_event_rolls_back(store,doc):
    with pytest.raises(ValueError): store.ingest([doc,{**doc,'topic':'unknown'}])
    assert store.overview()['documents']==0


def test_batch_invalid_schema_no_partial_commit(store,doc):
    with pytest.raises(ValueError): store.ingest([doc,{**doc,'content':''}])
    assert store.overview()['documents']==0


def test_content_dedup_preserves_source_alias(store,doc):
    store.ingest([doc]); assert store.ingest([{**doc,'url':'https://example.org/copy'}])['duplicates']==1
    assert store.documents()[0]['source_aliases']==['https://example.org/copy']


def test_export_snapshot_tracks_update(store,doc,tmp_path):
    store.ingest([doc]); before=store.export_corpus(doc['topic'],tmp_path/'one.json')
    store.ingest([{**doc,'content':doc['content']+'新的测试事实'}])
    after=store.export_corpus(doc['topic'],tmp_path/'two.json')
    assert before['corpus_sha256']!=after['corpus_sha256']
    assert json.loads((tmp_path/'one.json').read_text(encoding='utf-8'))['documents'][0]['content']==doc['content']


@pytest.mark.parametrize('url',['http://example.com','https://127.0.0.1','https://localhost','https://user:pass@example.com','https://example.com:3306'])
def test_ssrf_rejected(url):
    with patch('psyagent.crawler.socket.getaddrinfo',return_value=[(socket.AF_INET,socket.SOCK_STREAM,0,'',('127.0.0.1',443))]):
        with pytest.raises(ValueError): public_address(url)


def test_public_dns_address_is_pinned():
    with patch('psyagent.crawler.socket.getaddrinfo',return_value=[(socket.AF_INET,socket.SOCK_STREAM,0,'',('93.184.216.34',443))]):
        assert public_address('https://example.com/page')[1]=='93.184.216.34'


def test_file_parser_rejects_unknown_format():
    with pytest.raises(ValueError): parse_import('test.xlsx','not data')


def test_web_failure_never_inserts_substitute(store,doc,tmp_path):
    with TestClient(create_app(store,tmp_path/'jobs')) as client:
        with patch('psyagent.crawler.collect',side_effect=TimeoutError('injected')):
            assert client.post('/api/collect',json={'topic':doc['topic'],'url':doc['url']}).status_code==422
        overview=client.get('/api/overview').json()
        assert overview['documents']==0 and overview['operations'][0]['state']=='failed'


def test_end_to_end_graph_review_and_publication(store,tmp_path):
    # Uses actual project public summaries + real local graph/model, no LLM API.
    from psyagent.config import PROJECT_ROOT
    docs=json.loads((PROJECT_ROOT/'data/evidence/evidence_seed.json').read_text(encoding='utf-8'))['documents']
    store.ingest(docs)
    with TestClient(create_app(store,tmp_path/'jobs')) as client:
        assert client.get('/api/health').json()['database']=='sqlite'
        response=client.post('/api/jobs',json={'topic':'河南媒体评杨丞琳道歉'})
        assert response.status_code==202
        job=response.json()['id']
        for _ in range(160):
            state=client.get('/api/jobs/'+job).json()['state']
            if state not in ('queued','running'): break
            time.sleep(.1)
        assert state=='awaiting_review'
        report=client.get('/api/jobs/'+job+'/report').json()
        assert client.get('/api/jobs/'+job+'/download').status_code==409
        assert client.get('/api/published/'+report['id']).status_code==404
        base={'reviewer':'test-only','decision':'approved','comment':'integration test only, not an actual human approval',
              'expected_sha256':report['sha256']}
        assert client.post('/api/jobs/'+job+'/review',json={**base,'expected_sha256':'0'*64}).status_code==409
        approved=client.post('/api/jobs/'+job+'/review',json=base)
        assert approved.status_code==200 and approved.json()['version']==2
        assert client.get(approved.json()['url']).status_code==200
        assert client.get('/api/jobs/'+job+'/download').status_code==200
        assert client.post('/api/jobs/'+job+'/review',json=base).status_code==409
        assert 'event: done' in client.get('/api/jobs/'+job+'/events').text
        with store.Session() as s:
            versions=list(s.scalars(select(Report).where(Report.job_id==job).order_by(Report.version)))
            assert len(versions)==2 and versions[0].state=='draft' and versions[1].state=='published'
