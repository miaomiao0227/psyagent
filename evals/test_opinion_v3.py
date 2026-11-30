"""Meaningful protocol/regression checks; all fixtures explicitly synthetic."""
import json,math
from pathlib import Path
import numpy as np
import pytest
from psyagent.data import EventsStore,MeasurementView
from psyagent.storage import Store,Event,Comment,digest
from psyagent.opinion_analysis import analyze,redact
from psyagent.opinion_workflow import check_narrative
from evals.run_four_retrieval_eval import rank_four

def test_numeric_topic_not_row_index(tmp_path):
    p=tmp_path/'events.csv'
    p.write_text('topic,n_comments\n普通事件,100\n1,5\n2,3\n',encoding='utf-8')
    view=MeasurementView(EventsStore(p))
    assert view.get_event('1').n_comments==5
    assert view.get_event('2').n_comments==3
    assert view.get_event(0).topic=='普通事件'
    with pytest.raises(KeyError):view.resolve('999')

def test_numeric_topics_quarantined_without_deletion(tmp_path):
    from sqlalchemy import select,func
    s=Store('sqlite:///'+str(tmp_path/'db.sqlite'));s.initialize()
    with s.Session.begin() as db:
        for t in ['正常主题','1','2']:db.add(Event(id=digest(t),topic=t,facts={'n_comments':5}))
    assert [e['topic'] for e in s.events()]==['正常主题']
    assert s.overview()['events_quarantined']==2
    with s.Session() as db:assert db.scalar(select(func.count()).select_from(Event))==3

def test_comment_import_transaction_and_idempotency(tmp_path):
    from sqlalchemy import select,func
    s=Store('sqlite:///'+str(tmp_path/'db.sqlite'));s.initialize()
    with s.Session.begin() as db:db.add(Event(id=digest('测试'),topic='测试',facts={'n_comments':1}))
    row={'id':'x','topic':'测试','text':'仅测试夹具','score':None}
    assert s.import_comments([row])['inserted']==1
    assert s.import_comments([row])['inserted']==0
    with pytest.raises(ValueError):s.import_comments([{**row,'id':'y'},{**row,'id':'z','topic':'不存在'}])
    with s.Session() as db:assert db.scalar(select(func.count()).select_from(Comment))==1

def test_sentiment_denominator_excludes_unknown_and_duplicates():
    words=['海洋环境需要保护','事实核查信息来源','官方公布监测报告','市场消费食品安全','媒体传播讨论观点','公众表达不同立场','科学研究长期监测','保护环境重要事情']
    rows=[{'id':str(i),'topic':'测试夹具','text':text,'date':'2023-08-24','post_id':str(i),'score':[1,-1,0,None,float('nan'),101,-20,20][i]} for i,text in enumerate(words)]
    result=analyze(rows+[rows[0],{**rows[0],'text':'','id':'empty'}])
    assert result['raw_rows']==10 and result['n_comments']==8
    assert result['n_duplicates']==1 and result['n_empty']==1
    assert result['n_sentiment_valid']==5 and result['n_sentiment_unknown']==3
    assert sum(v['n'] for v in result['sentiment'].values())==5
    assert sum(v['share'] for v in result['sentiment'].values())==pytest.approx(1)
    assert sum(c['n'] for c in result['clusters'])==8

def test_deidentification_before_external_packet():
    t=redact('@测试用户 联系13800138000')
    assert '13800138000' not in t and '@测试用户' not in t

def test_invalid_reference_fails_report_gate():
    obj={'summary':'测试','sections':[{'heading':str(i),'paragraphs':[{'text':'测试观点','evidence_ids':['made_up']}]} for i in range(4)]}
    assert not check_narrative(obj,[{'id':'real'}])['passed']
    for s in obj['sections']:s['paragraphs'][0]['evidence_ids']=['real']
    assert check_narrative(obj,[{'id':'real'}])['passed']

def test_four_methods_cannot_reintroduce_excluded_event():
    from evals.run_retrieval_eval import candidate_pool,Retriever
    corpus=[{'chunk_id':'own','event_id':'a','text':'海洋环境'},{'chunk_id':'other','event_id':'b','text':'海洋环境'}]
    pool=candidate_pool(corpus,{'mode':'cross-event','event_id':'a'})
    rankings=rank_four('海洋环境',pool,{m:Retriever(m) for m in ['keyword','bm25']},{'other':np.array([1.,0.])},np.array([1.,0.]))
    assert all(all(cid!='own' for cid,_ in rs) for rs in rankings.values())

def test_pdf_export_requires_review_and_uses_published_version(tmp_path):
    import uuid
    from fastapi.testclient import TestClient
    from psyagent.platform_api import create_app
    from psyagent.storage import Job,Report,payload_hash,now
    db=Store('sqlite:///'+str(tmp_path/'pdf.sqlite'));db.initialize()
    identity=str(uuid.uuid4());topic='仅用于PDF门禁的测试夹具'
    a={'topic':topic,'n_comments':2,'n_sentiment_valid':2,'raw_rows':2,'n_duplicates':0,'n_empty':0,'n_sentiment_unknown':0,'n_invalid_dates':0,
       'sentiment':{'positive':{'n':1,'share':.5},'neutral':{'n':0,'share':0},'negative':{'n':1,'share':.5}},
       'sentiment_method':'测试标签，不是真实数据','daily':[{'date':'2023-01-01','n':2,'negative':1}],'peak':{'date':'2023-01-01','n':2},'clusters':[],'scope':'合成测试夹具'}
    payload={'topic':topic,'analysis':a,'narrative':{'summary':'仅测试审核后导出，不代表真实人工批准','sections':[]},'evidence':[],'trace':[],
       'validation':{'passed':True},'mode':'test_fixture','semantic_review':{'approved':False,'issues':['only a test semantic flag']}}
    with db.Session.begin() as s:
        s.add(Event(id=digest(topic),topic=topic,facts={'n_comments':2}));s.flush()
        s.add(Job(id=identity,event_id=digest(topic),state='awaiting_review',mode='test_fixture',created_at=now()));s.flush()
        s.add(Report(id=str(uuid.uuid4()),job_id=identity,version=1,state='draft',payload=payload,sha256=payload_hash(payload),created_at=now()))
    with TestClient(create_app(db,tmp_path/'state')) as client:
        assert client.get(f'/api/jobs/{identity}/download-pdf').status_code==409
        review_body={'reviewer':'TEST ONLY','decision':'approved','comment':'测试批准，不是真实报告复核','expected_sha256':payload_hash(payload)}
        assert client.post(f'/api/jobs/{identity}/review',json=review_body).status_code==409
        reviewed=client.post(f'/api/jobs/{identity}/review',json={**review_body,'semantic_acknowledged':True})
        assert reviewed.status_code==200
        path=tmp_path/'state/jobs'/identity/'graph';path.mkdir(parents=True)
        response=client.get(f'/api/jobs/{identity}/download-pdf')
        assert response.status_code==200 and response.content.startswith(b'%PDF')
        assert 'v2.pdf' in response.headers['content-disposition']

def test_keyword_capture_input_bounds_no_browser_launched(tmp_path):
    from fastapi.testclient import TestClient
    from psyagent.platform_api import create_app
    db=Store('sqlite:///'+str(tmp_path/'capture.sqlite'));db.initialize()
    with TestClient(create_app(db,tmp_path/'state')) as client:
        assert client.post('/api/collect/weibo',json={'topic':'不存在','keyword':'测试','pages':51}).status_code==422
        assert client.post('/api/collect/weibo',json={'topic':'不存在','keyword':'测试','pages':2}).status_code==422

def test_historical_retrieval_cutoff_passed_to_search(tmp_path,monkeypatch):
    from psyagent.opinion_case import make_packet
    observed={}
    class StoreFixture:
        def export_corpus(self,topic,path):path.write_text('{}',encoding='utf-8')
    class RetrieverFixture:
        def __init__(self,**kwargs):pass
        def search(self,query,topic,**kwargs):observed.update(kwargs);return []
    monkeypatch.setattr('psyagent.opinion_case.EvidenceRetriever',RetrieverFixture)
    packet,hits=make_packet({'topic':'历史事件测试','daily':[{'date':'2023-08-24'},{'date':'2024-03-20'}],'evidence':[]},StoreFixture(),tmp_path/'corpus.json')
    assert observed['as_of']=='2024-03-20' and not hits
