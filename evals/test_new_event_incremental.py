import json
from fastapi.testclient import TestClient
from psyagent.storage import Store
from psyagent.platform_api import create_app
from psyagent.opinion_case import run_opinion_case

def test_registration_then_real_comment_snapshot_without_history(tmp_path,monkeypatch):
    store=Store('sqlite:///'+str(tmp_path/'db.sqlite'));store.initialize()
    with TestClient(create_app(store,tmp_path/'jobs')) as client:
        assert client.post('/api/events',json={'topic':'12'}).status_code==422
        first=client.post('/api/events',json={'topic':'新增事件测试夹具'}).json();assert first['created']
        assert client.post('/api/events',json={'topic':'新增事件测试夹具'}).json()['created'] is False
        rows=[{'id':str(i),'topic':'新增事件测试夹具','text':text,'score':None,'date':'2024-01-01','post_id':str(i),'source_batch':'fixture','origin':'live_weibo_keyword_capture'} for i,text in enumerate(['公开信息需要核实','关注事件处理进展','等待调查发布结果','讨论历史数据口径'])]
        store.import_comments(rows)
        store.ingest([{'topic':'新增事件测试夹具','title':'夹具资料','url':'https://example.com/fixture','content':'明确测试夹具，不作为真实事件资料。','published_at':'2024-01-01'}])
        options=client.get('/api/report-options').json()['events'];assert len(options)==1
        assert options[0]['has_capture'] and not options[0]['has_prepared'] and options[0]['n_comments']==4
        from psyagent import opinion_case
        def packet(a,s,path):path.write_text('{}');return {'topic':a['topic'],'evidence':a['evidence']},[]
        monkeypatch.setattr(opinion_case,'make_packet',packet)
        def forbidden(*args,**kwargs):raise AssertionError('new capture should not query a historical-only view')
        from psyagent.tools import registry
        monkeypatch.setattr(registry,'call',forbidden)
        result=run_opinion_case('新增事件测试夹具',tmp_path/'new-report',store,comment_source='live_capture')
        assert result['analysis']['n_comments']==4 and result['analysis']['n_sentiment_valid']==0
        assert result['result']['outputs']['get_event_profile']['data']['n_comments']==4
        assert (tmp_path/'new-report/report.pdf').read_bytes().startswith(b'%PDF')
