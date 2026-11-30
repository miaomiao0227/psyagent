import json
import pytest
from psyagent.opinion_analysis import analyze,save_analysis_value
from psyagent.descriptive_report import build_narrative
from psyagent.opinion_report import render,export_pdf
from psyagent.storage import Store,Event,digest
from psyagent.incremental_report import capture_comments,prepare_capture

def rows():return [{'id':str(i),'topic':'增量测试夹具','text':text,'date':'2023-08-24','post_id':str(i),'score':None,'origin':'live_weibo_keyword_capture','source_batch':'fixture','sentiment_status':'unlabelled_new_capture'} for i,text in enumerate(['公开资料来源需要核实','样本统计等待人工分析','保护海洋环境关注监测','讨论事件背景与证据'])]

def test_unlabelled_not_neutral_and_no_fake_percent(tmp_path):
    a=analyze(rows(),allow_unlabelled=True)
    assert a['n_sentiment_valid']==0 and a['n_sentiment_unknown']==4
    assert all(v['n']==0 and v['share'] is None for v in a['sentiment'].values())
    n=build_narrative(a,{'evidence':a['evidence']})
    assert '未标注' in n['sections'][2]['paragraphs'][0]['text']
    save_analysis_value(a,tmp_path)
    result={'topic':a['topic'],'analysis':a,'narrative':n,'evidence':a['evidence'],'mode':'local_descriptive_analytics','trace':[],'validation':{}}
    assert '不展示情绪占比' in render(result,tmp_path/'wordcloud.png')
    export_pdf(result,tmp_path/'wordcloud.png',tmp_path/'report.pdf')
    assert (tmp_path/'report.pdf').read_bytes().startswith(b'%PDF')

def test_default_analysis_still_rejects_unlabelled():
    with pytest.raises(ValueError):analyze(rows())

def test_capture_batch_separated_from_history_and_limit_enforced(tmp_path):
    s=Store('sqlite:///'+str(tmp_path/'db.sqlite'));s.initialize()
    with s.Session.begin() as db:db.add(Event(id=digest('增量测试夹具'),topic='增量测试夹具',facts={'n_comments':10}))
    s.import_comments(rows()+[{**rows()[0],'id':'historical','origin':'historical','score':1}])
    selected=capture_comments(s,'增量测试夹具');assert len(selected)==4 and all(r['score'] is None for r in selected)
    with pytest.raises(ValueError):capture_comments(s,'增量测试夹具',max_rows=2)
    a=prepare_capture('增量测试夹具',s,tmp_path/'snapshot');assert a['data_source']['rows']==4
    assert a['n_comments']==4 and (tmp_path/'snapshot/comments_snapshot.jsonl').exists()
