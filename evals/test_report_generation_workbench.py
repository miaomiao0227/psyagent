import json
from pathlib import Path
import pytest
from psyagent.config import PROJECT_ROOT
from psyagent.descriptive_report import build_narrative
from psyagent.opinion_workflow import check_narrative

@pytest.mark.parametrize('key',['36999ee4b805','c26e45f6caa0'])
def test_descriptive_report_real_snapshots_have_cited_body(key):
    a=json.loads((PROJECT_ROOT/'runs/report_v3/cases'/key/'analysis.json').read_text(encoding='utf-8'))
    packet={'evidence':a['evidence']}
    result=build_narrative(a,packet)
    assert len(result['sections'])==6
    assert str(a['n_comments']) in result['summary']
    assert check_narrative(result,packet['evidence'])['passed']
    assert '历史' in result['sections'][2]['paragraphs'][0]['text']

def test_missing_descriptive_evidence_rejected():
    a=json.loads((PROJECT_ROOT/'runs/report_v3/cases/36999ee4b805/analysis.json').read_text(encoding='utf-8'))
    with pytest.raises(ValueError):build_narrative(a,{'evidence':[]})

def test_report_body_progress_and_pdf_without_llm(tmp_path,monkeypatch):
    from psyagent import opinion_case
    a=json.loads((PROJECT_ROOT/'runs/report_v3/cases/36999ee4b805/analysis.json').read_text(encoding='utf-8'))
    def packet(analysis,store,path):
        path.write_text('{}',encoding='utf-8')
        return {'topic':analysis['topic'],'evidence':analysis['evidence']},[]
    monkeypatch.setattr(opinion_case,'make_packet',packet)
    r=opinion_case.run_opinion_case(a['topic'],tmp_path/'report',None,session=None)
    assert r['mode']=='local_descriptive_analytics' and len(r['narrative']['sections'])==6
    nodes=[x['node'] for x in r['trace']]
    assert nodes==['load_comments','retrieve_evidence','report_writer','citation_check','report_ready']
    assert (tmp_path/'report/report.pdf').read_bytes().startswith(b'%PDF')
    assert len((tmp_path/'report/report.pdf').read_bytes())>1000
    assert (tmp_path/'report/index.html').exists()
    assert not (tmp_path/'report/api').exists()
