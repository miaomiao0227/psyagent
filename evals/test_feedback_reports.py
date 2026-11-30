from psyagent.feedback_reports import round_payload
from psyagent.closed_loop_report import run_revision
from evals.test_closed_loop_report import report,Critic
def test_feedback_versions_are_unpublished_and_original_immutable(tmp_path):
    source=report();source['analysis'].update(n_comments=1,daily=[{'date':'2024-01-01','n':1}])
    case=run_revision(source,Critic(),lambda p:source['narrative'],tmp_path/'run.sqlite',task='fixture')
    first=round_payload(source,case,0);second=round_payload(source,case,1)
    assert first['status']==second['status']=='needs_revision'
    assert len(first['feedback_loop']['history'])==1 and len(second['feedback_loop']['history'])==2
    assert not second['semantic_review']['approved'] and second['semantic_review']['issues']
    second['narrative']['summary']='changed copy'
    assert case['narrative']['summary']!='changed copy' and source['narrative']['summary']!='changed copy'
