import pytest
from psyagent.execution_harness import Harness,AmbiguousExecution
def harness(tmp_path,repeat=0):return Harness(tmp_path/'run.sqlite',dict(task='fixture',config='adaptive',repeat=repeat,version='test'))
def test_reopen_reuses_response(tmp_path):
    h=harness(tmp_path);assert h.step('n',{},lambda:{'a':1})=={'a':1}
    assert harness(tmp_path).step('n',{},lambda:pytest.fail('duplicate invocation'))=={'a':1}
def test_input_change_rejected(tmp_path):
    h=harness(tmp_path);h.step('n',{},lambda:1)
    with pytest.raises(ValueError):h.step('n',{'changed':1},lambda:2)
def test_uncertain_request_requires_reconciliation(tmp_path):
    h=harness(tmp_path)
    with h.connect() as c:c.execute('INSERT INTO steps VALUES(?,?,?,?,?,?)',(h.thread_id,'n',__import__('psyagent.execution_harness',fromlist=['digest']).digest({}),'running',None,None))
    with pytest.raises(AmbiguousExecution):h.step('n',{},lambda:pytest.fail('must not resend'))
    h.reconcile('n',{}, {'verified':True});assert h.step('n',{},lambda:None)=={'verified':True}
def test_failed_node_does_not_silently_retry(tmp_path):
    h=harness(tmp_path)
    with pytest.raises(ZeroDivisionError):h.step('n',{},lambda:1/0)
    with pytest.raises(AmbiguousExecution):h.step('n',{},lambda:2)
def test_repeat_identity_isolated(tmp_path):
    assert harness(tmp_path,0).thread_id!=harness(tmp_path,1).thread_id
def test_adaptive_repairs_only_target_role(tmp_path):
    from psyagent.adaptive_research import run
    class Fixture:
        def __init__(self):self.calls=[];self.critics=0
        def ask(self,role,body,**kw):
            self.calls.append(role)
            if role=='独立核查员':
                self.critics+=1
                return {'approved':self.critics>1,'issues':[] if self.critics>1 else [{'target':'source','text':'fixture'}]}
            if role=='综合报告员':return {'summary':'fixture','sections':[{'heading':str(i),'paragraphs':[{'text':'fixture','evidence_ids':['e']}]} for i in range(4)]}
            return {'findings':[],'missing':[]}
    f=Fixture();p={'topic':'synthetic fixture','evidence':[{'id':'e','text':'test only'}]}
    result=run(p,f,tmp_path/'graph.sqlite',task='fixture',repeat=0)
    assert result['status']=='awaiting_human_review'
    assert f.calls.count('评论与情绪研究员')==1 and f.calls.count('背景与反证研究员')==2
    before=len(f.calls);assert run(p,f,tmp_path/'graph.sqlite',task='fixture',repeat=0)['narrative']==result['narrative'];assert len(f.calls)==before
