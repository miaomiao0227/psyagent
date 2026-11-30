from psyagent.closed_loop_report import run_revision
def report(text='错误结论。'):
 return {'topic':'明确合成测试夹具','analysis':{'scope':'test','clusters':[]},'evidence':[{'id':'e','text':'正确事实。'}],'narrative':{'summary':'test','sections':[{'heading':str(i),'paragraphs':[{'text':text,'evidence_ids':['e']}]} for i in range(4)]}}
class Critic:
 identity='fixture-only'
 def classify(self,claim,evidence):return 'contradicted' if '错误' in claim else 'supported'
def test_feedback_revise_recheck_and_reuse(tmp_path):
 calls=[]
 def writer(packet):
  calls.append(packet);assert packet['issues'] and all(i['target']=='writer' for i in packet['issues'])
  return report('正确事实。')['narrative']
 result=run_revision(report(),Critic(),writer,tmp_path/'run.sqlite',task='fixture')
 assert result['status']=='awaiting_human_review' and result['n_repairs']==1 and len(calls)==1
 assert result['history'][0]['review']['approved'] is False and result['history'][1]['review']['approved'] is True
 again=run_revision(report(),Critic(),writer,tmp_path/'run.sqlite',task='fixture')
 assert again['narrative']==result['narrative'] and len(calls)==1
def test_unresolved_converges_without_false_approval(tmp_path):
 result=run_revision(report(),Critic(),lambda packet:report()['narrative'],tmp_path/'run.sqlite',task='fixture')
 assert result['status']=='needs_revision' and result['n_repairs']==1
def test_no_repairs_when_report_supported(tmp_path):
 def forbidden(packet):raise AssertionError('unnecessary writer invocation')
 result=run_revision(report('正确事实。'),Critic(),forbidden,tmp_path/'run.sqlite',task='fixture')
 assert result['n_repairs']==0 and result['status']=='awaiting_human_review'

def test_missing_evidence_routes_source_review_before_revision(tmp_path):
 class MissingCritic(Critic):
  def classify(self,claim,evidence):return 'insufficient' if '错误' in claim else 'supported'
 calls=[]
 def researcher(packet):calls.append('source');return {'findings':[],'missing':['fixture evidence gap']}
 def writer(packet):
  assert packet['source_review']['missing'];calls.append('writer');return report('正确事实。')['narrative']
 result=run_revision(report(),MissingCritic(),writer,tmp_path/'run.sqlite',task='fixture',researcher=researcher)
 assert calls==['source','writer'] and any(t['node']=='source_researcher' for t in result['trace'])
