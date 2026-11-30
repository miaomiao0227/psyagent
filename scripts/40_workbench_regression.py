"""Checkpoint replay and graceful degradation against real local data, no API."""
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.evidence_workbench import run_case, dump
from psyagent.demo import run_workflow


class MissingSources:
    def __init__(self): self.calls=0
    def search(self,*a,**k): self.calls+=1; raise OSError('injected source unavailable')


def main():
    root=PROJECT_ROOT/'runs/workbench/regression_v2'; rows=[]
    def check(name,value): rows.append({'name':name,'passed':bool(value)})
    topic='河南媒体评杨丞琳道歉'; retriever=MissingSources()
    result=run_case(topic,root/'degraded_sources',retriever=retriever)
    check('source_failure_keeps_statistics',result['validation']['passed'])
    check('missing_external_is_explicit',result['validation']['external_context_available'] is False)
    check('targeted_search_is_bounded',result['retrieval_rounds']==2 and retriever.calls==2)
    before=retriever.calls
    replay=run_case(topic,root/'degraded_sources',retriever=retriever,resume=True)
    check('completed_checkpoint_replay_no_tool_reexecution',retriever.calls==before and replay['claims']==result['claims'])
    try: run_case('other',root/'degraded_sources',resume=True)
    except ValueError: check('resume_identity_guard',True)
    data=run_workflow(topic)
    data['outputs']['predict_sentiment']={'ok':False,'error':'injected missing model','data':None}
    with patch('psyagent.evidence_workbench.run_workflow',return_value=data):
        degraded=run_case(topic,root/'degraded_model',retriever=MissingSources())
    check('missing_model_never_invents_prediction',not any(c.get('field')=='value' for c in degraded['claims']))
    check('missing_model_still_reports_observations',degraded['validation']['passed'])
    try: run_case('nonexistent topic',root/'unknown',retriever=MissingSources())
    except ValueError: check('unknown_topic_rejected',True)
    class CrashOnce:
        def __init__(self): self.crashed=False
        def search(self,*a,**k):
            if not self.crashed:
                self.crashed=True
                raise KeyboardInterrupt('injected interrupted collector')
            return []
    crash=CrashOnce(); count=[0]
    def counted(topic): count[0]+=1; return run_workflow(topic)
    with patch('psyagent.evidence_workbench.run_workflow',side_effect=counted):
        try: run_case(topic,root/'interrupted',retriever=crash)
        except KeyboardInterrupt: pass
        restored=run_case(topic,root/'interrupted',retriever=crash,resume=True)
    check('interrupted_checkpoint_resumes_without_remeasure',count[0]==1 and restored['validation']['passed'])
    dump(root/'metrics.json',{'checks':len(rows),'passed':sum(r['passed'] for r in rows),'rows':rows,'api_calls':0})
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    if len(rows)!=9 or not all(r['passed'] for r in rows): sys.exit(1)


if __name__=='__main__': main()
