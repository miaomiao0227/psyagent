"""Offline regressions for cost guards, evidence handoff and leakage-safe modeling."""
import json,sys,tempfile,unittest,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from psyagent import modeling as M
from psyagent.agents import Agent,Role
from psyagent.agents.providers import LLMProvider,ProviderResponse,ToolCall
from psyagent.agents.orchestrator import Orchestrator
from psyagent.agents.trace import load_trace
from psyagent.config import RunConfig
from psyagent.tools import ToolRegistry,registry

class FailingToolsProvider(LLMProvider):
    model='offline-cost-guard'
    def __init__(self,ignore=False):self.calls=[];self.ignore=ignore
    def complete(self,messages,tools=None,temperature=None,tag=''):
        self.calls.append(tools)
        if tools==[] and not self.ignore:
            return ProviderResponse(text='无法取得可靠事实，明确报告限制。',usage={'total_tokens':1})
        return ProviderResponse(tool_calls=[ToolCall(str(len(self.calls)),'broken',{'attempt':len(self.calls)})],usage={'total_tokens':1})

class FollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=RunConfig.runs_dir;cls.tmp=tempfile.TemporaryDirectory(dir=cls.old);RunConfig.runs_dir=Path(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):RunConfig.runs_dir=cls.old;cls.tmp.cleanup()
    def test_tool_permission_checked_before_side_effect(self):
        reg=ToolRegistry();effects=[]
        reg.register(name='secret',description='x',parameters={})(lambda view:effects.append(1))
        r=reg.call('secret',None,{},allowed_tools=[])
        self.assertFalse(r.ok);self.assertIn('权限',r.error);self.assertEqual(effects,[]);self.assertEqual(reg.stats(),{})
    def test_agent_cannot_execute_unadvertised_tool(self):
        reg=ToolRegistry();effects=[]
        reg.register(name='broken',description='x',parameters={})(lambda view,attempt:effects.append(attempt))
        p=FailingToolsProvider(ignore=True)
        r=Agent(Role('denied','test','test',tools=[],max_steps=6),p,reg,None,verbose=False).run('test')
        self.assertEqual(effects,[])
        tr=load_trace(Path(r.trace_path))
        failures=[t for s in tr['steps'] for t in s.get('tool_calls',[])]
        self.assertTrue(failures);self.assertTrue(all(not t['ok'] and '权限' in t['error'] for t in failures))
    def test_failed_rounds_request_final_with_no_more_tools(self):
        reg=ToolRegistry()
        def broken(view,attempt):raise ValueError('bad data')
        reg.register(name='broken',description='x',parameters={})(broken)
        p=FailingToolsProvider()
        r=Agent(Role('fails','test','test',tools=['broken'],max_steps=8),p,reg,None,verbose=False).run('test')
        self.assertEqual(r.stopped_reason,'model_finished');self.assertEqual(len(p.calls),4)
        self.assertEqual(reg.stats(),{'broken':3});self.assertEqual(p.calls[-1],[])
    def test_ignored_final_instruction_stops_without_more_execution(self):
        reg=ToolRegistry()
        def broken(view,attempt):raise ValueError('bad data')
        reg.register(name='broken',description='x',parameters={})(broken)
        p=FailingToolsProvider(ignore=True)
        r=Agent(Role('ignores','test','test',tools=['broken'],max_steps=8),p,reg,None,verbose=False).run('test')
        self.assertEqual(r.stopped_reason,'tool_failure_limit');self.assertEqual(reg.stats(),{'broken':3})
    def test_budget_reserves_a_final_response_before_running_out(self):
        class BudgetAwareProvider(LLMProvider):
            model='offline-budget-reserve'
            def __init__(self):self.schemas=[]
            def complete(self,messages,tools=None,**kwargs):
                self.schemas.append(tools)
                if tools==[]:
                    return ProviderResponse(text='基于已取得事实完成；证据不足处明确说明。',usage={'total_tokens':200})
                return ProviderResponse(tool_calls=[ToolCall('fact','fact',{})],usage={'total_tokens':450})
        reg=ToolRegistry()
        reg.register(name='fact',description='x',parameters={})(lambda view:{'observed':1})
        provider=BudgetAwareProvider()
        result=Agent(Role('reserve','test','test',tools=['fact'],max_steps=8),provider,reg,None,max_total_tokens=1000,verbose=False).run('test')
        self.assertEqual(result.stopped_reason,'model_finished')
        self.assertEqual(result.total_tokens,650)
        self.assertEqual(len(provider.schemas),2);self.assertEqual(provider.schemas[-1],[])
        self.assertEqual(reg.stats(),{'fact':1})
        self.assertTrue(any('预算提前收敛' in w for w in result.warnings))

    def test_schema_matches_actual_data_contract(self):
        topics=registry.get('compare_events').parameters['properties']['topics']
        self.assertEqual((topics['minItems'],topics['maxItems'],topics['uniqueItems']),(2,6,True))
        groups=registry.get('get_event_profile').parameters['properties']['group']['enum']
        self.assertIn('地域特征',groups);self.assertNotIn('地域广度',groups)
        self.assertNotIn('neg_ratio',registry.get('get_distribution').parameters['properties']['field']['enum'])
        self.assertIn('neg_ratio',registry.get('get_label_reference').parameters['properties']['field']['enum'])
    def test_structured_handoff_keeps_complete_answer_and_prediction(self):
        obj={'answer':'名单完整：'+'事件名'*1000,'prediction':{'neg_ratio':.2,'tier':'mid'},'limitations':['间接估计'],'evidence':['长叙述'*1000]}
        result=json.loads(Orchestrator._compact_answer(json.dumps(obj,ensure_ascii=False),1200))
        self.assertEqual(result['answer'],obj['answer']);self.assertEqual(result['prediction'],obj['prediction'])
        self.assertEqual(result['limitations'],obj['limitations']);self.assertNotIn('evidence',result)
    def test_nullable_evidence_does_not_break_handoff(self):
        answer=json.dumps({'answer':'ok','prediction':None,'evidence':None})
        self.assertEqual(json.loads(Orchestrator._compact_answer(answer))['answer'],'ok')

    def test_event_groups_do_not_cross_cv_folds(self):
        ds=M.Dataset(pd.DataFrame({'n_comments':[1,2,3,4,5,6]}),pd.Series([.1,.2,.3,.4,.5,.6]),pd.Series(['a','a','b','b','c','c']),n_kept=6)
        for a,b in M.cv_splits(ds,3):self.assertFalse(set(ds.topic.iloc[a])&set(ds.topic.iloc[b]))
    def test_fold_local_imputation_and_clone(self):
        pipe=clone(M.build_model_pipeline(Ridge()))
        X=pd.DataFrame({'n_comments':[1.,np.nan,1000.]});y=pd.Series([.1,.1,.9])
        pipe.fit(X.iloc[:2],y.iloc[:2])
        self.assertEqual(pipe['prep']['impute'].statistics_[0],1.)
        pipe.predict(X.iloc[2:]);self.assertEqual(pipe['prep']['impute'].statistics_[0],1.)
        self.assertEqual(pipe['prep']['log1p'].columns_,['n_comments'])
    def test_serialized_transformer_does_not_depend_on_global_defaults(self):
        pipe=M.build_model_pipeline(Ridge())
        X=pd.DataFrame({'n_comments':[1.,2.,3.]})
        pipe.fit(X,pd.Series([.1,.2,.3]))
        transformer=pipe['prep']['log1p']
        expected=transformer.transform(X)
        with patch.object(M,'LOG_FIELDS',[]):
            pd.testing.assert_frame_equal(transformer.transform(X),expected)

    def test_cv_uses_training_preprocessing_pipeline(self):
        ds=M.Dataset(pd.DataFrame({'n_comments':range(6)}),pd.Series([.1,.2,.3,.4,.5,.6]),pd.Series(list('abcdef')),n_kept=6)
        with patch('sklearn.model_selection.cross_val_predict',return_value=ds.y.to_numpy()) as mocked:
            M.cross_validate_model(Ridge(),ds,n_splits=3)
        estimator=mocked.call_args.args[0]
        self.assertIsInstance(estimator,Pipeline);self.assertIn('impute',estimator['prep'].named_steps)

if __name__=='__main__':
    with patch('urllib.request.urlopen',side_effect=AssertionError('API forbidden in offline tests')):
        unittest.main()
