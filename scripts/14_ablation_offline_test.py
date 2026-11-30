"""Offline regressions for ablation validity; no network or API key required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.agents.orchestrator import Orchestrator
from psyagent.agents.providers import LLMProvider, ProviderResponse, ToolCall
from psyagent.agents.trace import TraceRecorder
from psyagent.benchmark.runner import RESPONSE_FORMAT, prepare_tasks, score_final
from psyagent.benchmark.evaluator import _score_deterministic, _contains_number, extract_tier_and_value, aggregate
from psyagent.config import RunConfig
from psyagent.data import MeasurementView
from psyagent.tools import registry

QUESTION='OFFLINE_TASK: 请查询指定事件画像并给出最终答案。'
ANSWER=json.dumps({'answer':'湾区升明月：37608条评论，粉丝中位数92.5',
                   'prediction':{'neg_ratio':0.2,'tier':'mid','confidence':'low'},'evidence':[]},ensure_ascii=False)

class ScriptedProvider(LLMProvider):
    model='offline-protocol-test'
    def complete(self,messages,tools=None,temperature=None,tag=''):
        assert QUESTION in messages[1]['content'],tag
        assert temperature == 0, (tag,temperature)
        if tag.startswith('host:'):
            assert tools == [],tools
            return ProviderResponse(text=json.dumps({'next_round_questions':['请复核该任务答案。']}),usage={'total_tokens':11,'prompt_tokens':6,'completion_tokens':5})
        if tag.startswith('reporter:'):
            assert tools == [],tools
            assert '第二轮修正回应' in messages[1]['content']
        return ProviderResponse(text=ANSWER,usage={'total_tokens':11,'prompt_tokens':6,'completion_tokens':5})

class AblationTests(unittest.TestCase):
    def test_trim_keeps_complete_tool_exchanges(self):
        from psyagent.agents import Agent
        messages = [{"role":"system","content":"s"},{"role":"user","content":"u"}]
        for i in range(15):
            calls = [{"id":f"{i}_{j}","type":"function","function":{"name":"x","arguments":"{}"}} for j in range(3)]
            messages.append({"role":"assistant","content":"","tool_calls":calls})
            messages.extend({"role":"tool","tool_call_id":c["id"],"content":"ok"} for c in calls)
        trimmed=Agent._trim_messages(messages,[])
        self.assertLess(len(trimmed),len(messages))
        pending=set()
        for m in trimmed:
            if m['role']=='assistant':
                self.assertFalse(pending)
                pending={c['id'] for c in m.get('tool_calls',[])}
            elif m['role']=='tool':
                self.assertIn(m['tool_call_id'],pending)
                pending.remove(m['tool_call_id'])
        self.assertFalse(pending)
    def test_schema_empty_is_empty(self):
        self.assertEqual(registry.openai_schemas(only=[]),[])
        self.assertEqual(registry.catalog_text(only=[]),'')
        self.assertGreater(len(registry.openai_schemas()),0)
    def test_strict_list_and_numeric(self):
        gold=[{'topic':'事件甲','n_comments':100},{'topic':'事件乙','n_comments':200}]
        self.assertFalse(_score_deterministic(gold,'事件甲 100')[0])
        self.assertTrue(_score_deterministic(gold,'事件甲 100\n事件乙 200')[0])
        self.assertFalse(_contains_number('90',100))
        self.assertTrue(_contains_number('37,608',37608))
    def test_prediction_is_not_reference(self):
        text=json.dumps({'answer':'全体均值0.186，地域熵0.82','prediction':{'neg_ratio':None,'tier':'unknown'}})
        self.assertEqual(extract_tier_and_value(text)[:2],('unknown',None))
        self.assertEqual(extract_tier_and_value(ANSWER)[:2],('mid',0.2))
    def test_full_accounting_and_fixed_selection(self):
        old=RunConfig.runs_dir
        with tempfile.TemporaryDirectory(dir=old) as d:
            RunConfig.runs_dir=Path(d)
            try:
                orch=Orchestrator(ScriptedProvider(),registry,MeasurementView(),max_workers=3,verbose=False)
                expected={'single':'solo','multi':'collector','multi_critic':'critic',
                          'multi_debate':'rebuttal:collector','full':'reporter'}
                for config,selected in expected.items():
                    r=orch.run(config,'',question=QUESTION,primary_role='collector',response_format=RESPONSE_FORMAT)
                    self.assertEqual(r.extras['selected_phase'],selected)
                    self.assertEqual(r.final_answer,ANSWER)
                    phases=list(r.role_results.values())+list(r.phase_results.values())+([r.critic_result] if r.critic_result else [])
                    self.assertEqual(r.total_tokens,11*len(phases))
                    self.assertEqual(r.extras['failed_components'],[])
                    task={'task_id':'offline','kind':'deterministic','expected_plan':[],
                          'gold_answer':{'topic':'湾区升明月','n_comments':37608,'fans_median':92.5}}
                    score,path=score_final(task,r,config)
                    self.assertTrue(score.answer_ok)
                    self.assertEqual(score.total_tokens,r.total_tokens)
                paths=[TraceRecorder('same','x').path for _ in range(20)]
                self.assertEqual(len(set(paths)),20)
            finally:
                RunConfig.runs_dir=old
    def test_frozen_reference(self):
        ts=prepare_tasks()
        self.assertEqual(len(ts),20)
        self.assertEqual(sum(t['kind']=='deterministic' for t in ts),8)
        ref=registry.call('get_label_reference',MeasurementView(),{'field':'neg_ratio'}).data['quantiles']
        for t in ts:
            if t['kind']=='estimation':
                v=t['true_value'];expected='high' if v>=ref['P75'] else 'low' if v<=ref['P25'] else 'mid'
                self.assertEqual(t['gold_answer']['tier'],expected)
        search=next(t for t in ts if t['task_id']=='det_keyword_search')
        self.assertEqual(len(search['gold_answer']['topics']),search['gold_answer']['count'])

if __name__=='__main__':
    unittest.main()
