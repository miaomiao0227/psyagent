"""Offline functional checks. FakeProvider is explicit and sockets are blocked."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.rag import EvidenceIndex
from psyagent.agentic_rag import RagWorkflow,initial_state,validation,save_artifacts
from psyagent.agents.providers import FakeProvider,ProviderResponse,ToolCall

TOPIC='河南媒体评杨丞琳道歉'


class ScriptedRagProvider(FakeProvider):
    def complete(self,messages,tools=None,temperature=None,tag=''):
        data=json.loads(messages[-1]['content'])
        if tag=='rag:collector':
            calls=[ToolCall('retrieval_1','retrieve_evidence',{'query':'杨丞琳 郑州 道歉 媒体评论','top_k':3})] if '背景' in data['question'] else []
            return ProviderResponse(text='【显式离线FakeProvider】',tool_calls=calls,finish_reason='tool_calls' if calls else 'stop')
        if tag=='rag:critic':
            return ProviderResponse(text=json.dumps({'approved':True,'issues':[]}),finish_reason='stop')
        refs=[c['chunk_id'] for c in data['evidence']]
        draft={'summary':'【离线测试，不是真实LLM】','observed_n_comments':data['facts']['n_comments'],
               'predicted_neg_ratio':data['prediction']['data']['value'],
               'claims':[{'text':'样本评论量为909条。','kind':'local_fact','citations':['event_profile']},
                         {'text':'存在媒体报道摘要。','kind':'external_fact','citations':refs[:1] or ['event_profile']}],
               'limitations':['仅为离线编排验证。']}
        return ProviderResponse(text=json.dumps(draft,ensure_ascii=False),finish_reason='stop')


class RagTests(unittest.TestCase):
    def setUp(self):
        block=patch('socket.socket',side_effect=AssertionError('禁止网络'))
        block.start()
        self.addCleanup(block.stop)
        self.idx=EvidenceIndex()

    def test_retrieval_topic_and_date_filters(self):
        self.assertTrue(self.idx.retrieve('杨丞琳 郑州 道歉',TOPIC)['hits'])
        self.assertEqual(self.idx.retrieve('火星探测器',TOPIC)['hits'],[])
        self.assertEqual(self.idx.retrieve('杨丞琳',TOPIC,as_of='2023-12-01')['hits'],[])
        self.assertEqual(self.idx.retrieve('杨丞琳','不存在事件')['hits'],[])

    def test_invalid_citation_and_wrong_numbers_rejected(self):
        s=initial_state(TOPIC,'背景')
        d={'claims':[{'text':'假结论','citations':['invented:1']}],'observed_n_comments':999,
           'predicted_neg_ratio':.99,'limitations':['测试']}
        check=validation(d,s['facts'],s['prediction'],[])
        self.assertFalse(check['ok'])
        self.assertGreaterEqual(len(check['errors']),3)

    def test_langgraph_checkpoint_reopen_and_report(self):
        from langgraph.checkpoint.sqlite import SqliteSaver
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'checkpoints.sqlite')
            workflow=RagWorkflow(ScriptedRagProvider(),self.idx)
            config={'configurable':{'thread_id':'offline-evidence'}}
            with SqliteSaver.from_conn_string(path) as saver:
                graph=workflow.graph(saver)
                final=graph.invoke(initial_state(TOPIC,'分析背景'),config)
                self.assertEqual(final['status'],'completed')
                self.assertTrue(final['evidence'])
                self.assertTrue(final['validation']['ok'])
                save_artifacts(final,Path(tmp)/'output')
            with SqliteSaver.from_conn_string(path) as saver:
                restored=workflow.graph(saver).get_state(config)
                self.assertEqual(restored.values['draft'],final['draft'])
                self.assertEqual(restored.values['status'],'completed')

    def test_collector_can_skip_retrieval(self):
        w=RagWorkflow(ScriptedRagProvider(),self.idx)
        state=initial_state(TOPIC,'查询评论数量')
        plan=w.collector(state)['plan']
        self.assertEqual(plan['calls'],[])

    def test_asof_prevents_future_aggregate_leak(self):
        with self.assertRaises(ValueError):
            initial_state(TOPIC,'背景',as_of='2023-12-11')

    def test_contradictory_review_cannot_approve(self):
        self.assertFalse(RagWorkflow.normalize_review({'approved':True,'issues':['引用错配']})['approved'])

    def test_source_types_and_geography_units(self):
        s=initial_state(TOPIC,'背景')
        d={'observed_n_comments':909,'predicted_neg_ratio':s['prediction']['data']['value'],
           'summary':'覆盖46个省级地区','limitations':['测试'],
           'claims':[{'kind':'local_fact','text':'909条评论','citations':['local_model']},
                     {'kind':'model_prediction','text':'模型预测','citations':['event_profile']}]}
        v=validation(d,s['facts'],s['prediction'],[])
        self.assertFalse(v['ok'])
        self.assertTrue(any('IP属地' in e for e in v['errors']))

    def test_local_repair_keeps_prediction_and_explicit_sources(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('local_repair',Path(__file__).with_name('24_finalize_rag_locally.py'))
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        s=initial_state(TOPIC,'背景')
        value=s['prediction']['data']['value']
        original={'summary':'覆盖46个省级地区','observed_n_comments':909,'predicted_neg_ratio':value,
                  'claims':[{'text':'事件统计：909条评论，46个省级地区。','citations':['wrong']},
                            {'text':'模型预测：数值仅为估计。','citations':['wrong']}],
                  'limitations':['测试']}
        repaired,changes=module.repair_draft(original,s['facts'])
        self.assertEqual(repaired['predicted_neg_ratio'],value)
        self.assertEqual(original['claims'][0]['citations'],['wrong'])
        self.assertTrue(validation(repaired,s['facts'],s['prediction'],[])['ok'])
        self.assertEqual(len(changes),2)


if __name__=='__main__':
    unittest.main(verbosity=2)
