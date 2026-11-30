"""Regression checks for retrieval metrics and the authorized small-run guardrails."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT,LLMConfig
from psyagent.rag import EvidenceIndex
from psyagent.agents.providers import ProviderError


def load_script(name):
    spec=importlib.util.spec_from_file_location('eval_'+name,Path(__file__).with_name(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


retrieval=load_script('26_retrieval_eval')
multi=load_script('27_small_multi_eval')


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        blocker=patch('socket.socket',side_effect=AssertionError('测试禁止网络'))
        blocker.start()
        self.addCleanup(blocker.stop)

    def test_recall_and_mrr_known_example(self):
        class Index:
            def rank(self,q,*args,**kw):
                names={'q1':['B','C','A'],'q2':['C','D','A']}.get(q,[])
                return [{'doc_id':d,'score':1} for d in names]
        qs=[{'query_id':'1','split':'test','query':'q1','topic':'x','relevant_doc_ids':['A','B']},
            {'query_id':'2','split':'test','query':'q2','topic':'x','relevant_doc_ids':['D']}]
        qs += [{'query_id':'n'+str(i),'split':'negative','query':'n','topic':'x','relevant_doc_ids':[]} for i in range(3)]
        score=retrieval.evaluate(Index(),qs,'bm25')
        self.assertEqual(score['recall_at_3'],1)
        self.assertEqual(score['mrr'],.75)
        self.assertEqual(score['n_test'],2)

    def test_production_top3_matches_full_ranking(self):
        idx=EvidenceIndex()
        full=idx.rank('杨丞琳 郑州 道歉','河南媒体评杨丞琳道歉')
        top=idx.retrieve('杨丞琳 郑州 道歉','河南媒体评杨丞琳道歉')['hits']
        self.assertEqual(top,full[:3])

    def test_frozen_labels_reference_existing_docs(self):
        folder=PROJECT_ROOT/'runs/evaluation/retrieval_20261017'
        idx=EvidenceIndex(folder/'corpus.json')
        qs=json.loads((folder/'queries.json').read_text(encoding='utf-8'))
        for q in qs:
            self.assertTrue(set(q['relevant_doc_ids'])<=set(idx.documents))
        self.assertEqual(len({q['query_id'] for q in qs}),len(qs))

    def test_final_round_disables_tools_and_third_round_rejected(self):
        p=multi.TwoRoundProvider(dry=True,topic='河南媒体评杨丞琳道歉')
        for _ in range(2):
            p.complete([{'role':'user','content':'测试'}],tools=[{'type':'function'}],tag='test:step1')
        self.assertEqual(p.fake['test'].calls[-1]['tools'],0)
        with self.assertRaises(ProviderError):
            p.complete([],tag='test:step3')

    def test_request_limit_does_not_call_http(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(LLMConfig,'api_key','offline-test'):
            c=multi.SmokeClient(Path(tmp))
            c.attempts=24
            with patch.object(multi.LLMClient,'post_chat') as call:
                with self.assertRaises(multi.LLMError):
                    c.post_chat({'messages':[]})
                call.assert_not_called()

    def test_missing_numeric_output_not_counted_as_zero_error(self):
        rows=[{'config':'single','numeric_error':None,'tier_correct':False,'selected_finished':False,'failed_components':['solo'],'tokens':0},
              {'config':'single','numeric_error':.2,'tier_correct':True,'selected_finished':True,'failed_components':[],'tokens':1}]
        score=multi.summarize(rows,'single')
        self.assertEqual(score['numeric_coverage'],.5)
        self.assertEqual(score['mae'],.2)


if __name__=='__main__':
    unittest.main(verbosity=2)
