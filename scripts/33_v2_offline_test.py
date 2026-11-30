"""Behavioral checks for collaboration, isolated quotas, hybrid ranking and splits."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from psyagent.config import PROJECT_ROOT
from psyagent.collaboration import RequestPool,CollaborativePredictor,validate_prediction,canonical_prediction
from psyagent.hybrid_rag import HybridIndex

PRIOR={'P25':.1,'P75':.3}


class ScriptedSession:
    def __init__(self,revise=False):
        self.calls=[]
        self.revise=revise
    def call(self,stage,system,data):
        self.calls.append((stage,data))
        if stage=='structure':
            return {'observations':['评论数100'],'hypothesis':.2,'limitations':['无标签']}
        if stage=='counterevidence':
            assert 'structure' not in data
            return {'alternatives':['热度不等于负面'],'hypothesis':.2,'limitations':['无标签']}
        if stage in ('review','self_review'):
            return {'approved':not self.revise,'issues':['需要澄清预测'] if self.revise else []}
        return {'answer':'估计，不是真值','prediction':{'neg_ratio':.2,'tier':'mid','confidence':'low'},
                'evidence':['评论数100'],'limitations':['结构侧证']}


class V2Tests(unittest.TestCase):
    def setUp(self):
        p=patch('socket.socket',side_effect=AssertionError('测试禁止网络'))
        p.start()
        self.addCleanup(p.stop)
    def packet(self):
        return {'packet':{'topic':'测试','facts':{'n_comments':100},'prior':{'quantiles':PRIOR}},'revised':False}
    def test_collaborators_share_findings_and_critic(self):
        session=ScriptedSession()
        result=CollaborativePredictor(session).graph('collaborative').invoke(self.packet())
        self.assertEqual(result['status'],'completed')
        draft_data=next(data for stage,data in session.calls if stage=='draft')
        self.assertIn('structure',draft_data)
        self.assertIn('counterevidence',draft_data)
        self.assertEqual([s for s,d in session.calls],['structure','counterevidence','draft','review'])
    def test_self_review_and_conditional_revision(self):
        session=ScriptedSession(revise=True)
        result=CollaborativePredictor(session).graph('single_self_review').invoke(self.packet())
        self.assertEqual(result['status'],'completed_with_revision')
        self.assertEqual([s for s,d in session.calls],['draft','self_review','revision'])
    def test_single_does_not_access_other_roles(self):
        session=ScriptedSession()
        CollaborativePredictor(session).graph('single').invoke(self.packet())
        self.assertEqual([s for s,d in session.calls],['draft'])
    def test_token_allocations_are_not_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool=RequestPool(tmp,{'A':{'max_calls':1,'max_tokens':100},'B':{'max_calls':1,'max_tokens':100}})
            pool.groups['A']['tokens']=100
            with self.assertRaises(RuntimeError):
                pool.before('A')
            pool.before('B',90)
            self.assertEqual(pool.groups['B']['attempts'],1)
    def test_insufficient_preflight_does_not_issue_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool=RequestPool(tmp,{'A':{'max_calls':2,'max_tokens':100}})
            with self.assertRaises(RuntimeError):
                pool.before('A',101)
            self.assertEqual(pool.groups['A']['attempts'],0)
    def test_numeric_and_tier_contract(self):
        good=ScriptedSession().call('draft','',{})
        self.assertEqual(validate_prediction(good,PRIOR),good)
        good['prediction']['tier']='high'
        with self.assertRaises(ValueError):
            validate_prediction(good,PRIOR)
    def test_tier_projection_preserves_original_prediction_and_audit(self):
        obj=ScriptedSession().call('draft','',{})
        obj['prediction']['tier']='high'
        normalized=canonical_prediction(obj,PRIOR)
        self.assertEqual(normalized['prediction']['neg_ratio'],.2)
        self.assertEqual(normalized['prediction']['tier'],'mid')
        self.assertEqual(obj['prediction']['tier'],'high')
        self.assertEqual(normalized['protocol_normalization']['model_reported_tier'],'high')
        obj['prediction']['neg_ratio']=True
        with self.assertRaises(ValueError):
            canonical_prediction(obj,PRIOR)
    def test_event_disjoint_split_and_frozen_sources(self):
        folder=PROJECT_ROOT/'runs/evaluation/retrieval_v2_20261017'
        m=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        self.assertFalse(set(m['dev_events'])&set(m['test_events']))
        self.assertEqual(len(m['events']),20)
        self.assertGreaterEqual(m['documents'],100)
    def test_hybrid_respects_event_and_time_filter(self):
        folder=PROJECT_ROOT/'runs/evaluation/retrieval_v2_20261017'
        index=HybridIndex(folder/'corpus.json')
        topic=index.lexical.chunks[0]['topic']
        # Lexical branch does not load or download the vector model.
        hits=index.rank('评论',topic=topic,method='bm25')
        self.assertTrue(hits)
        self.assertTrue(all(h['topic']==topic for h in hits))
        self.assertEqual(index.rank('评论',topic=topic,as_of='1900-01-01',method='bm25'),[])


if __name__=='__main__':
    unittest.main(verbosity=2)
