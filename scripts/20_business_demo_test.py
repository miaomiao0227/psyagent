"""Small behavioral checks; actual dataset/model, all sockets blocked."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from psyagent.demo import run_workflow, save_run, route, demo_registry
from psyagent.tools import registry


class BusinessTests(unittest.TestCase):
    def setUp(self):
        self.block = patch('socket.socket', side_effect=AssertionError('网络禁止'))
        self.block.start()
        self.addCleanup(self.block.stop)

    def test_report_real_model_and_artifacts(self):
        r = run_workflow('河南媒体评杨丞琳道歉')
        self.assertEqual(r['status'], 'completed')
        p = r['outputs']['predict_sentiment']['data']
        self.assertFalse(p['in_training_set'])
        self.assertTrue(0 <= p['value'] <= 1)
        self.assertNotIn('neg_ratio', r['outputs']['get_event_profile']['data']['metrics'])
        self.assertEqual(r['api_calls'], 0)
        with tempfile.TemporaryDirectory() as t:
            save_run(r,t)
            self.assertEqual(json.loads((Path(t)/'result.json').read_text(encoding='utf-8'))['topic'],r['topic'])
            self.assertTrue((Path(t)/'index.html').is_file())

    def test_missing_model_explicit_degradation(self):
        with tempfile.TemporaryDirectory() as t:
            r = run_workflow('河南媒体评杨丞琳道歉',model_dir=t)
        self.assertEqual(r['status'],'degraded')
        self.assertFalse(r['outputs']['predict_sentiment']['ok'])
        self.assertTrue(r['outputs']['get_event_profile']['ok'])

    def test_routes_and_no_model_for_facts(self):
        self.assertEqual(route('auto','预测负面占比'),'predict')
        self.assertEqual(route('auto','综合报告'),'report')
        r=run_workflow('河南媒体评杨丞琳道歉','auto','查询评论数')
        self.assertEqual(list(r['outputs']),['get_event_profile'])

    def test_unknown_topic_and_original_registry(self):
        with self.assertRaises(ValueError):
            run_workflow('不存在的演示事件__xyz')
        self.assertNotIn('predict_sentiment',registry.names())
        t=demo_registry()
        self.assertIn('predict_sentiment', t.names())
        self.assertFalse(t.call('predict_sentiment',None,{},allowed_tools=[]).ok)


if __name__=='__main__':
    unittest.main(verbosity=2)
