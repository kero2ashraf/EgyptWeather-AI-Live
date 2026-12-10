import unittest
from unittest.mock import patch
from test_app import app, Response

DOCS=[('LIVE','https://example.org','Cairo live temperature 20'),('H1','https://example.org','historical seasonal temperature 19'),('W1','https://example.org','weather temperature forecast'),('W2','https://example.org','rain precipitation')]
PAYLOAD={'city':'Cairo','hourly':{'Today':[{'time':'2026-12-10T12:00','temperature_2m':20}]}}
class RAGTests(unittest.TestCase):
    def run_pipeline(self,responses):
        with patch.object(app,'KEY','fake-key'),patch.object(app,'reserve_ai_call',return_value=True),patch.object(app.requests,'post',side_effect=responses) as post:
            progress={}; result=app.answer_question('Cairo','temperature',DOCS,PAYLOAD,['qwen/test:free','nvidia/test:free'],progress)
            return result,post.call_count,progress
    def test_normal_three_calls(self):
        result,n,progress=self.run_pipeline([Response('{"query":"temperature","historical":true}'),Response('20°C [LIVE]'),Response('{"approved":true,"issues":[]}')])
        self.assertEqual(n,3); self.assertTrue(app.parse_json(result[1])['approved']); self.assertIn('LIVE',[d[0] for d in result[2]]); self.assertIn('Completed',progress['stage'])
    def test_adaptive_revision(self):
        result,n,_=self.run_pipeline([Response('{"query":"temperature"}'),Response('20°C [LIVE]'),Response('{"approved":false,"missing_query":"rain"}'),Response('20°C [LIVE], rain evidence [W2]'),Response('{"approved":true}')])
        self.assertEqual(n,5); self.assertTrue(app.parse_json(result[1])['approved']); self.assertIn('W2',[d[0] for d in result[2]])
    def test_missing_citations_rejected(self):
        result,n,_=self.run_pipeline([Response('{"query":"temperature"}'),Response('20°C'),Response('{"approved":true}'),Response('20°C [W99]'),Response('{"approved":true}')]); self.assertFalse(app.parse_json(result[1])['approved'])
    def test_planner_failure_not_approved(self):
        result,n,_=self.run_pipeline([Response('invalid'),Response('invalid'),Response('20°C [LIVE]'),Response('{"approved":true}')]); self.assertFalse(app.parse_json(result[1])['approved']); self.assertEqual(n,4)
    def test_expired_budget_no_network(self):
        c=app.AgentClient(['qwen/test:free']); c.deadline=0
        with patch.object(app,'KEY','fake-key'),patch.object(app.requests,'post') as post:
            self.assertIsNone(c.call('Weather Expert','test')); post.assert_not_called()
    def test_zero_score_excluded(self):
        self.assertEqual(app.retrieve(DOCS,'unmatchableword'),[])
    def test_provider_limit_fallback(self):
        class Limited(Response):
            status_code=429; text='provider busy'
        with patch.object(app,'KEY','fake-key'),patch.object(app,'reserve_ai_call',return_value=True),patch.object(app.requests,'post',side_effect=[Limited(''),Response('ok')]) as post:
            c=app.AgentClient(['qwen/test:free','nvidia/test:free']); self.assertEqual(c.call('Weather Expert','test','qwen/'),'ok'); self.assertEqual(post.call_count,2)
if __name__=='__main__': unittest.main()
