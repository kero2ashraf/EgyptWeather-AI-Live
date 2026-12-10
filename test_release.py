import unittest
from unittest.mock import patch
from test_app import app, Response
from test_rag import DOCS, PAYLOAD

class ReleaseTests(unittest.TestCase):
    def test_focused_tomorrow(self):
        data={'daily':{'Today':{'max':20},'Tomorrow':{'max':19}},'hourly':{'Today':[{'time':'a','temperature':20}],'Tomorrow':[{'time':'b','temperature':19}]},'current':{'temperature':20}}
        out=app.focused_weather_context(data,'Predict tomorrow’s weather and temperature.')
        self.assertEqual(list(out['daily']),['Tomorrow']); self.assertNotIn('hourly',out); self.assertNotIn('current',out)
        out=app.focused_weather_context(data,'What is tomorrow hourly temperature?')
        self.assertEqual(list(out['hourly']),['Tomorrow']); self.assertEqual(out['hourly']['Tomorrow']['rows'],[['b',19]])
    def test_compare_keeps_both(self):
        data={'daily':{'Today':{},'Tomorrow':{}},'hourly':{'Today':[{'t':1}],'Tomorrow':[{'t':2}]}}
        out=app.focused_weather_context(data,'Compare today and tomorrow, including temperature, wind and rain.')
        self.assertEqual(set(out['daily']),{'Today','Tomorrow'}); self.assertNotIn('hourly',out)
    def test_draft_available_before_critic(self):
        progress={}; calls=[]
        def post(*args,**kwargs):
            calls.append(kwargs['json'])
            if len(calls)==1:return Response('{"query":"temperature","historical":true}')
            if len(calls)==2:return Response('20°C [LIVE]')
            self.assertEqual(progress['draft'],'20°C [LIVE]'); self.assertIn('critic',progress['stage'].lower()); self.assertTrue(progress['evidence']); return Response('{"approved":true}')
        with patch.object(app,'KEY','fake-key'),patch.object(app,'reserve_ai_call',return_value=True),patch.object(app.requests,'post',side_effect=post):
            result=app.answer_question('Cairo','temperature',DOCS,PAYLOAD,['qwen/test:free','nvidia/test:free'],progress)
        self.assertTrue(app.parse_json(result[1])['approved']); self.assertEqual(len(calls),3)
    def test_failed_critic_does_not_approve_draft(self):
        progress={}
        with patch.object(app,'KEY','fake-key'),patch.object(app,'reserve_ai_call',return_value=True),patch.object(app.requests,'post',side_effect=[Response('{"query":"temperature"}'),Response('20°C [LIVE]'),Response('invalid'),Response('invalid')]):
            result=app.answer_question('Cairo','temperature',DOCS,PAYLOAD,['qwen/test:free','nvidia/test:free'],progress)
        self.assertEqual(progress['draft'],'20°C [LIVE]'); self.assertIsNone(app.parse_json(result[1]))
    def test_model_priority(self):
        with patch.object(app,'KEY','fake-key'),patch.object(app,'reserve_ai_call',return_value=True),patch.object(app.requests,'post',return_value=Response('ok')) as post:
            app.AgentClient(['nvidia/nemotron-ultra:free','nvidia/nemotron-nano:free']).call('Weather Expert','test')
            self.assertEqual(post.call_args.kwargs['json']['model'],'nvidia/nemotron-nano:free')
    def test_live_gate_missing_key(self):
        with patch.object(app,'KEY',''),patch.object(app,'fetch_weather') as fetch:
            self.assertEqual(app.live_acceptance(),2); fetch.assert_not_called()
if __name__=='__main__': unittest.main()
