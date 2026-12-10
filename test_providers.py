import unittest,tempfile,time
from pathlib import Path
from unittest.mock import patch
from test_app import app,Response
from test_rag import DOCS,PAYLOAD
class Limited(Response):
    status_code=429
    text='Rate limit exceeded: free-models-per-day'
    headers={'X-RateLimit-Reset':str(int((time.time()+3600)*1000))}
class Providers(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        for name,value in [('DATA_DIR',Path(self.tmp.name)),('KEY','or-secret'),('GROQ_KEY','groq-secret'),('GEMINI_KEY','gem-secret')]:
            p=patch.object(app,name,value); p.start(); self.addCleanup(p.stop)
    def test_openrouter_daily_limit_does_not_block_groq(self):
        # Force OpenRouter first; other role then falls back without resetting quota.
        c=app.AgentClient(['nvidia/test:free']);
        with patch.object(app.requests,'post',return_value=Limited('')):
            self.assertIsNone(c.call('Weather Expert','question'))
        self.assertFalse(c.blocked); self.assertFalse(app.provider_ready('openrouter'))
        c.models.append('groq|openai/gpt-oss-20b')
        with patch.object(app.requests,'post',return_value=Response('ok')) as post:
            self.assertEqual(c.call('Weather Expert','question'),'ok'); self.assertEqual(post.call_count,1); self.assertIn('api.groq.com',post.call_args.args[0])
    def test_groq_failure_gemini_fallback(self):
        c=app.AgentClient(['groq|openai/gpt-oss-20b','gemini|gemini-3.1-flash-lite','nvidia/test:free'])
        with patch.object(app.requests,'post',side_effect=[Limited(''),Response('ok')]) as post:
            self.assertEqual(c.call('Weather Expert','question'),'ok'); self.assertEqual(post.call_count,2)
            self.assertIn('googleapis.com',post.call_args.args[0]); self.assertNotIn('provider',post.call_args.kwargs['json'])
        self.assertFalse(app.provider_ready('groq')); self.assertTrue(app.provider_ready('gemini'))
    def test_full_pipeline_cross_provider(self):
        with patch.object(app.requests,'post',side_effect=[Response('{"query":"temperature"}'),Response('20°C [LIVE]'),Response('{"approved":true}')]) as post:
            result=app.answer_question('Cairo','temperature',DOCS,PAYLOAD,['groq|openai/gpt-oss-20b','gemini|gemini-3.1-flash-lite'])
            self.assertTrue(app.parse_json(result[1])['approved']); self.assertEqual(post.call_count,3)
            self.assertIn('googleapis.com',post.call_args.args[0]); self.assertEqual(result[3][-1]['provider'],'gemini')
    def test_independent_quota(self):
        with patch.object(app,'PROVIDER_LIMITS',{'groq':1,'gemini':1}):
            self.assertTrue(app.reserve_provider('groq')); self.assertFalse(app.reserve_provider('groq')); self.assertTrue(app.reserve_provider('gemini'))
    def test_discovery_failure(self):
        with patch.object(app,'discover_openrouter_models',side_effect=app.requests.ConnectionError()):
            self.assertIn('groq|openai/gpt-oss-20b',app.discover_free_models())
    def test_redaction(self):
        self.assertEqual(app.safe_error('or-secret groq-secret gem-secret'),'[REDACTED] [REDACTED] [REDACTED]')
    def test_allowlist(self):
        self.assertEqual(app.AgentClient(['groq|random','gemini|paid','openrouter/free']).models,[])
    def test_local_openrouter_limit_fallback(self):
        c=app.AgentClient(['groq|openai/gpt-oss-20b','nvidia/test:free']); c.disabled.add('groq')
        with patch.object(app,'reserve_ai_call',return_value=False): self.assertIsNone(c.call('Weather Expert','test'))
        c.disabled.remove('groq')
        with patch.object(app.requests,'post',return_value=Response('ok')): self.assertEqual(c.call('Weather Expert','test'),'ok')
