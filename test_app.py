"""Offline smoke tests. Run: python -m unittest -v test_app"""
import unittest, tempfile, sys, types, re, subprocess, shutil
from pathlib import Path
from unittest.mock import patch
# Core functions are testable without Streamlit installed; no UI test implied.
try:
    import streamlit
except ImportError:
    stub=types.ModuleType('streamlit')
    stub.cache_data=stub.cache_resource=lambda **kwargs: lambda f:f
    sys.modules['streamlit']=stub
import app
# Offline tests must never use real keys or production quota state.
import atexit
_offline_runtime=tempfile.TemporaryDirectory()
atexit.register(_offline_runtime.cleanup)
app.DATA_DIR=Path(_offline_runtime.name)
app.KEY=app.GROQ_KEY=app.GEMINI_KEY=""
import numpy as np
import pandas as pd

class Response:
    status_code=200
    text=''
    def __init__(self, content, finish='stop'):
        self.content=content; self.finish=finish
    def json(self):
        return {'choices':[{'message':{'content':self.content},'finish_reason':self.finish}], 'usage':{'cost':0,'total_tokens':20}}

class Tests(unittest.TestCase):
    def test_quota(self):
        with tempfile.TemporaryDirectory() as d, patch.object(app,'DATA_DIR',Path(d)), patch.object(app,'DAILY_LIMIT',2):
            self.assertTrue(app.reserve_ai_call()); self.assertTrue(app.reserve_ai_call()); self.assertFalse(app.reserve_ai_call())
    def test_empty_retry(self):
        with patch.object(app,'KEY','fake-key'), patch.object(app,'reserve_ai_call',return_value=True), patch.object(app.requests,'post',side_effect=[Response('', 'length'),Response('Forecast answer')]):
            c=app.AgentClient(['nvidia/test:free']); self.assertEqual(c.call('Weather Expert','question'),'Forecast answer'); self.assertEqual(len(c.trace),2)
    def test_quota_blocks_network(self):
        with patch.object(app,'KEY','fake-key'), patch.object(app,'reserve_ai_call',return_value=False), patch.object(app.requests,'post') as post:
            c=app.AgentClient(['nvidia/test:free']); self.assertIsNone(c.call('Weather Expert','question')); post.assert_not_called()
    def test_paid_model_filtered(self):
        self.assertEqual(app.AgentClient(['a:free','a','openrouter/free']).models,['a:free'])
    def test_ml(self):
        t=pd.date_range('2025-01-01',periods=2400,freq='h'); y=20+5*np.sin(np.arange(len(t))*2*np.pi/24)
        hist=pd.DataFrame({'time':t,'temperature_2m':y}); m,metrics=app.train_forecasting_model('Cairo','2025-05-01',1,hist)
        self.assertLess(metrics['ML MAE'],.1)
        pred=app.prediction_agent(hist,hist,m,t[-1].date(),metrics); self.assertEqual(len(pred),24); self.assertTrue(np.isfinite(pred.ML_temperature).all())
    def test_clock_script(self):
        if not shutil.which('node'): self.skipTest('Node not available')
        script=re.search(r'<script>(.*?)</script>',app.CLOCK_HTML,re.S).group(1)
        harness="""const assert=require('node:assert/strict'); const elements={clock:{},date:{}}; let callback; global.document={getElementById:(k)=>elements[k],addEventListener:()=>{}}; global.setInterval=(f)=>{callback=f}; const RealDate=Date; let ms=RealDate.parse('2026-12-10T12:36:25Z'); global.Date=class extends RealDate{constructor(){super(ms)}};\n"""
        harness+=script+"\nassert.equal(elements.clock.textContent,'14:36:25'); ms+=1000; callback(); assert.equal(elements.clock.textContent,'14:36:26'); ms=RealDate.parse('2026-12-10T22:00:00Z'); callback(); assert.equal(elements.clock.textContent,'00:00:00'); assert.match(elements.date.textContent,/11 December/);"
        subprocess.run(['node','-e',harness],check=True,capture_output=True)
    def test_hourly_sync(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo
        part=pd.DataFrame({'time':pd.to_datetime(['2026-12-10 14:00','2026-12-10 15:00']),'temperature_2m':[20,19]})
        tz=ZoneInfo('Africa/Cairo')
        self.assertEqual(app.hourly_now(part,datetime(2026,12,10,14,59,59,tzinfo=tz)).temperature_2m,20)
        self.assertEqual(app.hourly_now(part,datetime(2026,12,10,15,0,tzinfo=tz)).temperature_2m,19)
        self.assertIsNone(app.hourly_now(part,datetime(2026,12,10,16,0,tzinfo=tz)))
    def test_snapshot_roundtrip_and_rollover(self):
        from datetime import date,datetime
        from zoneinfo import ZoneInfo
        with tempfile.TemporaryDirectory() as d, patch.object(app,'DATA_DIR',Path(d)):
            live=pd.DataFrame({'time':pd.to_datetime(['2026-12-10 23:00','2026-12-11 00:00']),'temperature_2m':[12,11]})
            fetched='2026-12-10T23:59:00+02:00'
            app.publish_snapshot('Cairo',live,{'temperature_2m':12},fetched)
            result,current,stamp=app.read_snapshot('Cairo',date(2026,12,10))
            self.assertEqual(result.temperature_2m.tolist(),[12,11]); self.assertEqual(stamp,fetched)
            self.assertEqual(app.snapshot_age(stamp,datetime(2026,12,11,0,0,tzinfo=ZoneInfo('Africa/Cairo'))),60)
            with self.assertRaises(ValueError): app.read_snapshot('Cairo',date(2026,12,11))
    def test_worker_retains_last_good_snapshot(self):
        with tempfile.TemporaryDirectory() as d, patch.object(app,'DATA_DIR',Path(d)), patch.object(app,'CITIES',{'Cairo':(30,31)}):
            live=pd.DataFrame({'time':pd.to_datetime(['2026-12-10 23:00','2026-12-11 00:00']),'temperature_2m':[12,11]})
            with patch.object(app,'fetch_weather',return_value=(live,{},'2026-12-10T23:59:00+02:00')):
                self.assertEqual(app.worker_once(),1)
            prior=app.snapshot_path('Cairo').read_bytes()
            with patch.object(app,'fetch_weather',side_effect=RuntimeError('offline')):
                self.assertEqual(app.worker_once(),0)
            self.assertEqual(app.snapshot_path('Cairo').read_bytes(),prior)
    def test_background_pool_bounded(self):
        from threading import Event
        started=Event(); release=Event(); pool=app.AIJobPool(1)
        def work():
            started.set(); release.wait(3); return 42
        try:
            future=pool.submit(work)
            self.assertTrue(started.wait(1)); self.assertFalse(future.done())
            self.assertIsNone(pool.submit(lambda: 99))
            release.set(); self.assertEqual(future.result(timeout=3),42)
        finally:
            release.set(); pool.executor.shutdown(wait=True)
    def test_valid_time_staleness(self):
        from datetime import datetime,timedelta
        from zoneinfo import ZoneInfo
        now=datetime(2026,12,10,15,0,tzinfo=ZoneInfo('Africa/Cairo'))
        self.assertFalse(app.snapshot_is_stale(now.isoformat(),{'time':'2026-12-10T14:45'},now))
        self.assertTrue(app.snapshot_is_stale(now.isoformat(),{'time':'2026-12-10T10:00'},now))
        self.assertTrue(app.snapshot_is_stale(now.isoformat(),{},now))
    def test_unexpected_model(self):
        class Wrong(Response):
            def json(self):
                return dict(super().json(),model='other/paid')
        with patch.object(app,'KEY','fake-key'),patch.object(app,'reserve_ai_call',return_value=True),patch.object(app.requests,'post',return_value=Wrong('answer')) as post:
            c=app.AgentClient(['nvidia/test:free']); self.assertIsNone(c.call('Weather Expert','question')); self.assertTrue(c.blocked); self.assertEqual(post.call_count,1)
    def test_job_failure_returns_trace(self):
        with patch.object(app,'answer_question',side_effect=ValueError('failure')):
            result=app.execute_ai_job('Cairo','question',[],{},[])
            self.assertIsNone(result[0]); self.assertEqual(result[3][0]['status'],'ValueError')
if __name__=='__main__': unittest.main()
