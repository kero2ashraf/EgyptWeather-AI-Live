"""Offline tests of the actual pure functions in app.py, without Streamlit or API keys."""
import ast, math, unittest
from pathlib import Path
from datetime import datetime, date
import pandas as pd

source=ast.parse(Path(__file__).with_name('app.py').read_text())
selected=[n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='decision_windows' or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('DECISION_FIELDS','DECISION_PROFILES','TZ') for t in n.targets)]
ns={'pd':pd,'math':math}; exec(compile(ast.Module(body=selected,type_ignores=[]),'app.py','exec'),ns)
run=ns['decision_windows']; limits=(15,32,25,30,2); day=date(2026,12,11)
class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({'time':pd.date_range(str(day),periods=24,freq='h'),'temperature_2m':22.,'wind_speed_10m':10.,'precipitation_probability':5.,'precipitation':0.,'weather_code':0})
        self.now=datetime(2026,12,11,10,15)
    def run_case(self,**kw): return run(self.df,self.now,day,limits,**kw)
    def test_future_only(self):
        r=self.run_case(); self.assertEqual(r['windows'][0]['start'],'2026-12-11T11:00:00'); self.assertEqual(len(r['hours']),13)
    def test_nonoverlap(self):
        ws=self.run_case()['windows']; self.assertEqual(len(ws),3); self.assertTrue(all(a['end']<=b['start'] for a,b in zip(ws,ws[1:])))
    def test_stale(self): self.assertEqual(self.run_case(stale=True)['status'],'stale')
    def test_missing_column(self):
        self.df=self.df.drop(columns='weather_code'); self.assertEqual(self.run_case()['status'],'missing')
    def test_missing_hour(self):
        self.df=self.df.drop(index=11); self.assertEqual(self.run_case()['hours'][0]['status'],'unknown'); self.assertEqual(self.run_case()['windows'][0]['start'][11:16],'12:00')
    def test_nan(self):
        self.df.loc[11,'wind_speed_10m']=float('nan'); self.assertEqual(self.run_case()['hours'][0]['status'],'unknown')
    def test_storm(self):
        self.df['weather_code']=95; self.assertEqual(self.run_case()['status'],'no_match')
    def test_rain(self):
        self.df['precipitation']=.1; self.assertEqual(self.run_case()['status'],'no_match')
    def test_wind(self):
        self.df['wind_speed_10m']=26; self.assertEqual(self.run_case()['status'],'no_match')
    def test_temp(self):
        self.df['temperature_2m']=33; self.assertEqual(self.run_case()['status'],'no_match')
    def test_rain_probability(self):
        self.df['precipitation_probability']=31; self.assertEqual(self.run_case()['status'],'no_match')
    def test_no_hours(self):
        self.now=datetime(2026,12,11,23,30); self.assertEqual(self.run_case()['status'],'no_future_hours')
    def test_incomplete(self):
        self.df['weather_code']=float('nan'); self.assertEqual(self.run_case()['status'],'incomplete')
    def test_duplicate(self):
        self.df=pd.concat([self.df,self.df.iloc[[11]]]); self.assertEqual(self.run_case()['hours'][0]['status'],'unknown')
    def test_preferred_lower_rain(self):
        self.df.loc[18:19,'precipitation_probability']=0; self.assertEqual(self.run_case()['windows'][0]['start'][11:16],'18:00')
    def test_invalid_limits(self):
        with self.assertRaises(ValueError): run(self.df,self.now,day,(32,15,25,30,2))
    def test_midnight(self):
        self.now=datetime(2026,12,11,22); self.assertEqual(self.run_case()['windows'][0]['end'],'2026-12-12T00:00:00')
if __name__=='__main__': unittest.main()
