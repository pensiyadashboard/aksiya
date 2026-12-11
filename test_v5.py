import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
import scanner
import bot
from analysis_v5 import fundamental_v5, technical_v5, historical_v5, halal_status

class TestV5(unittest.TestCase):
    def sample(self):
        c=np.linspace(100,160,300)
        return pd.DataFrame(dict(Open=c,High=c+1,Low=c-1,Close=c,Volume=2000000),index=pd.bdate_range("2020-01-01",periods=300))
    def test_rsi_rising(self):
        self.assertEqual(scanner.compute_indicators(self.sample()).RSI14.iloc[-1],100)
    def test_missing_fundamental(self):
        self.assertEqual(fundamental_v5(SimpleNamespace(extra={},raw_sector="",debt_to_equity=None)),(0,0))
    def test_technical_bounds_and_no_future(self):
        df=self.sample()
        ind=scanner.compute_indicators(df)
        rs=pd.Series(4.,index=df.index)
        score=technical_v5(ind,rs,scanner.dist_52w_series(ind))
        self.assertTrue(score.between(0,100).all())
        short=scanner.compute_indicators(df.iloc[:280])
        self.assertAlmostEqual(score.iloc[279],technical_v5(short,rs.iloc[:280],scanner.dist_52w_series(short)).iloc[-1])
    def test_auth_callback(self):
        self.assertFalse(bot.is_allowed(1,1,set()))
        self.assertIsNone(bot.parse_buy_callback("buy:ABC:nan:10:20:1"))
        self.assertIsNone(bot.parse_buy_callback("buy:ABC:10:12:20:1"))
    def test_no_signals(self):
        ind=scanner.compute_indicators(self.sample())
        self.assertEqual(historical_v5(ind,pd.Series(0,index=ind.index)),(0.,0.,0))
    def test_halal_unknown(self):
        with patch.dict("os.environ",{"HALAL_VERIFIED_JSON":"{}"}):
            self.assertEqual(halal_status("ABC"),"Noma’lum")
    def test_no_fallback(self):
        with patch.object(scanner,"SCORING_MODE","v5"):
            c=SimpleNamespace(total_score=99,signal="KUZATUV",shares=0)
            self.assertEqual(scanner.select_diversified_top([c]),[])

if __name__=="__main__": unittest.main()
