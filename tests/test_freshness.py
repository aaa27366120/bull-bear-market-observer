"""資料新鮮度分類：美元指數（Fed H.10）約每週更新一次，歸為週資料（有效期限 14 天）。"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import pipeline  # noqa: E402
from test_pipeline import CFG, TODAY  # noqa: E402


def feature(key_series, key, age_days):
    """建立最新一筆為 age_days 天前的日曆日序列，回傳對應特徵。"""
    end = pd.Timestamp(TODAY) - pd.Timedelta(days=age_days)
    s = pd.Series(np.linspace(100, 105, 200), index=pd.date_range(end=end, periods=200, freq="D"))
    return pipeline.compute_features({key_series: s}, CFG, TODAY)[0][key]


class DollarIsWeeklyTests(unittest.TestCase):
    def test_classification(self):
        self.assertEqual(pipeline.FREQ["dollar"], "weekly")

    def test_valid_when_seven_or_more_days_old(self):
        # 週五排程時最新一筆常是 7 天前；公布晚一天就是 8 天前，仍應有效
        for age in (3, 7, 8, 14):
            self.assertIsNotNone(feature("dollar", "broad_dollar_3m", age), msg=f"{age} 天前")

    def test_missing_after_fourteen_days(self):
        self.assertIsNone(feature("dollar", "broad_dollar_3m", 15))

    def test_daily_series_keep_the_seven_day_limit(self):
        # 對照：真正的每日序列（聯邦基金利率）8 天前就視為過舊
        self.assertIsNotNone(feature("dff", "fed_funds_3m_change", 7))
        self.assertIsNone(feature("dff", "fed_funds_3m_change", 8))


if __name__ == "__main__":
    unittest.main()
