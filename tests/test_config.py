"""設定檔中經回測校準的門檻（2026-11）。這些值改動時，請先看 backtest/report.md。"""

import os
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "config", "indicators.yml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


class CalibratedThresholdTests(unittest.TestCase):
    def test_gold_equity_red_vix_is_35(self):
        self.assertEqual(CFG["flags"]["gold_equity_drop"]["red_if_any"]["vix_min"], 35)

    def test_recovery_confirmation_precondition_is_80(self):
        # 前提 B>=60 時，2008 年有 8 段發生在低點之前；改 80 後降為 4 段，兩次危機的低點後成立日期不變
        self.assertEqual(CFG["flags"]["turning_point"]["precondition_stress_min"], 80)

    def test_recovery_confirmation_still_needs_three_of_four(self):
        self.assertEqual(CFG["flags"]["turning_point"]["required_conditions"], 3)


if __name__ == "__main__":
    unittest.main()
