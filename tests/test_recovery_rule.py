"""復原確認：必須含「壓力區塊回落」（2026-11 回測後採用）。"""

import os
import sys
import unittest

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import scoring  # noqa: E402

with open(os.path.join(ROOT, "config", "indicators.yml"), encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

T, F, N = True, False, None


class RecoveryRuleTests(unittest.TestCase):
    def tp(self, conds, pre=True, cfg=CFG):
        return scoring.turning_point_flag(cfg, pre, conds)

    def test_config_requires_stress_block_drop(self):
        self.assertTrue(CFG["flags"]["turning_point"]["require_stress_block_drop"])

    def test_three_of_four_without_block_drop_is_not_met(self):
        # 條件 2 不成立：即使其他三項都成立也不算
        r = self.tp([T, F, T, T])
        self.assertEqual(r["state"], "not_met")
        self.assertEqual(r["met_count"], 3)

    def test_three_of_four_with_block_drop_is_met(self):
        self.assertEqual(self.tp([T, T, T, F])["state"], "met")
        self.assertEqual(self.tp([F, T, T, T])["state"], "met")
        self.assertEqual(self.tp([T, T, F, T])["state"], "met")

    def test_unknown_block_drop_cannot_be_confirmed(self):
        # 條件 2 無法判斷：不能確認，也不能說不成立
        r = self.tp([T, N, T, T])
        self.assertEqual(r["state"], "insufficient")

    def test_fewer_than_three_known_is_still_insufficient(self):
        self.assertEqual(self.tp([T, T, N, N])["state"], "insufficient")

    def test_precondition_still_applies(self):
        self.assertEqual(self.tp([T, T, T, T], pre=False)["state"], "not_evaluated")
        self.assertEqual(self.tp([T, T, T, T], pre=None)["state"], "insufficient")

    def test_rule_can_be_switched_off_in_config(self):
        cfg = {"flags": {"turning_point": {**CFG["flags"]["turning_point"], "require_stress_block_drop": False}}}
        self.assertEqual(self.tp([T, F, T, T], cfg=cfg)["state"], "met")

    def test_missing_key_defaults_to_not_required(self):
        tp = {k: v for k, v in CFG["flags"]["turning_point"].items() if k != "require_stress_block_drop"}
        self.assertEqual(self.tp([T, F, T, T], cfg={"flags": {"turning_point": tp}})["state"], "met")


if __name__ == "__main__":
    unittest.main()
