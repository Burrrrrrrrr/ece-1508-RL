"""CPU regression tests for the public V3 simulator and reported account metrics."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "v3"))
import design
import engine
import fast_audit
import market
import rollout
import solver


class V3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        # One funded intraday short straddle, initially unhedged.
        cls.tape = market.generate(1, 89, "cpu")
        cls.packed = engine.pack(cls.tape)
        cls.out = rollout.Runner("fixed", None, False).collect(cls.tape, cls.packed)

    def test_fixed_wings_round_trip(self):
        audit = fast_audit.verify(self.tape, self.out)
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["managed_fills"], 1)
        self.assertEqual(audit["scheduled"], 1)
        # Two core and two wing contracts per pair, opened and closed once.
        groups = self.packed[0]["groups"]
        torch.testing.assert_close(fast_audit.turnover(self.out), 8 * groups)
        self.assertTrue((self.out["final"][:, :6] == 0).all())

    def test_corrupt_export_with_intact_ledger(self):
        changed = dict(self.out, cost_bp=self.out["cost_bp"] + 1.0)
        with self.assertRaisesRegex(AssertionError, "exported cost bp"):
            fast_audit.verify(self.tape, changed)

    def test_menu_and_joint_sizing(self):
        const, initial, rows, sizes, _ = self.packed
        s = engine.unpack(rows[0], sizes, const)
        q = initial[:, :6]
        targets, mask, _ = engine.menu(s, q, initial[:, 6])
        self.assertTrue(mask[0, 8])
        torch.testing.assert_close(targets[:, 8, 2:4], (-q[:, :2] / 2).ceil())
        self.assertFalse(mask[0, 15])  # Clearing no existing hedges duplicates HOLD.
        u = q.new_zeros(q.shape)
        target = solver.joint(s, q, u)
        torch.testing.assert_close(target, target.round())
        problem = solver.coefficients(s, q, u)
        lots = torch.stack((q, target), 1)
        hold, plan = solver.objective(problem, lots / problem.groups[:, None])[0]
        self.assertLessEqual(plan.item(), hold.item())

    def test_peak_margin_uses_only_live_minutes(self):
        # A reduction takes two short pairs down to one. The second row is
        # padding with deliberately large marks, so both masks matter.
        initial = torch.zeros(1, 11, dtype=torch.float64)
        initial[0, :2] = -2
        trace = initial.new_zeros(2, 1, 7)
        trace[:, 0, :2] = -1
        out = dict(
            initial=initial, evidence=trace, attempted=trace[..., :6],
            valid=torch.tensor([[True], [False]]), action=torch.tensor([[11], [0]]),
            final=torch.zeros_like(initial), cost_bp=initial[:, 7], net_bp=initial[:, 7],
        )
        tape = dict(
            capital=initial.new_tensor([1000]), margin=initial.new_zeros(2, 1, 6),
            fill_margin=initial.new_full((2, 1, 6), 999),
            risk_margin=initial.new_full((2, 1, 5, 6), 999),
            risk_count=torch.tensor([[5], [5]]),
        )
        tape["margin"][0, 0, :2] = 20  # 4 lots * 20 = 80
        tape["fill_margin"][0, 0, :2] = 30
        marks = tape["risk_margin"][0, 0, :, :2]
        marks[:] = 10

        def peak():
            metrics, _ = design.economics(tape, out)
            return metrics[0, 8].item()

        self.assertAlmostEqual(peak(), 0.08)  # Opening collateral.
        tape["fill_margin"][0, 0, :2] = 50
        self.assertAlmostEqual(peak(), 0.10)  # Post-fill collateral.
        marks[2, 0] = 200
        self.assertAlmostEqual(peak(), 0.21)  # Intraperiod spike, no stop.
        marks[:, 0] = initial.new_tensor([110, 120, 130, 140, 150])
        tape["risk_count"][0, 0] = 2
        self.assertAlmostEqual(peak(), 0.13)  # Last interval ends after minute 2.
        tape["risk_count"][0, 0] = 5
        for minute in range(1, 6):
            with self.subTest(stop_minute=minute):
                trace[0, 0, 6] = minute
                self.assertAlmostEqual(peak(), (110 + 10 * minute) / 1000)


if __name__ == "__main__":
    unittest.main()
