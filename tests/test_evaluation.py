"""A resumed evaluation must never silently mix test blocks from different fits."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "v3"))
import final


class EvaluationCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        weights = self.root / "weights"
        weights.mkdir()
        for step in (32, 64, 512):
            (weights / f"11_{step:03}.pt").write_bytes(str(step).encode())

    def identity(self, step=32, width=16):
        plan = {"eval_batch": width, "test": [[3500000, 12]]}
        return final.evaluation_id(self.root, plan, [0.0003, 1], {11: {"j": step}})

    def test_selection_protocol_and_replaced_weights(self):
        original = self.identity()
        self.assertEqual(original, self.identity())
        self.assertNotEqual(original, self.identity(step=64))
        self.assertNotEqual(original, self.identity(width=32))
        for step in (32, 512):
            path = self.root / "weights" / f"11_{step:03}.pt"
            previous = path.read_bytes()
            path.write_bytes(b"another fit")
            self.assertNotEqual(original, self.identity())
            path.write_bytes(previous)

    def test_only_matching_block_is_reused(self):
        path, audit = self.root / "3500000.npz", self.root / "3500000.json"
        signature = dict(run_id=self.identity(), block=3500000, kept=12, generated=16)
        path.write_bytes(b"test block")
        final.save(audit, dict(block=3500000, kept=12))
        self.assertFalse(final.reusable_block(path, audit, signature))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        final.save(audit, dict(**signature, data_sha256=digest))
        self.assertTrue(final.reusable_block(path, audit, signature))
        for changed in (dict(run_id=self.identity(step=64)), dict(kept=9), dict(block=3500001)):
            self.assertFalse(final.reusable_block(path, audit, signature | changed))
        path.write_bytes(b"unrelated block")
        self.assertFalse(final.reusable_block(path, audit, signature))


if __name__ == "__main__":
    unittest.main()
