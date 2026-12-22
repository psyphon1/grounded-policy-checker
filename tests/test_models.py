"""Optional integration test. Requires the model dependencies and weights."""
import os
from pathlib import Path
import unittest

from grounded_checker.core import check


@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1", "set RUN_MODEL_TESTS=1")
class ModelTests(unittest.TestCase):
    def test_examples(self):
        from grounded_checker.models import LocalModels

        backend = LocalModels()
        examples = Path(__file__).resolve().parents[1] / "examples"
        policy = (examples / "policy.txt").read_text(encoding="utf-8")
        for name, expected in {
            "supported": ["supported"],
            "unsupported": ["unsupported"],
            "mixed": ["supported", "contradicted"],
        }.items():
            with self.subTest(name=name):
                answer = (examples / f"{name}.txt").read_text(encoding="utf-8")
                self.assertEqual([r.verdict for r in check(policy, answer, backend)], expected)
