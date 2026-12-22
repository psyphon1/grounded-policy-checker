from pathlib import Path
import unittest

from grounded_checker.core import check, extract_claims, sentences

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class StubBackend:
    """Predict known labels to test orchestration without downloading models."""
    def similarities(self, claim, passages):
        return [float(len(passages) - i) for i in range(len(passages))]

    def infer(self, premise, hypothesis):
        if hypothesis == "Return shipping is free.":
            return "contradiction"
        if hypothesis == "Refunds arrive within 24 hours.":
            return "neutral"
        return "entailment"


class CheckerTests(unittest.TestCase):
    def test_coordinated_claims(self):
        self.assertEqual(
            extract_claims("Refunds go to the original card and arrive within 24 hours."),
            ["Refunds go to the original card.", "Refunds arrive within 24 hours."],
        )
        self.assertEqual(
            extract_claims("Customers can return items and receive free shipping."),
            ["Customers can return items.", "Customers can receive free shipping."],
        )
        self.assertEqual(
            extract_claims("Returns are accepted within 30 days, but shipping is not free."),
            ["Returns are accepted within 30 days.", "Shipping is not free."],
        )

    def test_object_list_is_preserved(self):
        self.assertEqual(extract_claims("Customers can return shoes and jackets."),
                         ["Customers can return shoes and jackets."])

    def test_conditional_scope_is_preserved(self):
        sentence = "Customers can return items only if unopened and receive a refund."
        self.assertEqual(extract_claims(sentence), [sentence])

    def test_three_examples(self):
        policy = (EXAMPLES / "policy.txt").read_text()
        expected = {
            "supported": ["supported"],
            "unsupported": ["unsupported"],
            "mixed": ["supported", "contradicted"],
        }
        for name, verdicts in expected.items():
            with self.subTest(name=name):
                answer = (EXAMPLES / f"{name}.txt").read_text()
                results = check(policy, answer, StubBackend())
                self.assertEqual([r.verdict for r in results], verdicts)

    def test_empty_reference(self):
        results = check("", "Refunds are instant.", StubBackend())
        self.assertEqual(results[0].verdict, "unsupported")
        self.assertIsNone(results[0].evidence)

    def test_conflicting_predictions_require_review(self):
        class Conflicting(StubBackend):
            def infer(self, premise, hypothesis):
                return "contradiction" if "First." in premise else "entailment"

        results = check("First. Second. Third. Fourth.", "Claim.", Conflicting(), 3)
        self.assertEqual(results[0].verdict, "needs_review")

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            check("Policy.", "Claim.", StubBackend(), 0)

    def test_sentence_split(self):
        self.assertEqual(sentences("One. Two!\nThree?"), ["One.", "Two!", "Three?"])


if __name__ == "__main__":
    unittest.main()
