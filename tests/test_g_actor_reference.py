import copy
import unittest

from src.design_validation.strategy_cards.common_cost_baselines import decide_g, price_g_trace
from src.design_validation.strategy_cards.g_actor_reference import verify


class GActorReferenceTests(unittest.TestCase):
    def test_current_producer_and_cost_ledger(self):
        for display, budget, loss in [(("40.0", "40.0"), 100000, 2.0),
                                      (("10.0", "90.0"), 80000, 1.5),
                                      (("100.0", "1.0"), 100000, 2.0)]:
            with self.subTest(display=display):
                actor = decide_g(*display, budget, loss, state="test-root")
                result = verify(display, budget, loss, actor, price_g_trace(actor))
                self.assertEqual(result["chosen"], actor["chosen"])
                self.assertEqual(result["status"], "PASS_TRACE_AND_COST_ARITHMETIC_ONLY")

    def test_rejects_changed_trace_and_cost(self):
        display, budget, loss = ("40.0", "40.0"), 100000, 2.0
        actor = decide_g(*display, budget, loss)
        ledger = price_g_trace(actor)
        altered = copy.deepcopy(actor)
        altered["events"][0]["output"] = "other"
        with self.assertRaises(ValueError):
            verify(display, budget, loss, altered, ledger)
        altered_ledger = copy.deepcopy(ledger)
        altered_ledger["oneSecondMemberSeconds"] = "0"
        with self.assertRaises(ValueError):
            verify(display, budget, loss, actor, altered_ledger)
        with self.assertRaises(ValueError):
            verify(("41.0", "40.0"), budget, loss, actor, ledger)

    def test_rejects_invalid_inputs_and_incomplete_trace(self):
        actor = decide_g("40.0", "40.0", 100000, 2.0)
        ledger = price_g_trace(actor)
        with self.assertRaises(ValueError):
            verify(("40", "40.0"), 100000, 2.0, actor, ledger)
        with self.assertRaises(ValueError):
            verify(("40.0", "40.0"), 0, 2.0, actor, ledger)
        truncated = copy.deepcopy(actor)
        truncated["events"].pop()
        with self.assertRaises(ValueError):
            verify(("40.0", "40.0"), 100000, 2.0, truncated, ledger)


if __name__ == "__main__":
    unittest.main()
