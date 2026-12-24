"""Which recorded cases our side answers nothing of, over transcripts whose answer is known.

Run by `coverage.py --selftest`. Every test owns its inputs; nothing here reads the repository.
"""

import unittest

import coverage


def site(name: str, *children: dict, value: str = "absent") -> dict:
    """A transcript's node of `name` observing a value of kind `value`."""
    return {"name": name, "observed": {"value": value}, "children": list(children)}


INPUTS = site("inputs", site("side", value="uint"))


class Refusals(unittest.TestCase):
    def test_a_refusal_of_one_venue_is_not_our_sides(self):
        ledger = (
            "# case\tvenue\n"
            "a\t*\trefused\tcase/made\tErr\tgap\n"
            "a\tllvmpipe\trefused\tcase/drawn\tErr\tgap\n"
            "a\t*\tdivergent\tcase/read\t1\tgap\n"
        )
        self.assertEqual(coverage.refusals(ledger), {"a": {"case/made"}})

    def test_a_refused_first_step_leaves_nothing_to_compare(self):
        root = site("case", INPUTS, site("made", value="bool"), site("drawn", value="bytes"))
        self.assertTrue(coverage.compares_nothing(root, {"case/made"}))
        self.assertFalse(coverage.compares_nothing(root, {"case/drawn"}))
        self.assertFalse(coverage.compares_nothing(root, set()))

    def test_every_answer_refused_leaves_nothing_to_compare(self):
        root = site("case", INPUTS, site("a", site("x", value="uint")), site("b", value="uint"))
        self.assertTrue(coverage.compares_nothing(root, {"case/a/x", "case/b"}))
        self.assertFalse(coverage.compares_nothing(root, {"case/a/x"}))
