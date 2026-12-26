"""Which recorded cases our side answers nothing of, over transcripts whose answer is known.

Run by `coverage.py --selftest`. Every test owns its inputs; nothing here reads the repository.
"""

import unittest

import coverage


def site(name: str, *children: dict, value: str = "absent") -> dict:
    """A transcript's node of `name` observing a value of kind `value`."""
    return {"name": name, "observed": {"value": value}, "children": list(children)}


class SharedRuns(unittest.TestCase):
    """What a case module calls of the side through a type of the suite's own."""

    TEXT = """
        impl Bench<'_> {
            pub fn words(&mut self) -> Handle { self.buffer() }
            pub fn buffer(&mut self) -> Handle { self.make(|side| side.buffer()) }
            pub fn heap(&mut self) -> Handle { self.make(|side| side.heap()) }
            pub fn image(&mut self, image: Image) -> Handle {
                match image {
                    Image::Flat => side.texture(),
                    Image::View => side.texture_view(),
                }
            }
            fn run(&mut self) {
                if let Some(loaded) = self.loaded { side.library_loading(loaded); }
                match (&row.linked, 1) {
                    (Some(linked), _) => side.pipeline_linking(linked),
                    (None, _) => side.pipeline(),
                }
            }
        }
    """
    SIDE = ["buffer", "heap", "texture", "texture_view", "library_loading", "pipeline_linking", "pipeline"]

    def run_of(self, by_name: bool) -> coverage.SharedRun:
        return coverage.SharedRun(self.TEXT, self.SIDE, {"Image"}, r"\bscene::[^;]*\bBench\b", by_name)

    def test_a_module_calls_what_the_methods_it_names_call(self):
        run = self.run_of(True)
        module = "use crate::scene::{Bench, Scene}; fn a(b: &mut Bench) { b.words(); b.image(x); }"
        self.assertEqual(run.asked(module, {"Image::View"}), {"buffer", "texture_view"})
        self.assertEqual(run.asked("use crate::other::Bench; b.words();", set()), set())

    def test_a_run_the_module_never_calls_counts_whole_but_for_what_a_row_may_leave_out(self):
        run = self.run_of(False)
        module = "use crate::scene::Bench;"
        self.assertEqual(run.asked(module, {"Image::Flat"}), {"buffer", "heap", "texture", "pipeline"})

    def test_a_module_metal_ran_without_an_item_is_named(self):
        families = {
            "seen": {"ran": ["a"]},
            "unseen": {"ran": ["b"]},
            "carried": {"ran": []},
        }
        self.assertEqual(coverage.uncredited(families, {"seen"}), ["unseen"])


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
