"""The shading language's axis over fixtures whose answer is known.

`coverage.py --selftest` runs these. The axis reads low where it fails to match, so each test builds
the module, the recording and the table it reads.
"""

import json
import tempfile
import unittest
from pathlib import Path

import intrinsics

MODULE = """
define void @first(i32 %0) {
  %1 = call float @air.sin.f32(float 1.0)
  call void @helper()
  ret void
}

define internal void @helper() {
  %1 = call float @air.cos.f32(float 1.0)
  ret void
}

define void @second() {
  %1 = call half @air.sin.f16(half 1.0)
  ret void
}

declare float @air.tan.f32(float)
"""

NAMES = ("air.cos.f32", "air.sin.f16", "air.sin.f32", "air.tan.f32")


class TheLanguagesFunctions(unittest.TestCase):
    """What a case runs of the compiler's library, and what stands without one."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for folder in (f"{intrinsics.FIXTURES}/engine", intrinsics.RECORDINGS):
            (self.root / folder).mkdir(parents=True)
        (self.root / intrinsics.FIXTURES / "engine/m.ll").write_text(MODULE)
        table = self.root / "table.tsv"
        table.write_text("# name\tfunctions\n" + "".join(f"{one}\tof\n" for one in NAMES))
        shipped, intrinsics.TABLE = intrinsics.TABLE, table
        self.addCleanup(setattr, intrinsics, "TABLE", shipped)

    def record(self, entry: str | None, provenance: str = intrinsics.RAN) -> None:
        said = {
            "answers": [{"provenance": provenance}],
            "shaders": [{"fixture": "m.ll", "entry": entry}],
        }
        (self.root / intrinsics.RECORDINGS / "case.json").write_text(json.dumps(said))

    def test_a_case_holds_what_its_function_and_that_one_s_callees_call(self):
        self.record("first")
        held = intrinsics.inventory(self.root, {})
        self.assertEqual(["air.cos.f32", "air.sin.f32"], held["held"])
        self.assertEqual(["air.sin.f16", "air.tan.f32"], held["left"])

    def test_a_draw_s_functions_are_read_apart(self):
        self.record("first+second")
        self.assertEqual(["air.tan.f32"], intrinsics.inventory(self.root, {})["left"])

    def test_a_declaration_nothing_calls_is_not_held(self):
        self.record(None)
        self.assertEqual(["air.tan.f32"], intrinsics.inventory(self.root, {})["left"])

    def test_a_recording_metal_did_not_run_holds_nothing(self):
        self.record("first", "stated")
        self.assertEqual([], intrinsics.inventory(self.root, {})["held"])

    def test_a_word_takes_a_name_out_of_what_is_left(self):
        self.record("first+second")
        row = ("gap", "not built", "docs/REFUSALS.md")
        self.assertEqual([], intrinsics.inventory(self.root, {"air.tan.f32": row})["left"])

    def test_a_word_for_a_name_a_case_runs_is_refused(self):
        self.record("first")
        row = ("gap", "not built", "docs/REFUSALS.md")
        with self.assertRaisesRegex(SystemExit, "but a case runs it"):
            intrinsics.inventory(self.root, {"air.sin.f32": row})

    def test_a_word_for_a_name_no_overload_calls_is_refused(self):
        self.record("first")
        row = ("host", "it needs another GPU", "-")
        with self.assertRaisesRegex(SystemExit, "which metal_intrinsics.tsv does not"):
            intrinsics.inventory(self.root, {"air.sun.f32": row})


if __name__ == "__main__":
    unittest.main()
