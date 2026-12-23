"""The matrix's reading of job output and its rules, on inputs whose answers are known.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/matrix

The job output below is nextest's own layout (0.9.140 and 0.9.151 print it alike): status lines,
the summary, then each test's captured output, indented, after a header naming the test.
"""

import copy
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import results

NEXTEST = """\
    Starting 3 tests across 1 binary
        FAIL [   0.002s] (1/3) metal2vulkan-runtime tests::breaks
        PASS [   0.003s] (2/3) metal2vulkan-runtime tests::counts
        PASS [   0.003s] (3/3) metal2vulkan-runtime tests::loops
     Summary [   0.003s] 3 tests run: 2 passed, 1 failed, 0 skipped
        PASS [   0.003s] (2/3) metal2vulkan-runtime tests::counts
  stdout ───
    M2V-MATRIX metric compute/submissions 3
    M2V-MATRIX instructions compute/per_dispatch 2000
        PASS [   0.003s] (3/3) metal2vulkan-runtime tests::loops
  stdout ───
    M2V-MATRIX gauge loop/buffers@100 12
    M2V-MATRIX gauge loop/buffers@200 12
    M2V-MATRIX gauge loop/buffers@drop 0
    M2V-MATRIX time loop/gpu 1000.250
        FAIL [   0.002s] (1/3) metal2vulkan-runtime tests::breaks
  stdout ───
    test tests::breaks ... FAILED
    test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 2 filtered out
"""


def job(*legs):
    """A job's output holding LEGS: (leg, suite, exit, output) each."""
    out = []
    for leg, suite, code, text in legs:
        out += [f"M2V-LEG {leg} begin", f"M2V-DEVICE {leg} deviceName AMD Radeon RX 7900 XTX (RADV NAVI31)",
                f"M2V-DEVICE {leg} driverInfo Mesa 26.2.6", text, f"M2V-SUITE {leg} {suite} exit {code}"]
    return "\n".join(out) + "\n"


class ParseTests(unittest.TestCase):
    def test_a_suite_gives_its_counts_failures_and_records(self):
        legs = results.parse_job(job(("1002:744c", "rt", 100, NEXTEST)))
        suite = legs["1002:744c"]["suites"]["rt"]
        self.assertEqual((suite["run"], suite["passed"], suite["exit"]), (3, 2, 100))
        self.assertEqual(suite["failed"], ["metal2vulkan-runtime tests::breaks"])
        self.assertEqual(suite["records"]["metric"], {"compute/submissions": 3})
        self.assertEqual(suite["records"]["instructions"], {"compute/per_dispatch": 2000})
        self.assertEqual(suite["records"]["gauge"], {"loop/buffers@100": 12, "loop/buffers@200": 12,
                                                     "loop/buffers@drop": 0})
        self.assertEqual(suite["records"]["time"], {"loop/gpu": 1000.25})
        self.assertEqual(suite["problems"], [])
        self.assertEqual(legs["1002:744c"]["device"]["driverInfo"], "Mesa 26.2.6")

    def test_keep_passes_a_passing_test_s_records_alone_and_a_failing_test_s_output_whole(self):
        # A passing test's other output lines, as nextest prints them under NEXTEST_OUT.
        raw = NEXTEST.replace("  stdout ───\n    M2V-MATRIX metric compute/submissions 3\n",
                              "  stdout ───\n    running 1 test\n    LOCKS a line of its own\n"
                              "    M2V-MATRIX metric compute/submissions 3\n")
        kept = subprocess.run(["awk", results.KEEP], input=raw, capture_output=True, text=True,
                              check=True).stdout
        self.assertNotIn("running 1 test", kept)
        self.assertNotIn("LOCKS a line of its own", kept)
        self.assertIn("    test tests::breaks ... FAILED\n", kept)
        self.assertTrue(kept.startswith(raw[:raw.index("Summary")]), kept)
        self.assertEqual(kept.count("M2V-MATRIX "), raw.count("M2V-MATRIX "))
        before, after = results.parse_suite(raw.splitlines()), results.parse_suite(kept.splitlines())
        for field in ("run", "passed", "failed", "records", "problems"):
            self.assertEqual(after[field], before[field], field)

    def test_keep_passes_a_passing_test_s_card_lines(self):
        # A device test's line naming the form its device took (the exchange's QXCARD, the NaN
        # test's NANCARD, NANEMU and NANQUAD, the fetch tail's TAILCARD) is that path's evidence on
        # a card: kept where the test passes, and only a line that opens with the word.
        lines = ("    QXCARD RTX binds true exchanges true ballots 1 shuffles 2 wide 2 words 8\n"
                 "    NANCARD RTX tier Direct f32 ok f16 ok\n"
                 "    NANEMU RTX f32 ok f16 skipped\n"
                 "    NANQUAD RTX f32 ok f16 ok\n"
                 "    TAILCARD RTX set 1 fetch tail 70000\n")
        raw = NEXTEST.replace("  stdout ───\n    M2V-MATRIX metric compute/submissions 3\n",
                              "  stdout ───\n    running 1 test\n" + lines
                              + "    not a QXCARD line\n    M2V-MATRIX metric compute/submissions 3\n")
        kept = subprocess.run(["awk", results.KEEP], input=raw, capture_output=True, text=True,
                              check=True).stdout
        for line in lines.splitlines(keepends=True):
            self.assertIn(line, kept)
        self.assertNotIn("not a QXCARD line", kept)
        self.assertNotIn("running 1 test", kept)
        self.assertEqual(results.parse_suite(kept.splitlines())["problems"], [])

    def test_keep_passes_a_passing_test_s_skips_which_the_suite_counts_by_test(self):
        # A test that returned with a condition unmet passes; its SKIPPED line is the one word that
        # it tested nothing there. A failing test's output is kept whole and is no skip.
        raw = NEXTEST.replace("  stdout ───\n    M2V-MATRIX metric compute/submissions 3\n",
                              "  stdout ───\n    running 1 test\n    SKIPPED: a card: no such format\n"
                              "    SKIPPED: a card: no such format\n    SKIPPED: a card: no raster order\n"
                              "    M2V-MATRIX metric compute/submissions 3\n")
        raw = raw.replace("    test tests::breaks ... FAILED\n",
                          "    SKIPPED: a card: another\n    test tests::breaks ... FAILED\n")
        kept = subprocess.run(["awk", results.KEEP], input=raw, capture_output=True, text=True,
                              check=True).stdout
        self.assertNotIn("running 1 test", kept)
        suite = results.parse_suite(kept.splitlines())
        self.assertEqual(suite["skipped"], {"tests::counts": ["SKIPPED: a card: no such format",
                                                              "SKIPPED: a card: no raster order"]})
        self.assertEqual(suite["problems"], [])
        self.assertEqual(suite["records"]["metric"], {"compute/submissions": 3})

    def test_a_leg_s_line_counts_its_skips_and_names_those_its_base_did_not_have(self):
        leg = dict(suites={"rt": dict(skipped={"tests::a": ["SKIPPED: x"], "tests::b": ["SKIPPED: y"]}),
                           "budgets": dict(skipped={}), "play": {}})
        self.assertEqual(results.leg_skipped(leg), ["tests::a", "tests::b"])
        # Against the base's documents, a suite at a time; one from before skips were stored says
        # nothing.
        self.assertEqual(results.new_skips(leg, {"rt": dict(skipped=["tests::a"])}), ["tests::b"])
        self.assertIsNone(results.new_skips(leg, {"rt": {}}))
        self.assertIsNone(results.new_skips(leg, {}))
        entry = dict(verdict="pass", problems=[], suites={}, skipped=["tests::a", "tests::b"])
        for new, said in ((None, " | 2 tests skipped"), ([], " | 2 tests skipped, each at its base too"),
                          (["tests::b"], " | 2 tests skipped, 1 of them not at its base: tests::b")):
            entry["skipped_new"] = new
            self.assertTrue(results.verdict_line("1002:744c", entry).endswith(said), said)
        self.assertNotIn("skipped", results.verdict_line("1002:744c", dict(verdict="pass", problems=[])))

    def test_nextest_out_asks_for_every_test_s_output_after_the_summary_and_nothing_else(self):
        # KEEP reads a passing test's records after the summary line: final output, of both kinds.
        # The runs that take it name their own --no-fail-fast; nextest refuses an option given twice.
        self.assertEqual(sorted(results.NEXTEST_OUT.split()),
                         sorted(["--success-output", "final", "--failure-output", "final"]))

    def test_output_goes_to_the_leg_and_suite_it_came_in(self):
        text = job(("1002:744c", "rt", 0, "    M2V-MATRIX metric a/x 1"),
                   ("10de:1e87", "rt", 0, "    M2V-MATRIX metric a/x 2"))
        legs = results.parse_job(text)
        self.assertEqual(legs["1002:744c"]["suites"]["rt"]["records"]["metric"], {"a/x": 1})
        self.assertEqual(legs["10de:1e87"]["suites"]["rt"]["records"]["metric"], {"a/x": 2})

    def test_a_doctest_suite_counts_libtest_results(self):
        text = job(("lavapipe", "doctests", 101, "test result: ok. 10 passed; 0 failed; 1 ignored\n"
                    "test src/lib.rs - f (line 3) ... FAILED\n"
                    "test result: FAILED. 4 passed; 1 failed; 0 ignored"))
        suite = results.parse_job(text)["lavapipe"]["suites"]["doctests"]
        self.assertEqual((suite["run"], suite["passed"]), (15, 14))
        self.assertEqual(suite["failed"], ["src/lib.rs - f (line 3)"])

    def test_malformed_records_are_problems(self):
        suite = results.parse_suite([
            "M2V-MATRIX colour a/x 1",
            "M2V-MATRIX metric a/y 1.5",
            "M2V-MATRIX time a/t 1.5us",
            "M2V-MATRIX gauge a/buffers 3",
            "M2V-MATRIX gauge replay-rt/s/textures_excess@200 -1",
            "M2V-MATRIX metric a/z 1",
            "M2V-MATRIX metric a/z 2",
        ])
        self.assertEqual(len(suite["problems"]), 6, suite["problems"])
        self.assertEqual(suite["records"]["metric"], {"a/z": 1})

    def test_a_line_that_opens_as_a_record_and_is_not_one_fails_its_leg(self):
        # A label with a space in it splits the key, so the line has too many fields; a key with
        # no `/` names no test. Neither is skipped.
        lines = [
            "    M2V-MATRIX gauge texture atomics/buffers@drop 0",
            "    M2V-MATRIX metric texture_atomics 0",
            "    M2V-MATRIX metric",
            "    M2V-MATRIX gauge texture_atomics/buffers@drop 0",
        ]
        suite = results.parse_suite(lines)
        self.assertEqual(suite["problems"], [
            "record line 'M2V-MATRIX gauge texture atomics/buffers@drop 0': "
            "not M2V-MATRIX <kind> <test>/<name> <value>",
            "record metric texture_atomics: the key is not <test>/<name>",
            "record line 'M2V-MATRIX metric': not M2V-MATRIX <kind> <test>/<name> <value>",
        ])
        self.assertEqual(suite["records"]["gauge"], {"texture_atomics/buffers@drop": 0})
        leg = results.parse_job(job(("lavapipe", "rt", 0, "\n".join(lines))))["lavapipe"]
        records, _ = results.leg_records(leg)
        self.assertEqual(len(results.leg_problems(leg, records, None)), 3)
        clean = results.parse_job(job(("lavapipe", "rt", 0, lines[-1])))["lavapipe"]
        self.assertEqual(results.leg_problems(clean, results.leg_records(clean)[0], None), [])


def leg_of(records, code=0):
    suite = dict(run=1, passed=1 if code == 0 else 0, failed=[], records=records, problems=[], exit=code)
    return dict(device={}, suites={"rt": suite})


def recs(**kinds):
    out = results.empty_records()
    out.update(kinds)
    return out


class RuleTests(unittest.TestCase):
    def problems(self, now, base):
        leg = leg_of(now)
        records, problems = results.leg_records(leg)
        return problems + results.leg_problems(leg, records, base)

    def test_a_node_naming_the_lock_event_fails_a_leg_without_the_budget_s_records(self):
        self.assertTrue(results.names_lock_event("export M2V_LOCK_EVENT=cpu_core/r21d0"))
        self.assertTrue(results.names_lock_event("renice -n 19 $$; export M2V_LOCK_EVENT=r1e25"))
        self.assertFalse(results.names_lock_event("export CARGO_BUILD_JOBS=4"))
        self.assertFalse(results.names_lock_event(None))
        measured = recs(locks={"lock_budget/draw": 0, "lock_budget/bound_draw": 1500,
                               "lock_budget/dispatch": 4000})
        self.assertEqual(results.lock_budget_missing(measured, True), [])
        partial = recs(locks={"lock_budget/draw": 0})
        self.assertEqual(len(results.lock_budget_missing(partial, True)), 2)
        self.assertEqual(results.lock_budget_missing(recs(), False), [])
        suite = results.parse_suite(["    M2V-MATRIX locks lock_budget/draw 120"])
        self.assertEqual((suite["records"]["locks"], suite["problems"]), ({"lock_budget/draw": 120}, []))

    def test_a_metric_fails_on_any_increase_and_passes_a_decrease(self):
        base = recs(metric={"a/barriers": 4, "a/passes": 2})
        self.assertEqual(self.problems(recs(metric={"a/barriers": 4, "a/passes": 1}), base), [])
        self.assertEqual(self.problems(recs(metric={"a/barriers": 5, "a/passes": 2}), base),
                         ["metric a/barriers: 4 -> 5"])

    def test_a_replay_metric_fails_on_any_change_and_where_the_leg_lacks_it(self):
        # The replay player's judged totals (judged_records): equal to the base's, and printed
        # only by a play that finished its range, so a short play fails for the records it lacks.
        key = "replay-rt/s/through-356/barriers"
        base = recs(metric={key: 4, "a/passes": 2})
        self.assertEqual(self.problems(recs(metric={key: 4, "a/passes": 1}), base), [])
        self.assertEqual(self.problems(recs(metric={key: 3, "a/passes": 2}), base),
                         [f"metric {key}: 4 -> 3"])
        self.assertEqual(self.problems(recs(metric={key: 5, "a/passes": 2}), base),
                         [f"metric {key}: 4 -> 5"])
        self.assertEqual(self.problems(recs(metric={"a/passes": 2}), base),
                         [f"metric {key}: 4 -> none: recorded at the base and not now (a play that did "
                          "not finish its range, a row whose check failed)"])
        self.assertEqual(self.problems(recs(metric={key: 4}), base), [])
        self.assertEqual(self.problems(recs(metric={key: 9}), None), [])

    def test_a_replay_whose_commits_copy_more_of_managed_buffers_fails(self):
        # No other judged total and no GPU time holds these bytes. The first round with the row has
        # no base for it and only sets one.
        key = "replay-rt/s/whole/managed_bytes_captured"
        now, copied = recs(metric={key: 22}), "replay-rt/s/whole/bytes_copied"
        self.assertEqual(self.problems(now, recs(metric={copied: 14})),
                         [f"metric {copied}: 14 -> none: recorded at the base and not now (a play that did "
                          "not finish its range, a row whose check failed)"])
        self.assertEqual(self.problems(now, recs(metric={key: 22})), [])
        self.assertEqual(self.problems(now, recs(metric={key: 11})), [f"metric {key}: 11 -> 22"])

    def test_a_play_s_submissions_hold_a_band_of_its_base_either_way(self):
        # Grouping command buffers into submissions waits on completions by design (the runtime's
        # room), so two plays of one stream at one commit on one card differ by a few: 70,525 and
        # 70,526 on the RTX 5080. A play's submissions fail only past 0.1% of the base's either
        # way; its other judged totals stay equal.
        key, barriers = "replay-rt/s/whole/submissions", "replay-rt/s/whole/barriers"
        base = recs(metric={key: 70_525, barriers: 710_876})
        for now in (70_525, 70_526, 70_525 - 70, 70_525 + 70):
            self.assertEqual(self.problems(recs(metric={key: now, barriers: 710_876}), base), [], now)
        for now in (70_525 + 71, 70_525 - 71):
            self.assertEqual(self.problems(recs(metric={key: now, barriers: 710_876}), base),
                             [f"metric {key}: 70525 -> {now} ({(now / 70_525 - 1) * 100:+.3f}%): past the "
                              "0.1% band either way"], now)
        self.assertEqual(self.problems(recs(metric={key: 70_525, barriers: 710_879}), base),
                         [f"metric {barriers}: 710876 -> 710879"])
        # Still a judged total: a play that lacks it fails.
        self.assertEqual(self.problems(recs(metric={barriers: 710_876}), base),
                         [f"metric {key}: 70525 -> none: recorded at the base and not now (a play that did "
                          "not finish its range, a row whose check failed)"])
        # A harness count named so is no play's.
        self.assertEqual(self.problems(recs(metric={"a/submissions": 2}), recs(metric={"a/submissions": 1})),
                         ["metric a/submissions: 1 -> 2"])

    # A play's barriers in two parts: those recorded at the program's calls (encode_barriers) and the
    # submit thread's (submit_barriers). One barrier can land in either by timing: the RTX 3090 read
    # 510,600 and 10,004 on one stream at one round, 510,601 and 10,003 at the next, the sum
    # 520,604 at both. And the submit thread's own count follows how its barriers group by
    # submission: the RTX 5080 read submit_barriers 25,916, 25,917 and 25,909 on one stream at one
    # commit, encode_barriers 684,962 at each. The sum is held within 0.01% of its base's, each part
    # within the 0.1% band of its base's.
    ENCODE, SUBMIT = "replay-rt/s/whole/encode_barriers", "replay-rt/s/whole/submit_barriers"
    SUM = "replay-rt/s/whole/encode_barriers + submit_barriers"
    # The RTX 5080's base: the sum 710,878, its band 71.
    RTX_5080 = (684_962, 25_916)
    # The Iris's sum, 313,181, its band 31.
    IRIS = (300_000, 13_181)

    def barrier_problems(self, encode, submit, base=(510_600, 10_004)):
        return self.problems(recs(metric={self.ENCODE: encode, self.SUBMIT: submit}),
                             recs(metric={self.ENCODE: base[0], self.SUBMIT: base[1]}))

    def test_a_barrier_that_moves_between_a_play_s_two_parts_passes(self):
        self.assertEqual(self.barrier_problems(510_601, 10_003), [])
        self.assertEqual(self.barrier_problems(510_599, 10_005), [])
        # Up to each part's band: 10 of the submit thread's 10,004.
        self.assertEqual(self.barrier_problems(510_610, 9_994), [])

    # The end of a sum's failure line: the submit thread's sites whose barriers group by
    # submission, so a reader of the failed leg need not search for them.
    SITES = ("; five submit-thread sites group their barriers by submission, which timing decides (submit.rs): "
             "take_uploads' moves home, each submission's upload end, order_fills, the over copies' sides and the "
             "hand-overs")

    def sum_line(self, base, now, band):
        """The failure line of a sum that moved from BASE's to NOW's parts, BAND barriers its band."""
        was, total = sum(base), sum(now)
        return (f"metric {self.SUM}: {was} -> {total} ({total - was:+d}, {(total / was - 1) * 100:+.3f}%; "
                f"encode_barriers {base[0]} -> {now[0]}, submit_barriers {base[1]} -> {now[1]}): past the 0.01% "
                f"band ({band}) either way{self.SITES}")

    def test_a_play_s_barrier_sum_passes_within_a_hundredth_of_a_percent_of_its_base_s(self):
        encode, submit = self.RTX_5080
        # The RTX 5080's 25,909 beside its base's 25,916, and moves of up to 71 of 710,878 either way.
        for now in ((encode, 25_909), (encode, submit + 7), (encode + 71, submit), (encode - 71, submit),
                    (encode + 60, submit + 11), (encode - 60, submit - 11)):
            self.assertEqual(self.barrier_problems(*now, base=self.RTX_5080), [], now)
        # 31 of the Iris's 313,181.
        for now in ((300_031, 13_181), (299_969, 13_181)):
            self.assertEqual(self.barrier_problems(*now, base=self.IRIS), [], now)

    def test_a_play_s_barrier_sum_past_its_band_fails_and_names_the_sites(self):
        encode, submit = self.RTX_5080
        # 72 of 710,878, either way, through either part.
        for now in ((encode + 72, submit), (encode - 72, submit), (encode + 50, submit + 22),
                    (encode - 50, submit - 22)):
            self.assertEqual(self.barrier_problems(*now, base=self.RTX_5080),
                             [self.sum_line(self.RTX_5080, now, 71)], now)
        # 32 of the Iris's 313,181.
        self.assertEqual(self.barrier_problems(300_032, 13_181, base=self.IRIS),
                         [self.sum_line(self.IRIS, (300_032, 13_181), 31)])
        # The Iris's move at one pin, 1,105 of 313,181 (0.35%), fails on the sum and on its part.
        self.assertEqual(self.barrier_problems(301_105, 13_181, base=self.IRIS),
                         [f"metric {self.ENCODE}: 300000 -> 301105 (+0.368%): past the 0.1% band either way",
                          self.sum_line(self.IRIS, (301_105, 13_181), 31)])
        # 0.35% of the RTX 5080's 710,878.
        self.assertEqual(self.barrier_problems(encode + 2_488, submit, base=self.RTX_5080),
                         [f"metric {self.ENCODE}: 684962 -> 687450 (+0.363%): past the 0.1% band either way",
                          self.sum_line(self.RTX_5080, (encode + 2_488, submit), 71)])
        # A sum below 10,000 has a band of 0: any barrier added or dropped fails it.
        self.assertEqual(self.barrier_problems(4_001, 5_000, base=(4_000, 5_000)),
                         [self.sum_line((4_000, 5_000), (4_001, 5_000), 0)])

    def test_a_part_that_moves_past_the_band_fails_the_play_though_its_sum_holds(self):
        # 11 of the submit thread's 10,004 is past its 0.1% band; 11 of the 510,600 is inside.
        self.assertEqual(self.barrier_problems(510_611, 9_993),
                         [f"metric {self.SUBMIT}: 10004 -> 9993 (-0.110%): past the 0.1% band either way"])
        self.assertEqual(self.barrier_problems(511_200, 9_404),
                         [f"metric {self.ENCODE}: 510600 -> 511200 (+0.118%): past the 0.1% band either way",
                          f"metric {self.SUBMIT}: 10004 -> 9404 (-5.998%): past the 0.1% band either way"])

    def test_a_base_without_submit_barriers_holds_encode_barriers_exact(self):
        # A base stored before the submit thread's barriers were counted has no sum to judge: its
        # encode_barriers are held exact, as every other judged total of a play is.
        base = recs(metric={self.ENCODE: 510_600})
        for submit in (10_003, 10_004):
            self.assertEqual(self.problems(recs(metric={self.ENCODE: 510_601, self.SUBMIT: submit}), base),
                             [f"metric {self.ENCODE}: 510600 -> 510601"], submit)
        self.assertEqual(self.problems(recs(metric={self.ENCODE: 510_600, self.SUBMIT: 10_003}), base), [])
        # A leg that lacks submit_barriers fails for it, and its encode_barriers are held exact.
        both = recs(metric={self.ENCODE: 510_600, self.SUBMIT: 10_004})
        self.assertEqual(self.problems(recs(metric={self.ENCODE: 510_601}), both),
                         [f"metric {self.ENCODE}: 510600 -> 510601",
                          f"metric {self.SUBMIT}: 10004 -> none: recorded at the base and not now (a play that "
                          "did not finish its range, a row whose check failed)"])

    def test_the_round_shows_a_play_s_barrier_sum_and_both_parts_beside_the_base_s(self):
        now = {self.ENCODE: 510_601, self.SUBMIT: 10_003}
        # The sum's delta from its base's, every time, in barriers and in percent, and its band.
        self.assertEqual(results.play_band_lines(now, {self.ENCODE: 510_600, self.SUBMIT: 10_004}),
                         [f"{self.SUM} 520604, base 520604 (+0, +0.000%), band 0.01% (52) either way; "
                          "encode_barriers 510601, base 510600 (+0.000%); submit_barriers 10003, base 10004 "
                          "(-0.010%); each part band 0.1% either way"])
        encode, submit = self.RTX_5080
        self.assertEqual(results.play_band_lines({self.ENCODE: encode, self.SUBMIT: 25_909},
                                                 {self.ENCODE: encode, self.SUBMIT: submit}),
                         [f"{self.SUM} 710871, base 710878 (-7, -0.001%), band 0.01% (71) either way; "
                          "encode_barriers 684962, base 684962 (+0.000%); submit_barriers 25909, base 25916 "
                          "(-0.027%); each part band 0.1% either way"])
        self.assertEqual(results.play_band_lines(now, {self.ENCODE: 510_600}),
                         [f"{self.SUM} 520604, no base of the sum; encode_barriers 510601, base 510600 (+0.000%), "
                          "held exact; submit_barriers 10003, no base, band 0.1% either way"])
        self.assertEqual(results.play_band_lines(now, {}),
                         [f"{self.SUM} 520604, no base of the sum; encode_barriers 510601, no base, held exact; "
                          "submit_barriers 10003, no base, band 0.1% either way"])
        # A leg with one part alone shows a banded part as before, and an exact one not at all.
        self.assertEqual(results.play_band_lines({self.SUBMIT: 10_003}, {self.SUBMIT: 10_004}),
                         [f"{self.SUBMIT} 10003, base 10004 (-0.010%), band 0.1% either way"])
        self.assertEqual(results.play_band_lines({self.ENCODE: 510_601}, {self.ENCODE: 510_600}), [])

    # The RTX 5080's submit_barriers of stream 3989224 read 25917 at 951f9fe8df and 25890 at
    # 44bce65f9c, with the runtime and the replay player byte-identical between them: -0.104%, past
    # the 0.1% band. Its measured spread over six pins, 25890 to 25917, passes where the value and
    # the base both lie in it; outside it the band holds as on every card.
    SPREAD_KEY = "replay-rt/3989224/whole/submit_barriers"

    def spread_problems(self, value, was, leg_id):
        leg = leg_of(recs(metric={self.SPREAD_KEY: value}))
        records, problems = results.leg_records(leg)
        return problems + results.leg_problems(leg, records, recs(metric={self.SPREAD_KEY: was}), leg_id)

    def test_a_card_s_measured_spread_passes_a_play_total_whose_value_and_base_lie_in_it(self):
        band = f"metric {self.SPREAD_KEY}: 25917 -> 25890 (-0.104%): past the 0.1% band either way"
        self.assertEqual(self.spread_problems(25_890, 25_917, "10de:2c19"), [])
        self.assertEqual(self.spread_problems(25_917, 25_890, "10de:2c19"), [])
        # An extra leg of the card (card@node) has its card's spread.
        self.assertEqual(self.spread_problems(25_890, 25_917, "10de:2c19@msi-laptop"), [])
        # Another card, or no leg named, has none: the band alone, as before.
        self.assertEqual(self.spread_problems(25_890, 25_917, "10de:2204"), [band])
        self.assertEqual(self.spread_problems(25_890, 25_917, None), [band])
        # Past the spread's edges the band holds: 30 over a base of 25890, and a base outside it.
        self.assertEqual(self.spread_problems(25_920, 25_890, "10de:2c19"),
                         [f"metric {self.SPREAD_KEY}: 25890 -> 25920 (+0.116%): past the 0.1% band either way"])
        self.assertEqual(self.spread_problems(25_900, 26_500, "10de:2c19"),
                         [f"metric {self.SPREAD_KEY}: 26500 -> 25900 (-2.264%): past the 0.1% band either way"])
        # Within the band, outside the spread: it passes as on every card.
        self.assertEqual(self.spread_problems(25_885, 25_890, "10de:2c19"), [])

    def test_every_measured_spread_is_a_banded_play_total_s_with_its_why(self):
        for card, rows in results.PLAY_SPREADS.items():
            self.assertEqual(results.card_of(card), card)
            for key, (low, high, why) in rows.items():
                self.assertTrue(results.play_banded(key), key)
                self.assertLessEqual(low, high, key)
                self.assertTrue(why, key)

    def test_the_round_shows_a_card_s_measured_spread_beside_its_banded_total(self):
        encode = "replay-rt/3989224/whole/encode_barriers"
        now, base = {encode: 611_609, self.SPREAD_KEY: 25_890}, {encode: 611_609, self.SPREAD_KEY: 25_917}
        self.assertEqual(results.play_band_lines(now, base, "10de:2c19"),
                         ["replay-rt/3989224/whole/encode_barriers + submit_barriers 637499, base 637526 (-27, "
                          "-0.004%), band 0.01% (63) either way; encode_barriers 611609, base 611609 (+0.000%); "
                          "submit_barriers 25890, base 25917 (-0.104%), measured spread 25890 to 25917 on "
                          "10de:2c19; each part band 0.1% either way"])
        self.assertEqual(results.play_band_lines({self.SPREAD_KEY: 25_890}, {self.SPREAD_KEY: 25_917}, "10de:2c19"),
                         [f"{self.SPREAD_KEY} 25890, base 25917 (-0.104%), band 0.1% either way, measured spread "
                          "25890 to 25917 on 10de:2c19"])
        # Another card shows none.
        self.assertEqual(results.play_band_lines({self.SPREAD_KEY: 25_890}, {self.SPREAD_KEY: 25_917}, "10de:2204"),
                         [f"{self.SPREAD_KEY} 25890, base 25917 (-0.104%), band 0.1% either way"])

    def test_the_round_shows_each_banded_play_count_beside_its_base_s(self):
        key = "replay-rt/s/whole/submissions"
        self.assertEqual(results.play_band_lines({key: 70_526, "replay-rt/s/whole/passes": 9}, {key: 70_525}),
                         [f"{key} 70526, base 70525 (+0.001%), band 0.1% either way"])
        self.assertEqual(results.play_band_lines({key: 70_526}, {}),
                         [f"{key} 70526, no base, band 0.1% either way"])
        self.assertEqual(results.play_band_lines({}, {key: 70_525}), [])

    def test_an_idle_row_s_counts_fail_on_any_change_and_where_the_leg_lacks_them(self):
        # Their frees, a number each row makes, those passed over and those of the quiet second.
        frees, quiet = "harness-new/idle_frees_under_commits/frees", "harness-new/idle_frees/quiet_frees"
        base = recs(metric={frees: 2, quiet: 5})
        self.assertEqual(self.problems(recs(metric={frees: 2, quiet: 5}), base), [])
        self.assertEqual(self.problems(recs(metric={frees: 1, quiet: 5}), base), [f"metric {frees}: 2 -> 1"])
        self.assertEqual(self.problems(recs(metric={frees: 2, quiet: 6}), base), [f"metric {quiet}: 5 -> 6"])
        self.assertEqual(self.problems(recs(metric={frees: 2}), base), [
            f"metric {quiet}: 5 -> none: recorded at the base and not now (a play that did not finish its "
            "range, a row whose check failed)"])

    def test_the_slow_reuse_row_s_counts_hold_their_values_on_every_card(self):
        # Its long makes, one a length, no free and no make again after one: with or without a base.
        makes, frees, remade = (f"harness-new/slow_reuse/{count}" for count in ("makes", "frees", "remade"))
        held = recs(metric={makes: 3, frees: 0, remade: 0})
        self.assertEqual(self.problems(held, None), [])
        self.assertEqual(self.problems(held, held), [])
        self.assertEqual(self.problems(recs(metric={makes: 6, frees: 3, remade: 3}), None),
                         [f"metric {makes}: 6, held at 3 on every card",
                          f"metric {frees}: 3, held at 0 on every card",
                          f"metric {remade}: 3, held at 0 on every card"])
        # Against a base that broke them too, each says so once; and a base's lower count is no bar.
        self.assertEqual(self.problems(recs(metric={makes: 4, frees: 0, remade: 0}),
                                       recs(metric={makes: 5, frees: 1, remade: 0})),
                         [f"metric {makes}: 4, held at 3 on every card"])
        # A leg whose base has them and that does not fails.
        self.assertEqual(self.problems(recs(metric={makes: 3, frees: 0}), held), [
            f"metric {remade}: 0 -> none: recorded at the base and not now (a play that did not finish its "
            "range, a row whose check failed)"])

    def test_a_set_s_first_use_count_fails_on_any_change_and_where_the_leg_lacks_it(self):
        # How many first uses waited: 10 in each of the authored set's processes on all 8 cards in
        # rounds ee1007a53b and d899f5bd24, so held equal to the base's either way.
        for name in ("authored", "described"):
            key = f"harness-new/{name}/first_use_waits"
            base = recs(metric={key: 10, "a/passes": 2})
            self.assertEqual(self.problems(recs(metric={key: 10, "a/passes": 2}), base), [])
            self.assertEqual(self.problems(recs(metric={key: 9, "a/passes": 2}), base), [f"metric {key}: 10 -> 9"])
            self.assertEqual(self.problems(recs(metric={key: 11, "a/passes": 2}), base),
                             [f"metric {key}: 10 -> 11"])
            self.assertEqual(self.problems(recs(metric={"a/passes": 2}), base), [
                f"metric {key}: 10 -> none: recorded at the base and not now (a play that did not finish its "
                "range, a row whose check failed)"])

    def test_a_set_s_first_use_times_are_parked_and_retime_nothing(self):
        # Ten cold driver compiles on the encoding thread: two processes of one commit on one card
        # read 25,841 and 16,975 us (the Radeon 780M, round ee1007a53b), so the times are shown and
        # judged by nothing; the count above is held exactly.
        for name in ("authored", "described"):
            total, longest = (f"harness-new/{name}/first_use_wait_{figure}" for figure in ("total", "longest"))
            self.assertTrue(total.startswith(results.PARKED_RECORDS), total)
            self.assertTrue(longest.startswith(results.PARKED_RECORDS), longest)
            self.assertFalse(f"harness-new/{name}/first_use_waits".startswith(results.PARKED_RECORDS))
            bases = {leg: {total: 16209.2, longest: 2165.1} for leg in "abcd"}
            times = {leg: dict(bases[leg]) for leg in "abc"}
            times["d"] = {total: 25840.8, longest: 2753.1}
            failing, parked = results.time_outliers(times, bases)
            self.assertEqual((failing, [len(lines) for lines in parked.values()]), ({}, [2]))
            found = results.outlier_keys(times, bases)
            self.assertEqual(results.outliers_to_retime(found), {})
            self.assertEqual(results.alone_rows(found["d"]), [])

    def test_a_parked_metric_is_compared_with_nothing(self):
        # A second process's counts are recorded and judged by nothing, its return row's among them.
        again, most = "harness-again-new/frame/passes_per_run", "harness-again-new/returns_to_fixed/most_bytes"
        base = recs(metric={again: 4, most: 100})
        self.assertEqual(self.problems(recs(metric={again: 9, most: 900}), base), [])

    def test_a_row_s_own_quartiles_mean_and_mix_are_parked(self):
        # Beside a row's own count, which the instructions gate holds, its runs' 25th and 75th
        # percentiles, their mean and, where they took two levels, the runs on each side of the
        # midpoint: recorded, judged by nothing.
        own = [f"harness-{p}new/frame/own_per_run" for p in ("p25-", "p75-", "mean-")]
        mix = ["harness-mix-new/frame/own_runs_below", "harness-mix-new/frame/own_runs_above"]
        for key in own + mix:
            self.assertTrue(key.startswith(results.PARKED_RECORDS), key)
        self.assertEqual(self.problems(recs(metric={key: 11 for key in mix}), recs(metric={key: 9 for key in mix})), [])
        self.assertFalse("harness-new/frame/own_per_run".startswith(results.PARKED_RECORDS))

    def test_the_return_row_s_most_bytes_holds_its_bound_and_one_unit_of_its_base(self):
        most, unit, bound = "harness-new/returns_to_fixed/most_bytes", 16 << 20, 535_625_728
        self.assertEqual(self.problems(recs(metric={most: bound}), None), [])
        self.assertEqual(self.problems(recs(metric={most: bound + 1}), None),
                         [f"metric {most}: {bound + 1} past its bound {bound}"])
        base = recs(metric={most: 484_507_648})
        for now in (484_507_648, 484_507_648 + unit, 484_507_648 - unit):
            self.assertEqual(self.problems(recs(metric={most: now}), base), [], now)
        for now in (484_507_648 + unit + 1, 484_507_648 + 2 * unit, 484_507_648 - 2 * unit):
            self.assertEqual(self.problems(recs(metric={most: now}), base),
                             [f"metric {most}: 484507648 -> {now}: moved more than one 16 MiB unit"], now)
        self.assertEqual(self.problems(recs(metric={most: bound + unit}), recs(metric={most: bound - unit})),
                         [f"metric {most}: {bound + unit} past its bound {bound}",
                          f"metric {most}: {bound - unit} -> {bound + unit}: moved more than one 16 MiB unit"])
        # Its time stays recorded and unjudged.
        self.assertTrue("harness-new/returns_to_fixed/took".startswith(results.PARKED_RECORDS))
        self.assertFalse(most.startswith(results.PARKED_RECORDS))

    def test_the_round_shows_each_card_s_most_bytes_beside_its_base_s(self):
        most = "harness-new/returns_to_fixed/most_bytes"
        self.assertEqual(results.most_bytes_line({most: 518_848_512}, {most: 502_071_296}, "a" * 40),
                         "returns_to_fixed most_bytes 518848512, base 502071296 at aaaaaaaaaa (bound 535625728)")
        self.assertEqual(results.most_bytes_line({most: 518_848_512}, {}, None),
                         "returns_to_fixed most_bytes 518848512, no base (bound 535625728)")
        self.assertEqual(results.most_bytes_line({}, {most: 1}, "a" * 40),
                         "returns_to_fixed most_bytes: not recorded")

    def test_the_harness_s_instructions_are_not_compared_to_the_base(self):
        # The instructions gate judges them (harness_budget); a driver's threads swing the whole count.
        base = recs(instructions={"harness-new/frame/per_run": 50000,
                                  "harness-new/frame/own_per_run": 30000, "a/per_draw": 10000})
        now = recs(instructions={"harness-new/frame/per_run": 71000,
                                 "harness-new/frame/own_per_run": 31000, "a/per_draw": 10200})
        self.assertEqual(self.problems(now, base), ["instructions a/per_draw: 10000 -> 10200 (+2.0%)"])

    def test_instructions_fail_past_one_percent(self):
        base = recs(instructions={"a/per_draw": 10000})
        self.assertEqual(self.problems(recs(instructions={"a/per_draw": 10100}), base), [])
        self.assertEqual(len(self.problems(recs(instructions={"a/per_draw": 10101}), base)), 1)

    def test_no_base_compares_nothing_but_the_gauges(self):
        now = recs(metric={"a/x": 9}, gauge={"l/b@100": 1, "l/b@200": 2, "l/b@drop": 1})
        self.assertEqual(self.problems(now, None),
                         ["gauge l/b: 1 at iteration 100, 2 at 200", "gauge l/b: 1 live at device drop"])

    def test_flat_gauges_that_reach_zero_pass(self):
        now = recs(gauge={"l/b@100": 7, "l/b@200": 7, "l/b@drop": 0})
        self.assertEqual(self.problems(now, None), [])

    def test_a_pool_gauge_may_fall_between_iterations_but_not_rise_and_must_reach_zero(self):
        fell = {"harness-new/long_4cb/blocks@100": 11, "harness-new/long_4cb/blocks@200": 8,
                "harness-new/long_4cb/buffers@100": 2, "harness-new/long_4cb/buffers@200": 1}
        self.assertEqual(self.problems(recs(gauge=fell), None),
                         ["gauge harness-new/long_4cb/buffers: 2 at iteration 100, 1 at 200"])
        rose = {"harness-new/long_4cb/blocks@100": 8, "harness-new/long_4cb/blocks@200": 9,
                "harness-new/creates/device/blocks@drop": 1}
        self.assertEqual(self.problems(recs(gauge=rose), None), [
            "gauge harness-new/creates/device/blocks: 1 live at device drop",
            "gauge harness-new/long_4cb/blocks: 8 at iteration 100, 9 at 200"])

    def test_a_churn_row_s_busy_reads_are_held_as_its_quiet_reads_are(self):
        # Its busy reads, past the idle events with no quiet wait: each gauge, the allocations in
        # use and the ring's blocks among them, holds still, falling as well as rising; a pair is
        # judged apart from the other.
        row = "harness-new/churn_all_day"
        held = {f"{row}/blocks@100": 7, f"{row}/blocks@200": 7,
                f"{row}/allocations_in_use@busy1": 2, f"{row}/allocations_in_use@busy2": 2,
                f"{row}/ring_blocks@busy1": 1, f"{row}/ring_blocks@busy2": 1}
        self.assertEqual(self.problems(recs(gauge=held), None), [])
        rose = dict(held, **{f"{row}/allocations_in_use@busy2": 3, f"{row}/ring_blocks@busy2": 2})
        self.assertEqual(self.problems(recs(gauge=rose), None), [
            f"gauge {row}/allocations_in_use: 2 at busy1, 3 at busy2",
            f"gauge {row}/ring_blocks: 1 at busy1, 2 at busy2"])
        fell = dict(held, **{f"{row}/allocations_in_use@busy2": 1})
        self.assertEqual(self.problems(recs(gauge=fell), None), [
            f"gauge {row}/allocations_in_use: 2 at busy1, 1 at busy2"])
        # @busy1 is never compared with @200: each read alone lacks its own pair's other.
        self.assertEqual(self.problems(recs(gauge={f"{row}/blocks@200": 7,
                                                   f"{row}/ring_blocks@busy1": 1,
                                                   f"{row}/allocations_in_use@busy2": 5}),
                                       None),
                         [f"gauge {row}/allocations_in_use: 5 at busy2 and no read at busy1 to hold it to",
                          f"gauge {row}/blocks: 7 at iteration 200 and no read at iteration 100 to hold it to",
                          f"gauge {row}/ring_blocks: 1 at busy1 and no read at busy2 to hold it to"])
        self.assertEqual(results.GAUGE_POINTS, ("100", "200", "busy1", "busy2", "drop"))

    def test_one_half_of_a_gauge_pair_without_the_other_fails_with_no_base(self):
        # A read that stopped being printed leaves its pair with nothing to compare.
        for pair in results.FLAT_PAIRS:
            for held, missing in (pair, pair[::-1]):
                self.assertEqual(self.problems(recs(gauge={f"l/b@{held}": 5}), None),
                                 [f"gauge l/b: 5 at {results.read_at(held)} and no read at "
                                  f"{results.read_at(missing)} to hold it to"], held)
        # A gauge read only at the device's drop, or never there, is whole.
        self.assertEqual(self.problems(recs(gauge={"l/b@drop": 0}), None), [])
        self.assertEqual(self.problems(recs(gauge={"l/b@100": 5, "l/b@200": 5}), None), [])
        # The parked records' reads are held to nothing.
        self.assertEqual(self.problems(recs(gauge={"harness-again-new/w/buffers@100": 5}), None), [])

    def test_a_key_of_the_base_the_leg_lacks_is_named_on_its_line_and_fails_nothing(self):
        base = recs(metric={"a/x": 1, "a/kept": 1, "replay-rt/s/whole/passes": 3,
                            "harness-mix-new/w/own_runs_below": 4, "check-rt/s/frame_1/7": 5},
                    gauge={"l/b@drop": 0}, instructions={"i/per_draw": 9}, time={"harness-new/w": 1.0})
        now = recs(metric={"a/kept": 1, "a/new": 2})
        # A replay total's absence is a failure of its own, a check's is named with the checks, and a
        # parked record's and a time's are none.
        gone = ["metric a/x", "instructions i/per_draw", "gauge l/b@drop"]
        self.assertEqual(results.vanished(now, base), gone)
        self.assertEqual(self.problems(now, base),
                         ["metric replay-rt/s/whole/passes: 3 -> none: recorded at the base and not now (a play "
                          "that did not finish its range, a row whose check failed)"])
        self.assertEqual(results.vanished(now, None), [])
        self.assertEqual(results.vanished(base, base), [])
        leg = dict(leg_of(now), verdict="pass", problems=[], vanished=gone)
        self.assertIn(" | 3 of its base's records not printed: metric a/x, instructions i/per_draw, "
                      "gauge l/b@drop", results.verdict_line("lavapipe", leg))
        many = [f"metric a/{n}" for n in range(results.NAMED_KEYS + 2)]
        line = results.verdict_line("lavapipe", dict(leg, vanished=many))
        self.assertTrue(line.endswith(f"metric a/{results.NAMED_KEYS - 1} and 2 more"), line)
        self.assertNotIn("not printed", results.verdict_line("lavapipe", dict(leg, vanished=[])))

    def test_a_play_s_check_that_differs_from_its_base_s_is_named_and_fails_nothing(self):
        base = recs(metric={"check-rt/s/frame_1/7": 0x0123456789AB, "check-rt/s/frame_1/9": 2,
                            "check-rt/s/frame_2/7": 3})
        now = recs(metric={"check-rt/s/frame_1/7": 0xFFFFFFFFFFFF, "check-rt/s/frame_1/9": 2,
                           "check-rt/s/frame_3/7": 4})
        self.assertEqual(self.problems(now, base), [])
        changed = ["s/frame_1/7 0123456789ab -> ffffffffffff", "s/frame_2/7 000000000003 -> none"]
        self.assertEqual(results.changed_checks(now, base), changed)
        self.assertEqual(results.changed_checks(now, None), [])
        leg = dict(leg_of(now), verdict="pass", problems=[], checks=changed)
        self.assertIn(" | 2 of its base's play checks differ: s/frame_1/7 0123456789ab -> ffffffffffff, "
                      "s/frame_2/7 000000000003 -> none", results.verdict_line("10de:2204", leg))

    def test_a_plays_excess_at_frames_100_and_200_is_held_flat_as_the_harness_s_gauges(self):
        play = {"replay-rt/s/textures_excess@100": 4, "replay-rt/s/textures_excess@200": 5,
                "replay-rt/s/buffers_excess@100": 0, "replay-rt/s/buffers_excess@200": 0}
        self.assertEqual(self.problems(recs(gauge=play), None),
                         ["gauge replay-rt/s/textures_excess: 4 at iteration 100, 5 at 200"])

    def test_a_failed_suite_fails_the_leg(self):
        leg = leg_of(recs(), code=100)
        self.assertEqual(results.leg_problems(leg, recs(), None), ["suite rt exited 100"])

    def test_a_parked_gauge_moves_between_iterations_but_must_reach_zero(self):
        prefix = results.PARKED_RECORDS[0]
        now = recs(gauge={f"{prefix}w/b@100": 3, f"{prefix}w/b@200": 2, f"{prefix}w/b@drop": 1})
        self.assertEqual(self.problems(now, None), [f"gauge {prefix}w/b: 1 live at device drop"])
        self.assertEqual(results.leg_parked(leg_of(now), now),
                         [f"gauge {prefix}w/b: 3 at iteration 100, 2 at 200"])

    def test_two_suites_recording_one_key_is_a_problem(self):
        leg = leg_of(recs(metric={"a/x": 1}))
        leg["suites"]["other"] = dict(leg["suites"]["rt"])
        self.assertEqual(results.leg_records(leg)[1], ["record metric a/x: recorded by two suites"])

    def test_time_fails_only_as_a_cross_gpu_outlier(self):
        bases = {"a": {"t": 100}, "b": {"t": 200}, "c": {"t": 50}, "d": {"t": 10}}
        # Every GPU 10% slower: no outlier.
        times = {"a": {"t": 110}, "b": {"t": 220}, "c": {"t": 55}, "d": {"t": 11}}
        self.assertEqual(results.time_outliers(times, bases), ({}, {}))
        # One GPU 50% slower while the others hold: it alone fails.
        times["d"] = {"t": 15}
        self.assertEqual(list(results.time_outliers(times, bases)[0]), ["d"])

    def test_a_parked_time_outlier_is_named_and_fails_no_leg(self):
        key = results.PARKED_RECORDS[0] + "frame"
        bases = {leg: {key: 100} for leg in "abcd"}
        times = {"a": {key: 100}, "b": {key: 101}, "c": {key: 99}, "d": {key: 150}}
        failing, parked = results.time_outliers(times, bases)
        self.assertEqual(failing, {})
        self.assertEqual(list(parked), ["d"])

    def test_a_row_s_median_run_is_parked_and_its_time_still_judged(self):
        # A row's median run beside its time: its outlier is named, its time's still fails, and
        # the median retimes nothing.
        row, median = "harness-new/frame", results.HARNESS_P50 + "new/frame"
        bases = {leg: {row: 100.0, median: 110.0} for leg in "abcd"}
        times = {leg: {row: 100.0, median: 110.0} for leg in "abc"}
        times["d"] = {row: 100.0, median: 400.0}
        failing, parked = results.time_outliers(times, bases)
        self.assertEqual((failing, list(parked)), ({}, ["d"]))
        self.assertEqual([median in line for line in parked["d"]], [True])
        self.assertEqual(results.outliers_to_retime(results.outlier_keys(times, bases)), {})
        times["d"] = {row: 150.0, median: 165.0}
        failing, parked = results.time_outliers(times, bases)
        self.assertEqual([row + ":" in line for line in failing["d"]], [True])
        self.assertEqual([median in line for line in parked["d"]], [True])
        # A second process's median takes a parked key of its own.
        out = subprocess.run(["sed", results.AGAIN_KEEP], input=f"M2V-MATRIX time {median} 110.0\n",
                             capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual(out[2], "harness-again-p50-new/frame")
        self.assertTrue(out[2].startswith(results.PARKED_RECORDS))

    def test_a_row_whose_median_run_is_past_twice_its_time_took_two_levels(self):
        times = {"harness-new/frame": 100.0, "harness-p50-new/frame": 201.0,
                 "harness-new/alu": 100.0, "harness-p50-new/alu": 200.0,
                 "harness-new/frame_from_idle": 50.0, "harness-p50-new/frame_from_idle": 120.0,
                 "harness-new/bandwidth": 80.0,
                 "harness-gpu-new/alu": 10.0, "harness-again-new/alu": 10.0,
                 "harness-again-p50-new/alu": 900.0}
        self.assertEqual(results.two_level_rows(times),
                         [("frame", 100.0, 201.0), ("frame_from_idle", 50.0, 120.0)])
        self.assertEqual(results.two_level_line(times),
                         "two-level rows: 2: frame (steady 100.0 us, median 201.0 us); "
                         "frame_from_idle (steady 50.0 us, median 120.0 us)")
        self.assertEqual(results.two_level_line({"harness-new/alu": 100.0, "harness-p50-new/alu": 120.0}),
                         "two-level rows: 0")

    def test_a_second_process_s_outlier_is_parked_and_the_first_s_fails(self):
        # The second harness process on the same card measures the spread between processes.
        first = "harness-new/create_state/first"
        again = results.HARNESS_AGAIN + "new/create_state/first"
        bases = {leg: {first: 5000, again: 5000} for leg in "abcd"}
        times = {leg: {first: 5000, again: 5000} for leg in "abc"}
        times["d"] = {first: 20000, again: 20000}
        failing, parked = results.time_outliers(times, bases)
        self.assertEqual((list(failing), list(parked)), (["d"], ["d"]))
        self.assertEqual([first in line for line in failing["d"]], [True])
        self.assertEqual([again in line for line in parked["d"]], [True])
        # A parked row's outlier retimes nothing.
        found = results.outlier_keys({**times, "d": {again: 20000}}, bases)
        self.assertEqual(results.outliers_to_retime(found), {})
        self.assertEqual(results.alone_rows(found["d"]), [])

    def test_two_queues_gaps_with_a_b_are_reported_and_fail_nothing(self):
        # The two-queue row's gaps with a run of the other queue's in them take two levels: each
        # half's percentiles of them, and both halves' counts of gaps with and without one, are
        # recorded and reported, and their moves fail nothing and re-time nothing.
        row = results.HARNESS_NEW + "two_queues/"
        with_b = [f"{row}{half}a_gap_with_b_{figure}" for half in ("", "wait_") for figure in ("p50", "p90")]
        counts = [f"{row}{half}a_gap_{kind}_count" for half in ("", "wait_") for kind in ("no_b", "with_b")]
        for key in with_b + counts:
            self.assertTrue(key.startswith(results.PARKED_RECORDS), key)
        bases = {leg: {key: 160.0 for key in with_b} for leg in "abcd"}
        times = {leg: dict(bases[leg]) for leg in "abc"}
        times["d"] = {key: 360.0 for key in with_b}
        failing, parked = results.time_outliers(times, bases)
        self.assertEqual((failing, sorted(results.failing_time_keys(parked["d"]))), ({}, sorted(with_b)))
        self.assertEqual(results.outliers_to_retime(results.outlier_keys(times, bases)), {})
        self.assertEqual(self.problems(recs(metric={key: 40 for key in counts}), recs(metric={key: 9 for key in counts})),
                         [])

    def test_two_queues_crossed_gaps_are_recorded_shown_on_the_leg_s_line_and_fail_nothing(self):
        # A gap of the two-queue row's backlog whose placed GPU times cross (its next start before
        # its last end) is counted apart in each part: recorded, shown on the leg's line, judged by
        # nothing. A count of 1 over a base's 0 passes.
        row = results.HARNESS_NEW + "two_queues/"
        crossed = {f"{row}a_gap_crossed_count": 0, f"{row}wait_a_gap_crossed_count": 1}
        for key in crossed:
            self.assertTrue(key.startswith(results.PARKED_RECORDS), key)
        self.assertEqual(self.problems(recs(metric=crossed), recs(metric={key: 0 for key in crossed})), [])
        leg = dict(verdict="pass", device="Intel(R) Iris(R) Xe Graphics (RPL-P)", driver="Mesa", node="n",
                   suites={"harness": dict(exit=0, run=0, passed=0)}, records=recs(metric=crossed),
                   base={"harness": "0123456789abc"}, jobs=["m3-max-1"], problems=[], parked=[])
        self.assertEqual(results.verdict_line("8086:a7a0", leg),
                         "PASS 8086:a7a0  Intel(R) Iris(R) Xe Graphics (RPL-P) Mesa on n: "
                         "harness exit 0; 2 records; base 0123456789; jobs m3-max-1; two_queues crossed gaps: "
                         "a_gap_crossed_count 0, wait_a_gap_crossed_count 1")

    def test_two_queues_gaps_without_a_b_fail_as_any_harness_row_s_time(self):
        row = results.HARNESS_NEW + "two_queues/"
        for key in (f"{row}a_gap_no_b_p50", f"{row}a_gap_no_b_p90", f"{row}wait_a_gap_no_b_p50",
                    f"{row}wait_a_gap_no_b_p90"):
            self.assertFalse(key.startswith(results.PARKED_RECORDS), key)
            # The gaps with a B beside it move as far and are parked; this key alone fails, and is re-timed.
            with_b = key.replace("no_b", "with_b")
            bases = {leg: {key: 20.0, with_b: 160.0} for leg in "abcd"}
            times = {leg: dict(bases[leg]) for leg in "abc"}
            times["d"] = {key: 30.0, with_b: 240.0}
            failing, parked = results.time_outliers(times, bases)
            self.assertEqual(results.failing_time_keys(failing["d"]), [key])
            self.assertEqual(results.failing_time_keys(parked["d"]), [with_b])
            found = results.outlier_keys(times, bases)
            self.assertEqual(results.alone_rows(results.outliers_to_retime(found)["d"]),
                             [key[len(results.HARNESS_NEW):]])

    def test_the_state_row_s_firsts_creation_and_commit_to_gpu_start_are_judged_apart(self):
        row = results.HARNESS_NEW + "create_state/"
        keys = [row + name for name in ("device_first", "device_first_call", "device_first_commit_to_gpu_start",
                                        "first", "first_call", "first_commit_to_gpu_start")]
        for key in keys:
            self.assertFalse(key.startswith(results.PARKED_RECORDS), key)
        bases = {leg: {key: 1000.0 for key in keys} for leg in "abcd"}
        for moved in keys:
            times = {leg: dict(bases[leg]) for leg in "abcd"}
            times["d"][moved] = 2000.0
            failing, parked = results.time_outliers(times, bases)
            self.assertEqual((results.failing_time_keys(failing["d"]), parked), ([moved], {}), moved)

    def test_a_retime_adds_its_pair_and_the_row_keeps_its_first_reading(self):
        alu, bandwidth = (f"{results.HARNESS_NEW}{row}" for row in ("alu", "bandwidth"))
        tip, base = f"{results.HARNESS_ALONE}alu/1/new", f"{results.HARNESS_ALONE_BASE}alu/1/new"
        times = {alu: 150.0, bandwidth: 100.0}
        again = {alu: 101.0, bandwidth: 99.0, tip: 100.0, base: 98.0, "retime-alone-gpu/alu/1/new": 50.0}
        folded = results.fold_retime(times, again)
        self.assertEqual(folded, {alu: 150.0, bandwidth: 100.0, tip: 100.0, base: 98.0})
        self.assertEqual(times, {alu: 150.0, bandwidth: 100.0})
        # A pair's processes judge nothing on their own, whatever their spread across GPUs, nor does a stored
        # commit's first-reading mark.
        self.assertTrue((results.FIRST_READING + "alu").startswith(results.PARKED_RECORDS))
        bases = {leg: {alu: 150.0, bandwidth: 100.0} for leg in "abcd"}
        legs = {leg: {alu: 150.0, bandwidth: 100.0, tip: 900.0, base: 9.0, results.FIRST_READING + "alu": 900.0}
                for leg in "abc"}
        legs["d"] = folded
        self.assertEqual(results.outlier_keys(legs, bases), {})

    def test_the_retime_keeps_each_build_s_process_under_its_own_key(self):
        line = "M2V-MATRIX time harness-new/create_state/first 9.5\nM2V-MATRIX time harness-new/create_state/first_call 7.0\n"
        for program, kept in ((results.ALONE_KEEP, results.HARNESS_ALONE), (results.ALONE_BASE_KEEP,
                                                                              results.HARNESS_ALONE_BASE)):
            shell = program.replace("$timed", "new").replace("$row", "create_state/first").replace("$pair", "2")
            out = subprocess.run(["sed", "-n", shell], input=line, capture_output=True, text=True, check=True).stdout
            self.assertEqual(out, f"M2V-MATRIX time {kept}create_state/first/2/new 9.5\n")

    def test_the_second_process_s_records_take_keys_of_their_own(self):
        lines = ["M2V-MATRIX time harness-new/alu 9.5", "M2V-MATRIX time harness-gpu-new/alu 8.0",
                 "M2V-MATRIX gauge harness-new/device/blocks@drop 0", "M2V-FAILED harness-new/alu"]
        out = subprocess.run(["sed", results.AGAIN_KEEP], input="\n".join(lines) + "\n", capture_output=True,
                             text=True, check=True).stdout.splitlines()
        self.assertEqual(out, ["M2V-MATRIX time harness-again-new/alu 9.5",
                               "M2V-MATRIX time harness-again-gpu-new/alu 8.0",
                               "M2V-MATRIX gauge harness-again-new/device/blocks@drop 0",
                               "M2V-FAILED harness-new/alu"])
        self.assertTrue(all(line.split()[2].startswith(results.PARKED_RECORDS) for line in out[:3]))

    def test_a_harness_row_s_first_pass_outlier_is_judged_by_its_pair_and_another_fails_at_once(self):
        alu, frame = (f"{results.HARNESS_NEW}{row}" for row in ("alu", "frame"))
        bases = {leg: {alu: 100, frame: 100, "loop/gpu": 100} for leg in "abcd"}
        times = {leg: dict(bases[leg]) for leg in "abcd"}
        times["d"].update({alu: 150, frame: 150})
        times["c"]["loop/gpu"] = 150
        found = results.outlier_keys(times, bases)
        self.assertEqual(found, {"c": {"loop/gpu": (1.5, 1.0, 4)}, "d": {alu: (1.5, 1.0, 4), frame: (1.5, 1.0, 4)}})
        # Only a harness row's outlier is re-timed; another fails at once, as before.
        first = results.outliers_to_retime(found)
        self.assertEqual(first, {"d": found["d"]})
        # d's pairs: alu high in every process of the tip's, frame as high in its base's build.
        pairs = {"alu": ([150.0, 151.0], [100.0, 101.0]), "frame": ([150.0, 149.0], [148.0, 150.0])}
        for row, sides in pairs.items():
            for prefix, values in zip((results.HARNESS_ALONE, results.HARNESS_ALONE_BASE), sides):
                times["d"].update({f"{prefix}{row}/{n}/new": value for n, value in enumerate(values, 1)})
        head = "1.50x its base, against a median of 1.00x over 4 GPUs in the first pass; alternated with its base's build on this card"
        failing, parked = results.time_outliers(times, bases, first)
        self.assertEqual(failing, {
            "c": ["time loop/gpu: 1.50x its base, against a median of 1.00x over 4 GPUs"],
            "d": [f"time {alu}: {head}, its lowest of 2 processes, 150.0 us, over the base build's lowest of 2, 100.0 us, "
                  "is 1.50x (tip 150.0, 151.0 us; base 100.0, 101.0 us): high in every process; a failing pair is not "
                  "yet a regression: one more job that holds this card's node alone alternates the two builds as the "
                  "re-time does, four processes of each, and a report of the regression quotes both"]})
        self.assertEqual(parked, {"d": [
            f"time {frame}: {head}, its lowest of 2 processes, 149.0 us, over the base build's lowest of 2, 148.0 us, "
            "is 1.01x (tip 150.0, 149.0 us; base 148.0, 150.0 us): within 1.25 times the median, so it passes"]})
        # Without a re-time, every outlier fails on its one pass, as before.
        self.assertEqual(results.time_outliers(times, bases)[0]["d"],
                         [f"time {key}: 1.50x its base, against a median of 1.00x over 4 GPUs" for key in (alu, frame)])

    def test_a_first_pass_outlier_no_pair_holds_is_decided_by_its_one_pass(self):
        # A leg's re-time judges its RETIME_ROWS harness rows furthest out by their pairs; a row past them, and a
        # time that is no harness row's, which the re-time does not time, are decided by their one pass.
        rows = [f"row_{n}" for n in range(results.RETIME_ROWS + 1)]
        keys = [results.HARNESS_NEW + row for row in rows]
        bases = {leg: {**{key: 100.0 for key in keys}, "loop/gpu": 100.0} for leg in "abcd"}
        times = {leg: dict(bases[leg]) for leg in "abcd"}
        times["d"].update({key: 150.0 + n for n, key in enumerate(keys)})
        times["d"]["loop/gpu"] = 150.0
        first = results.outliers_to_retime(results.outlier_keys(times, bases))
        self.assertEqual(sorted(results.alone_rows(first["d"])), rows[1:])
        for row in rows[1:]:
            times["d"].update({f"{prefix}{row}/{n}/new": 100.0 for n in (1, 2)
                               for prefix in (results.HARNESS_ALONE, results.HARNESS_ALONE_BASE)})
        failing, parked = results.time_outliers(times, bases, first)
        self.assertEqual(failing, {"d": [
            f"time {keys[0]}: 1.50x its base, against a median of 1.00x over 4 GPUs; not re-timed: no alternated pair "
            "holds it, so this one pass decides it",
            "time loop/gpu: 1.50x its base, against a median of 1.00x over 4 GPUs; not re-timed: no alternated pair "
            "holds it, so this one pass decides it"]})
        self.assertEqual(results.failing_time_keys(parked["d"]), keys[1:])
        self.assertTrue(all(line.endswith("so it passes") for line in parked["d"]))

    def test_a_flagged_row_is_judged_by_its_pair_alternated_with_the_base_s_build(self):
        # Round 12dc61d746-1210-0516: the RTX 5080's sampling_deep_512x512x16 out on its first pass over a base stored
        # from one process. The stored base only flags the row; its verdict is the pair the re-time runs on the card in
        # one job, the base's carried harness and the tip's alternated C P C P, as many processes of each.
        row = "sampling_deep_512x512x16"
        key = results.HARNESS_NEW + row
        head = f"time {key}: 1.36x its base, against a median of 1.00x over 4 GPUs in the first pass"
        bases = {leg: {key: 67.1} for leg in "abcd"}
        times = {leg: {key: 67.1} for leg in "abc"}
        times["d"] = {key: 91.5}
        first = results.outliers_to_retime(results.outlier_keys(times, bases))
        self.assertEqual(results.alone_rows(first["d"]), [row])

        def paired(tip, base):
            """The legs' times with d's pair: TIP its tip processes, BASE its base build's, by pair."""
            pairs = {f"{results.HARNESS_ALONE}{row}/{n}/new": value for n, value in enumerate(tip, 1)}
            pairs.update({f"{getattr(results, 'HARNESS_ALONE_BASE', 'harness-alone-base/')}{row}/{n}/new": value
                          for n, value in enumerate(base, 1)})
            return {**times, "d": {**times["d"], **pairs}}

        with self.subTest("a regressed tip over a base not re-timed at its own round fails after its pair"):
            self.assertEqual(results.time_outliers(paired([90.3, 89.3], [66.0, 68.0]), bases, first), ({"d": [
                f"{head}; alternated with its base's build on this card, its lowest of 2 processes, 89.3 us, over the "
                "base build's lowest of 2, 66.0 us, is 1.35x (tip 90.3, 89.3 us; base 66.0, 68.0 us): high in every "
                f"process{results.PAIR_CONFIRM}"]}, {}))
        with self.subTest("an equal pair passes"):
            self.assertEqual(results.time_outliers(paired([90.3, 89.3], [90.0, 88.9]), bases, first), ({}, {"d": [
                f"{head}; alternated with its base's build on this card, its lowest of 2 processes, 89.3 us, over the "
                "base build's lowest of 2, 88.9 us, is 1.00x (tip 90.3, 89.3 us; base 90.0, 88.9 us): within 1.25 "
                "times the median, so it passes"]}))
        with self.subTest("a pair without the base's processes fails"):
            self.assertEqual(results.time_outliers(paired([90.3, 89.3], []), bases, first), ({"d": [
                f"{head}; the alternated pair is not whole, 2 tip against 0 base processes: no like-for-like"]}, {}))
        with self.subTest("a base harness the carry does not hold fails with its own line"):
            self.assertEqual(results.time_outliers(times, bases, first, {"d"}), ({"d": [
                f"{head}; base harness not carried: no like-for-like"]}, {}))

    def test_a_pair_within_its_own_base_passes_where_the_other_gpus_moved_and_notes_the_spread(self):
        # Round 3426d2fd04-1210-1046 (base 12dc61d746): create_private_16MiB got faster on the other cards and stood
        # still on the RTX 5080, out on its first pass at 1.06x against a median of 0.71x. Its pair, alternated with
        # the base's build, is 1.00x: within TIME_OUTLIER times its own base it passes, its line noting the cross-card
        # spread. A pair past TIME_OUTLIER times both the median and its own base still fails, and a median at or
        # above 1 decides as before.
        row = "create_private_16MiB"
        key = results.HARNESS_NEW + row
        shown = ("; alternated with its base's build on this card, its lowest of 2 processes, {} us, over the base "
                 "build's lowest of 2, {} us, is {}x (tip {} us; base {} us)")

        def judged(first_pass, tip, base):
            """time_outliers over the legs of FIRST_PASS, {leg: its first pass's time over a base of 100 us}, where
            d's re-time holds TIP, its tip's processes, and BASE, its base build's, by pair."""
            bases = {leg: {key: 100.0} for leg in first_pass}
            times = {leg: {key: 100.0 * ratio} for leg, ratio in first_pass.items()}
            first = results.outliers_to_retime(results.outlier_keys(times, bases))
            self.assertEqual(results.alone_rows(first["d"]), [row])
            for prefix, values in ((results.HARNESS_ALONE, tip), (results.HARNESS_ALONE_BASE, base)):
                times["d"].update({f"{prefix}{row}/{n}/new": value for n, value in enumerate(values, 1)})
            return results.time_outliers(times, bases, first)

        moved = {"a": 0.50, "b": 0.71, "d": 1.06}
        head = f"time {key}: 1.06x its base, against a median of 0.71x over 3 GPUs in the first pass"
        with self.subTest("the round's pair, 1.00x against a median of 0.71x, passes with the spread noted"):
            self.assertEqual(judged(moved, [58.8, 62.3], [69.4, 58.8]), ({}, {"d": [
                head + shown.format("58.8", "58.8", "1.00", "58.8, 62.3", "69.4, 58.8") + ": within 1.25 times its "
                "own base, so it passes; note: on this row the GPUs moved 0.71x (the first pass's median) and this "
                "card 1.00x (its pair), a cross-card spread past 1.25 times that median"]}))
        with self.subTest("a pair at 1.40x against a median of 0.71x, past both, fails"):
            self.assertEqual(judged(moved, [70.0, 72.0], [50.0, 51.0]), ({"d": [
                head + shown.format("70.0", "50.0", "1.40", "70.0, 72.0", "50.0, 51.0") + ": high in every "
                f"process{results.PAIR_CONFIRM}"]}, {}))
        with self.subTest("a pair at 1.40x against a median of 1.20x passes on the median, as before"):
            self.assertEqual(judged({"a": 1.10, "b": 1.20, "d": 1.60}, [70.0, 72.0], [50.0, 51.0]), ({}, {"d": [
                f"time {key}: 1.60x its base, against a median of 1.20x over 3 GPUs in the first pass"
                + shown.format("70.0", "50.0", "1.40", "70.0, 72.0", "50.0, 51.0") + ": within 1.25 times the "
                "median, so it passes"]}))

    def test_the_golden_table_moving_fails_unless_a_commit_since_the_bless_is_its_fix(self):
        # The golden test's two panics, as its captured output prints them.
        changed = ("    tests/golden_hashes.tsv: output changed under an unchanged key: 333 cell(s) "
                   "changed while their fixture source and profile fingerprint did not, so a")
        stale = ("    tests/golden_hashes.tsv is stale: 4 cell(s) are new, gone, or under a changed "
                 "fixture source or profile (their keys changed, so no SEMANTICS_VERSION bump is "
                 "needed): 0 new, 0 gone, 0 under a changed fixture source, 4 under a changed "
                 "profile fingerprint. Bless it with")
        new_rows = stale.replace("0 new", "4 new").replace("4 under a changed profile", "0 under a changed profile")
        for text, moved in ((changed, True), (stale, True), (new_rows, False), (NEXTEST, False)):
            leg = results.parse_job(job(("cpu", "workspace", 100, text)))["cpu"]
            problems = results.golden_table_moved(leg, ["translator: one stage bound on every device"])
            self.assertEqual(len(problems), int(moved), text)
            # A message that only quotes the phrase, as the check's own commit did, exempts nothing.
            quoting = ['matrix: the golden table moving fails a leg\n\nunless a commit says '
                       '"old-runtime regression fix"']
            self.assertEqual(len(results.golden_table_moved(leg, quoting)), int(moved), text)
            self.assertEqual(results.golden_table_moved(
                leg, ["Old-runtime regression fix: the stage bound returns"]), [])
        leg = results.parse_job(job(("cpu", "workspace", 100, changed)))["cpu"]
        self.assertIn("333 cell(s) changed under an unchanged key and 0 under a changed profile",
                      results.golden_table_moved(leg, [])[0])

    def test_a_changed_harness_leaves_its_own_counts_uncompared(self):
        base = recs(metric={"harness-new/authored/pipelines_created": 8, "rt/submissions": 3})
        now = recs(metric={"harness-new/authored/pipelines_created": 10, "rt/submissions": 4})
        self.assertEqual(self.problems(now, results.base_records(base, True, True)),
                         ["metric harness-new/authored/pipelines_created: 8 -> 10",
                          "metric rt/submissions: 3 -> 4"])
        self.assertEqual(self.problems(now, results.base_records(base, False, True)),
                         ["metric rt/submissions: 3 -> 4"])

    def test_a_base_from_another_node_compares_no_count_or_time(self):
        base = recs(metric={"rt/submissions": 3}, gauge={"rt/buffers@drop": 0},
                    instructions={"instruction_counter/per_1000_iterations": 2000}, time={"rt/wait": 10.0})
        now = recs(metric={"rt/submissions": 4}, gauge={"rt/buffers@drop": 0},
                   instructions={"instruction_counter/per_1000_iterations": 2100}, time={"rt/wait": 30.0})
        self.assertEqual(self.problems(now, results.base_records(base, True, True)),
                         ["metric rt/submissions: 3 -> 4",
                          "instructions instruction_counter/per_1000_iterations: 2000 -> 2100 (+5.0%)"])
        other = results.base_records(base, True, False)
        self.assertEqual((other["instructions"], other["time"]), ({}, {}))
        self.assertEqual(self.problems(now, other), ["metric rt/submissions: 3 -> 4"])

    def test_record_problems_leave_a_failed_suite_to_its_own_line(self):
        leg = leg_of(recs(gauge={"l/b@drop": 1}), code=100)
        leg["suites"]["rt"]["problems"] = ["record metric a/x: recorded twice"]
        records = results.leg_records(leg)[0]
        rules = ["record metric a/x: recorded twice", "gauge l/b: 1 live at device drop"]
        self.assertEqual(results.record_problems(leg, records, None), rules)
        self.assertEqual(results.leg_problems(leg, records, None), ["suite rt exited 100"] + rules)

    def test_a_suite_whose_tests_ran_and_printed_no_record_is_a_problem(self):
        leg = leg_of(recs())
        leg["suites"]["rt"]["run"] = 1247
        self.assertEqual(results.records_missing(leg), ["suite rt: 1247 tests ran and printed no record"])
        # One record, or one record the test said it did not count, is a record printed.
        leg["suites"]["rt"]["records"] = recs(gauge={"l/b@drop": 0})
        self.assertEqual(results.records_missing(leg), [])
        leg["suites"]["rt"].update(records=recs(), uncounted=["lock_budget/draw"])
        self.assertEqual(results.records_missing(leg), [])
        # A suite that ran no test (a play's records alone) is not held to it.
        play = leg_of(recs())
        play["suites"]["rt"]["run"] = 0
        self.assertEqual(results.records_missing(play), [])
        # The harness command's, marked as run, is: each of its rows prints records.
        play["suites"]["rt"]["ran"] = True
        self.assertEqual(results.records_missing(play), ["suite rt: ran and printed no record"])

    def test_time_needs_three_gpus(self):
        bases = {"a": {"t": 100}, "b": {"t": 100}}
        self.assertEqual(results.time_outliers({"a": {"t": 100}, "b": {"t": 300}}, bases), ({}, {}))


def harness_doc(key, node, row, first=None, again=None, suites=("harness", "harness-again")):
    """A stored document of one leg, 1002:1900, whose SUITES ran on NODE under the harness KEY, holding ROW's
    time from its first pass (FIRST) and its second process (AGAIN), where given."""
    times = {"harness": {f"harness-new/{row}": first}, "harness-again": {f"harness-again-new/{row}": again}}
    return {results.HARNESS_KEY: key, "legs": {"1002:1900": {"suites": {
        name: {"node": node, "records": {"time": {k: v for k, v in times.get(name, {}).items() if v is not None}}}
        for name in suites}}}}


class TimeSampleTests(unittest.TestCase):
    ROW = "two_queues/wait_a_gap_p50"
    KEY = results.HARNESS_NEW + ROW
    TIP, BASE = "3312511ae1" + "0" * 30, "d899f5bd24" + "0" * 30
    # The Hawk Point's samples of the key at round CH and its base, as main read them by hand on 12-09.
    TIMES = {KEY: 349.674, results.FIRST_READING + ROW: 367.819, results.HARNESS_AGAIN + "new/" + ROW: 358.853,
             f"{results.HARNESS_ALONE}{ROW}/1/new": 372.448, f"{results.HARNESS_ALONE}{ROW}/2/new": 349.986,
             results.HARNESS_NEW + "frame": 90.0}

    def ancestors(self):
        """The commit's stored ancestors, nearest first: one nearer than the base under another key, the base, one
        holding no harness suite, then four that hold it (another key, another node), the last past the three."""
        return [("a1" * 20, harness_doc("old", "n1", self.ROW, 150.0, 151.0)),
                (self.BASE, harness_doc("k", "n1", self.ROW, 159.262, 366.871)),
                ("c3" * 20, harness_doc("k", "n1", self.ROW, suites=("play",))),
                ("ee1007a53b" + "0" * 30, harness_doc("k", "n1", self.ROW, 349.835, 349.935)),
                ("b0b4b97310" + "0" * 30, harness_doc("old", "n1", self.ROW, 352.067, 356.258)),
                ("5de3a79cfe" + "0" * 30, harness_doc("k", "n2", self.ROW, 349.916)),
                ("f6" * 20, harness_doc("k", "n1", self.ROW, 1.0, 1.0))]

    def test_a_failing_key_shows_every_sample_by_pass_at_the_commit_its_base_and_three_before_it(self):
        lines = results.time_sample_lines("1002:1900", self.KEY, self.TIP, self.TIMES, self.BASE, self.ancestors(),
                                          "k", "n1")
        self.assertEqual(lines, [
            f"time {self.KEY}: its samples by pass, in us",
            "  3312511ae1, this commit: 367.8 (first), 358.9 (again), 349.7 (re-time), 372.4 (alone 1), "
            "350.0 (alone 2)",
            "  d899f5bd24, its base: 159.3 (first), 366.9 (again)",
            "  ee1007a53b, earlier: 349.8 (first), 349.9 (again)",
            "  b0b4b97310, earlier: 352.1 (first), 356.3 (again); under another harness key",
            "  5de3a79cfe, earlier: 349.9 (first); on another node"])
        self.assertEqual(len(lines), 3 + results.EARLIER_COMMITS)
        # A commit with no sample of the key says so; a leg with no base shows the nearest stored commits.
        lines = results.time_sample_lines("1002:1900", results.HARNESS_NEW + "gone", self.TIP, self.TIMES, None,
                                          self.ancestors()[2:], "k", "n1")
        self.assertEqual(lines[1:], ["  3312511ae1, this commit: none recorded", "  no base",
                                     "  ee1007a53b, earlier: none recorded",
                                     "  b0b4b97310, earlier: none recorded; under another harness key",
                                     "  5de3a79cfe, earlier: none recorded; on another node"])

    def test_a_row_the_retime_did_not_time_takes_its_own_reading_as_its_first(self):
        again = results.HARNESS_AGAIN + "new/frame"
        self.assertEqual(results.time_samples({results.HARNESS_NEW + "frame": 90.0, again: 95.0},
                                              results.HARNESS_NEW + "frame"), [("first", 90.0), ("again", 95.0)])
        self.assertEqual(results.time_samples(self.TIMES, self.KEY),
                         [("first", 367.819), ("again", 358.853), ("re-time", 349.674), ("alone 1", 372.448),
                          ("alone 2", 349.986)])
        # The alternated pair, in the order its processes ran: the base's build first in each pair.
        pair = {f"{prefix}frame/{n}/new": value for n, (tip, base) in enumerate(((81.2, 38.8), (80.6, 39.0)), 1)
                for prefix, value in ((results.HARNESS_ALONE, tip), (results.HARNESS_ALONE_BASE, base))}
        self.assertEqual(results.time_samples({results.HARNESS_NEW + "frame": 81.4, **pair}, results.HARNESS_NEW + "frame"),
                         [("first", 81.4), ("base 1", 38.8), ("alone 1", 81.2), ("base 2", 39.0), ("alone 2", 80.6)])
        # A key that is no harness row's time on the runtime has its one reading.
        self.assertEqual(results.time_samples({"loop/gpu": 5.0}, "loop/gpu"), [("recorded", 5.0)])
        self.assertEqual(results.time_samples({}, self.KEY), [])

    def test_only_a_failing_key_shows_its_samples_and_no_verdict_moves(self):
        # Four legs; d's frame row is as high in its base's build (its pair passes) and its wait row is high in every
        # process of the tip's build over the base's (it fails).
        frame, wait = results.HARNESS_NEW + "frame", self.KEY
        bases = {leg: {frame: 38.8, wait: 159.3} for leg in "abcd"}
        times = {leg: {frame: 38.8, wait: 159.3} for leg in "abcd"}
        times["d"].update({frame: 81.4, wait: 367.8})
        first = results.outliers_to_retime(results.outlier_keys(times, bases))
        self.assertEqual(sorted(first["d"]), [frame, wait])
        for row, tip, base in (("frame", (81.2, 80.6), (80.9, 81.0)), (self.ROW, (372.4, 350.0), (160.1, 159.9))):
            for prefix, values in ((results.HARNESS_ALONE, tip), (results.HARNESS_ALONE_BASE, base)):
                times["d"].update({f"{prefix}{row}/{n}/new": value for n, value in enumerate(values, 1)})
        inputs = copy.deepcopy((times, bases, first))
        failing, parked = results.time_outliers(times, bases, first)
        self.assertEqual([line.split(":")[0] for line in parked["d"]], [f"time {frame}"])
        self.assertTrue(parked["d"][0].endswith("so it passes"))
        self.assertEqual(results.failing_time_keys(failing["d"]), [wait])
        shown = [results.time_sample_lines("d", key, self.TIP, times["d"], self.BASE, [], "k", "n1")
                 for key in results.failing_time_keys(failing["d"])]
        self.assertEqual(shown[0][:2], [f"time {wait}: its samples by pass, in us",
                                        "  3312511ae1, this commit: 367.8 (first), 160.1 (base 1), 372.4 (alone 1), "
                                        "159.9 (base 2), 350.0 (alone 2)"])
        self.assertEqual(results.time_outliers(times, bases, first), (failing, parked))
        self.assertEqual((times, bases, first), inputs)

def listing(files):
    """A `git ls-tree -r` listing of FILES, {path from the crate's root: object}."""
    return "".join(f"100644 blob {obj}\t{path}\n" for path, obj in files.items())


class HarnessKeyTests(unittest.TestCase):
    CRATE = {"Cargo.toml": "a1", "src/run.rs": "b2", "src/tests.rs": "c3", "tests/rt.rs": "d4",
             "tests/common/mod.rs": "e5"}

    def key(self, changed=None):
        return results.harness_key(listing({**self.CRATE, **(changed or {})}))

    def test_the_crate_s_tests_leave_the_key_alone(self):
        self.assertEqual(self.key({"src/tests.rs": "f6", "tests/rt.rs": "f7", "tests/new.rs": "f8"}), self.key())

    def test_any_other_file_changes_the_key(self):
        for changed in ({"src/run.rs": "f6"}, {"Cargo.toml": "f6"}, {"src/tests/mod.rs": "f6"},
                        {"src/rt/tests.rs": "f6"}, {"benches/tests.rs": "f6"}, {"tests.rs": "f6"}):
            self.assertNotEqual(self.key(changed), self.key(), changed)

    def test_the_key_follows_the_files_not_the_listing_s_order(self):
        lines = listing(self.CRATE).splitlines(keepends=True)
        self.assertEqual(results.harness_key("".join(reversed(lines))), self.key())

    def test_no_crate_has_no_key_and_a_document_from_before_the_key_matches_none(self):
        self.assertIsNone(results.harness_key(""))
        old = {"harness_tree": "0" * 40, "legs": {}}
        self.assertNotEqual(old.get(results.HARNESS_KEY), self.key())
        with self.assertRaises(ValueError):
            results.harness_key("not a listing line\n")


def stored(key=None, **legs):
    """A stored document of LEGS ({leg: suite names}) under the harness KEY."""
    doc = {"legs": {leg: {"suites": {name: {"records": recs()} for name in names}} for leg, names in legs.items()}}
    if key is not None:
        doc[results.HARNESS_KEY] = key
    return doc


class SuiteBaseTests(unittest.TestCase):
    LEG = "1002:744c"

    def bases(self, ancestors, suites=("rt", "harness"), key="k", any_key=False):
        found = results.suite_bases(self.LEG, list(suites), ancestors, key, any_key)
        return {name: sha for name, (sha, _) in found.items()}

    def test_a_later_record_without_the_harness_suite_does_not_hide_its_base(self):
        ancestors = [("c3", stored("k", **{self.LEG: ["rt"]})),
                     ("c2", stored("k", **{self.LEG: ["rt", "harness"]}))]
        self.assertEqual(self.bases(ancestors), {"rt": "c3", "harness": "c2"})

    def test_each_suite_takes_the_nearest_record_holding_the_leg_in_it(self):
        ancestors = [("c4", stored("k", other=["rt", "harness"])),
                     ("c3", stored("k", **{self.LEG: ["harness"]})),
                     ("c2", stored("k", **{self.LEG: ["rt"]})),
                     ("c1", stored("k", **{self.LEG: ["rt", "harness"]}))]
        self.assertEqual(self.bases(ancestors), {"rt": "c2", "harness": "c3"})
        self.assertEqual(self.bases(ancestors[:1]), {})

    def test_a_harness_suite_takes_its_base_under_the_same_key_alone(self):
        ancestors = [("c3", stored("other", **{self.LEG: ["rt", "harness", "harness-again"]})),
                     ("c2", {"harness_tree": "k", **stored(**{self.LEG: ["harness"]})}),
                     ("c1", stored("k", **{self.LEG: ["harness", "harness-again"]}))]
        self.assertEqual(self.bases(ancestors, ("rt", "harness", "harness-again")),
                         {"rt": "c3", "harness": "c1", "harness-again": "c1"})
        self.assertEqual(self.bases(ancestors, key="new"), {"rt": "c3"})
        self.assertEqual(self.bases(ancestors, key=None), {"rt": "c3"})
        self.assertEqual(self.bases(ancestors, key="new", any_key=True), {"rt": "c3", "harness": "c3"})


class UnjudgedTests(unittest.TestCase):
    A, B = "a" * 40, "b" * 40

    def test_a_round_s_unjudged_harness_times_have_one_of_three_reasons(self):
        self.assertEqual(results.UNJUDGED,
                         ("harness key changed", "fewer than 3 legs with a base", "first round"))
        key, fewer, first = results.UNJUDGED
        # (legs with a time base, legs with a harness base under this key, under any key): the reason.
        for counts, reason in (((3, 3, 3), None), ((5, 8, 8), None), ((0, 0, 0), first),
                               ((0, 0, 8), key), ((1, 2, 8), key), ((2, 2, 2), fewer),
                               ((0, 1, 2), fewer), ((2, 8, 8), fewer)):
            self.assertEqual(results.unjudged_reason(*counts), reason, counts)

    def test_a_commit_s_verdict_is_judged_where_any_of_its_rounds_judged(self):
        key, fewer, first = results.UNJUDGED
        field = results.HARNESS_VERDICTS
        self.assertIsNone(results.commit_verdict({"legs": {}}))
        self.assertEqual(results.commit_verdict({field: {"r1": first}}), first)
        self.assertEqual(results.commit_verdict({field: {"r1": key, "r2": results.JUDGED}}), results.JUDGED)
        self.assertEqual(results.commit_verdict({field: {"r1": results.JUDGED, "r2": fewer}}), results.JUDGED)
        self.assertEqual(results.commit_verdict({field: {"r2": key, "r1": fewer}}), fewer)

    def test_the_base_round_is_the_nearest_ancestor_whose_rounds_ran_the_harness(self):
        key, fewer, _ = results.UNJUDGED
        field = results.HARNESS_VERDICTS
        ancestors = [("c3", {"legs": {}}), ("c2", {field: {"r": key}}), ("c1", {field: {"r": results.JUDGED}})]
        self.assertEqual(results.verdict_base(ancestors), ("c2", key))
        self.assertEqual(results.verdict_base(ancestors[2:]), ("c1", results.JUDGED))
        self.assertIsNone(results.verdict_base(ancestors[:1]))

    def test_two_unjudged_pin_rounds_in_a_row_fail(self):
        key, fewer, _ = results.UNJUDGED
        self.assertEqual(results.two_unjudged((self.A, key), (self.B, fewer)),
                         "two unjudged pin rounds in a row: aaaaaaaaaa harness key changed, "
                         "bbbbbbbbbb fewer than 3 legs with a base")
        for base, this in ((None, (self.B, key)), ((self.A, results.JUDGED), (self.B, key)),
                           ((self.A, key), (self.B, results.JUDGED)), ((self.A, key), (self.B, None))):
            self.assertIsNone(results.two_unjudged(base, this), (base, this))


class HarnessBudgetTests(unittest.TestCase):
    def budget(self, leg_id, counts, times=None):
        times = times or {"harness-new/frame": 101.0, "harness-new/alu": 101.0}
        return results.harness_budget(leg_id, leg_of(recs(time=times, instructions=counts)))

    def test_a_time_recorded_twice_has_no_one_time_to_show(self):
        refused = ["harness budget frame: its time is recorded more than once, so it has no one time to show"]
        # Within one suite, the later and slower time would otherwise go unseen: the first is kept.
        once = "    M2V-MATRIX time harness-new/frame 101\n"
        text = job(("10de:1e87", "harness", 0, once + "    M2V-MATRIX time harness-new/frame 300"))
        leg = results.parse_job(text)["10de:1e87"]
        self.assertEqual(results.harness_budget("10de:1e87", leg), (refused, []))
        # Two suites that each record it.
        text = job(("10de:1e87", "harness", 0, once), ("10de:1e87", "other", 0, once))
        leg = results.parse_job(text)["10de:1e87"]
        self.assertEqual(results.harness_budget("10de:1e87", leg), (refused, []))
        # Recorded once, it is shown and judged by nothing here.
        leg = results.parse_job(job(("10de:1e87", "harness", 0, once)))["10de:1e87"]
        self.assertEqual(results.harness_budget("10de:1e87", leg), ([], []))

    def test_the_creation_process_records_each_key_once_beside_the_other_rows(self):
        # Each harness process prints its device's totals and gauges at drop, the creation process
        # as well as the other rows'.
        others = ["M2V-MATRIX time harness-new/alu 10.000",
                  "M2V-MATRIX metric harness-new/device/stamps_not_available 0",
                  "M2V-MATRIX gauge harness-new/device/blocks@drop 0"]
        creates = ["M2V-MATRIX time harness-new/create_64MiB 700.000",
                   "M2V-MATRIX time harness-new/create_64MiB/first_take 900.000",
                   "M2V-MATRIX metric harness-new/create_64MiB/first_allocations 1",
                   "M2V-MATRIX gauge harness-new/create_64MiB/buffers@100 0",
                   "M2V-MATRIX metric harness-new/device/stamps_not_available 0",
                   "M2V-MATRIX gauge harness-new/device/blocks@drop 0", "a table row"]
        run = subprocess.run(["sed", results.CREATES_APART], input="\n".join(creates) + "\n",
                             capture_output=True, text=True, check=True)
        suite = results.parse_suite(others + run.stdout.splitlines())
        self.assertEqual((suite["problems"], suite["duplicated"]), ([], set()))
        self.assertEqual(suite["records"]["gauge"], {"harness-new/device/blocks@drop": 0,
                                                     "harness-new/creates/device/blocks@drop": 0,
                                                     "harness-new/create_64MiB/buffers@100": 0})
        self.assertEqual(suite["records"]["metric"], {"harness-new/device/stamps_not_available": 0,
                                                      "harness-new/creates/device/stamps_not_available": 0,
                                                      "harness-new/create_64MiB/first_allocations": 1})
        # Without the program, the device's totals and gauges would be recorded twice.
        unrenamed = results.parse_suite(others + creates)
        self.assertIn(("gauge", "harness-new/device/blocks@drop"), unrenamed["duplicated"])
        self.assertIn(("metric", "harness-new/device/stamps_not_available"), unrenamed["duplicated"])
        self.assertIn("record metric harness-new/device/stamps_not_available: recorded twice", unrenamed["problems"])

    def test_every_row_shows_its_time_gpu_time_and_instructions(self):
        times = {"harness-new/frame": 120.0, "harness-gpu-new/frame": 81.0,
                 "harness-new/create_64MiB/first_take": 50.0, "loop/gpu": 1000.0}
        counted = {"harness-new/frame/per_run": 61253, "harness-new/frame/own_per_run": 40001,
                   "harness-new/frame/others_per_run": 21252}
        self.assertEqual(results.harness_rows(recs(time=times, instructions=counted)), [
            "create_64MiB/first_take                    50.0 us, GPU p50          - us",
            "frame                                     120.0 us, GPU p50       81.0 us, 61253 instructions "
            "(40001 own)"])

    def test_the_frame_and_burst_rows_pass_the_instructions_gate(self):
        counted = {"harness-new/frame/per_run": 161000, "harness-new/frame/own_per_run": 61000,
                   "harness-new/frame/others_per_run": 100000, "harness-new/alu/per_run": 9000}
        gate = "harness budget frame: instructions new own {} per run, {}"
        # alu, not a frame or burst row, has no gate. The whole count, a driver's threads in it,
        # judges nothing: the runtime's own count is the one gated.
        with mock.patch.object(results, "STORED_INSTRUCTIONS", {}):
            self.assertEqual(self.budget("10de:1e87", counted), ([], [gate.format(61000, "none stored")]))
        with mock.patch.object(results, "STORED_INSTRUCTIONS", {"10de:1e87": {"frame": 60000}}):
            # Within 1.03 times the stored count: nothing to say.
            self.assertEqual(self.budget("10de:1e87", counted), ([], []))
            over = dict(counted, **{"harness-new/frame/own_per_run": 61900})
            self.assertEqual(self.budget("10de:1e87", over), ([
                gate.format(61900, "stored 60000, is 1.032") + ": past 1.03 times the stored count"], []))
            under = dict(counted, **{"harness-new/frame/own_per_run": 59000})
            self.assertEqual(self.budget("10de:1e87", under), ([], [
                gate.format(59000, "stored 60000, is 0.983") + ": more than 1% under the stored count, "
                "which ratchets down to it"]))
            # A whole count with no count of the runtime's own threads: the gate could not run.
            no_own = {key: value for key, value in counted.items() if "own" not in key and "others" not in key}
            self.assertEqual(self.budget("10de:1e87", no_own)[0], [
                "harness budget frame: instructions new 161000 per run, but no count of its own threads"])
        # One count per card: another card's count, of its vendor or not, is none of this one's.
        with mock.patch.object(results, "STORED_INSTRUCTIONS", {"10de:2204": {"frame": 60000},
                                                                "1002:744c": {"frame": 70000}}):
            self.assertEqual(results.stored_count("1002:744c", "frame"), 70000)
            self.assertEqual(results.stored_count("10de:2204", "frame"), 60000)
            self.assertIsNone(results.stored_count("10de:1e87", "frame"))
            self.assertIsNone(results.stored_count("1002:15bf", "frame"))
        # A leg with no counts (Windows, or a refused counter) has no gate.
        self.assertEqual(self.budget("8086:3e9b", {}), ([], []))

    def test_the_stored_counts_table_reads_per_card_and_row(self):
        text = "# a comment\nrow  10de:2204  1002:744c\nframe  61253  -\nburst_160  -  90000\n"
        self.assertEqual(results.read_counts(text), {"10de:2204": {"frame": 61253},
                                                     "1002:744c": {"burst_160": 90000}})
        for card, rows in results.STORED_INSTRUCTIONS.items():
            self.assertRegex(card, r"^[0-9a-f]{4}:[0-9a-f]{4}$")
            self.assertTrue(all(row.startswith(results.WALL_ROWS) for row in rows), card)
        # The table says its counts are an optimised build's, and one per card.
        header = (Path(results.__file__).with_name("instructions.tsv")).read_text()
        self.assertIn("Optimised-build counts only", header)
        self.assertIn("One count per card and row", header)

    def test_an_extra_leg_takes_its_card_s_stored_counts(self):
        extra = results.extra_leg_id("1002:744c", "node-b")
        self.assertEqual(results.card_of(extra), "1002:744c")
        self.assertEqual(results.card_of("1002:744c"), "1002:744c")
        with mock.patch.object(results, "STORED_INSTRUCTIONS", {"1002:744c": {"frame": 70000}}):
            self.assertEqual(results.stored_count(extra, "frame"), 70000)

    def test_the_verdict_line_names_the_suites_records_base_and_problems(self):
        leg = dict(verdict="fail", device="AMD Radeon RX 7900 XTX", driver="radv", node="n",
                   suites={"harness": dict(exit=0, run=0, passed=0)}, records={"time": {"harness-new/frame": 1.0}},
                   base={"harness": "0123456789abc"}, jobs=["m3-max-1"], problems=["harness budget frame: past"],
                   parked=["a parked line"])
        self.assertEqual(results.verdict_line("1002:744c", leg),
                         "FAIL 1002:744c  AMD Radeon RX 7900 XTX radv on n: harness exit 0; 1 records; base "
                         "0123456789; jobs m3-max-1 | harness budget frame: past | parked: 1 (a parked line)")
        leg.update(verdict="pass", base={}, problems=[], parked=[])
        self.assertEqual(results.verdict_line("1002:744c", leg),
                         "PASS 1002:744c  AMD Radeon RX 7900 XTX radv on n: harness exit 0; 1 records; no base; "
                         "jobs m3-max-1")
        leg.update(base={"rt": "aaaaaaaaaaaa", "harness": "aaaaaaaaaaaa"})
        self.assertIn("; base aaaaaaaaaa; ", results.verdict_line("1002:744c", leg))
        leg.update(base={"rt": "bbbbbbbbbbbb", "harness": "aaaaaaaaaaaa"})
        self.assertIn("; base bbbbbbbbbb (rt), aaaaaaaaaa (harness); ", results.verdict_line("1002:744c", leg))



class RecordOnlyTests(unittest.TestCase):
    CARD = "10de:2c19"
    ROWS = ("row_tail_49", "row_tail_27729", "row_tail_27730")
    LEGS = ("10de:2204", "10de:1e87", "1002:744c", "10de:2c19")

    def times(self, slow):
        keys = [results.HARNESS_NEW + row for row in self.ROWS]
        return {leg: {key: 2000.0 if leg == slow else 1000.0 for key in keys} for leg in self.LEGS}

    def test_a_5080_record_only_row_passes_on_time_and_still_fails_on_a_changed_count(self):
        # The RTX 5080 Laptop GPU's row_tail_49, row_tail_27729 and row_tail_27730 take no time
        # bar there: twice their base's time is no outlier, retimes nothing, and takes no part in
        # the median the other cards are judged against.
        bases = self.times(None)
        self.assertEqual(results.time_outliers(self.times(self.CARD), bases), ({}, {}))
        self.assertEqual(results.outliers_to_retime(results.outlier_keys(self.times(self.CARD), bases)), {})
        # The same rows stay timed on the RTX 3090.
        failing = results.time_outliers(self.times("10de:2204"), bases)[0]
        self.assertEqual(list(failing), ["10de:2204"])
        self.assertEqual(len(failing["10de:2204"]), len(self.ROWS))
        # Their counts stay judged on the 5080.
        counts = {f"harness-new/{row}/{name}": 1 for row in self.ROWS
                  for name in ("passes_per_run", "barriers_per_run", "bound_dispatches_per_run")}
        base = recs(metric=dict(counts), time=bases[self.CARD])
        changed = dict(counts, **{"harness-new/row_tail_49/passes_per_run": 2})
        leg = leg_of(recs(metric=changed, time=self.times(self.CARD)[self.CARD]))
        self.assertEqual(results.record_problems(leg, results.leg_records(leg)[0], base),
                         ["metric harness-new/row_tail_49/passes_per_run: 1 -> 2"])

    def test_a_record_only_row_shows_its_gpu_percentiles_and_steady(self):
        # The harness's line of the row: dispatches, warmup, GPU p10, p50, p90 and steady.
        line = ("row_tail_49       new               1          60      8541.0     13580.0     19868.7"
                "     10023.7              38651          318512           1")
        text = job((self.CARD, "harness", 0, line + "\n    M2V-MATRIX time harness-new/row_tail_49 9996.475"))
        leg = results.parse_job(text)[self.CARD]
        self.assertEqual(results.harness_budget(self.CARD, leg),
                         ([], ["time harness-new/row_tail_49 (harness): recorded, no time bar on 10de:2c19: "
                               "GPU p10 8541.0, p50 13580.0, p90 19868.7, steady 10023.7 us"]))
        # row_tail_27730's line, its p50 shown with the rest.
        line_30 = line.replace("row_tail_49 ", "row_tail_27730")
        text = job((self.CARD, "harness", 0, line_30 + "\n    M2V-MATRIX time harness-new/row_tail_27730 1500.0"))
        self.assertEqual(results.harness_budget(self.CARD, results.parse_job(text)[self.CARD])[1],
                         ["time harness-new/row_tail_27730 (harness): recorded, no time bar on 10de:2c19: "
                          "GPU p10 8541.0, p50 13580.0, p90 19868.7, steady 10023.7 us"])
        # On another card the row is timed as any other and shows no such line.
        text = job(("10de:2204", "harness", 0, line + "\n    M2V-MATRIX time harness-new/row_tail_49 9996.475"))
        self.assertEqual(results.harness_budget("10de:2204", results.parse_job(text)["10de:2204"]), ([], []))
        # Each entry names its evidence, its job and what removes it.
        for row in self.ROWS:
            why = results.RECORD_ONLY_TIMES[self.CARD][row]
            self.assertIn("m3-max-97800", why)
            self.assertIn("one level in 3 processes", why)

    def test_the_5080_s_row_tail_27730_records_its_steady_and_p50_as_the_other_two_do(self):
        steady, p50 = results.HARNESS_NEW + "row_tail_27730", results.HARNESS_GPU + "new/row_tail_27730"
        bases = {leg: {steady: 1500.0, p50: 2440.0} for leg in self.LEGS}
        # Its steady at twice the base's: no outlier, nothing parked.
        times = dict(bases, **{self.CARD: {steady: 3000.0, p50: 2440.0}})
        self.assertEqual(results.time_outliers(times, bases), ({}, {}))
        # Its p50 at twice the base's on the 5080: no outlier either.
        times = dict(bases, **{self.CARD: {steady: 1500.0, p50: 4880.0}})
        self.assertEqual(results.time_outliers(times, bases), ({}, {}))
        # The same p50 on the RTX 3090 stays parked, and row_tail_49's p50 on the 5080 fails nothing.
        times = dict(bases, **{"10de:2204": {steady: 1500.0, p50: 4880.0}})
        self.assertEqual(results.time_outliers(times, bases)[0], {})
        p50_49 = results.HARNESS_GPU + "new/row_tail_49"
        bases = {leg: {p50_49: 19400.0} for leg in self.LEGS}
        times = dict(bases, **{self.CARD: {p50_49: 38800.0}})
        self.assertEqual(results.time_outliers(times, bases)[0], {})

    def test_the_5080_s_sampling_deep_512x512x16_takes_no_time_bar_there(self):
        # Its steady takes one of two levels a process on the 5080 at every commit, so a tip process at
        # the higher level over a base process at the lower (81.3 over 51.2 us, pin 2868a1c5a4's first
        # pass) is no outlier there and retimes nothing; on the RTX 3090 the same ratio stays one.
        row = results.HARNESS_NEW + "sampling_deep_512x512x16"
        bases = {leg: {row: 51.2} for leg in self.LEGS}
        times = dict(bases, **{self.CARD: {row: 81.3}})
        self.assertEqual(results.time_outliers(times, bases), ({}, {}))
        self.assertEqual(results.outliers_to_retime(results.outlier_keys(times, bases)), {})
        times = dict(bases, **{"10de:2204": {row: 81.3}})
        self.assertEqual(list(results.time_outliers(times, bases)[0]), ["10de:2204"])
        # Its entry names the pins' readings, the alternated jobs and what removes it.
        why = results.RECORD_ONLY_TIMES[self.CARD]["sampling_deep_512x512x16"]
        for name in ("2868a1c5a4", "1d75f200c1", "m3-max-104208", "104234", "6 of 12", "one level in 3 processes"):
            self.assertIn(name, why)


if __name__ == "__main__":
    unittest.main()
