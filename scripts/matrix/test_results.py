"""The matrix's reading of job output and its rules, on inputs whose answers are known.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/matrix

The job output below is nextest's own layout (0.9.140 and 0.9.151 print it alike): status lines,
the summary, then each test's captured output, indented, after a header naming the test.
"""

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
        self.assertEqual(self.spread_problems(25_890, 25_917, "10de:2c19@laptop"), [])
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

    def test_the_first_use_count_fails_on_any_change_and_where_the_leg_lacks_it(self):
        # How many first uses waited: 10 in each process on all 8 cards in
        # rounds ee1007a53b and d899f5bd24, so held equal to the base's either way.
        key = "harness-new/authored/first_use_waits"
        base = recs(metric={key: 10, "a/passes": 2})
        self.assertEqual(self.problems(recs(metric={key: 10, "a/passes": 2}), base), [])
        self.assertEqual(self.problems(recs(metric={key: 9, "a/passes": 2}), base), [f"metric {key}: 10 -> 9"])
        self.assertEqual(self.problems(recs(metric={key: 11, "a/passes": 2}), base),
                         [f"metric {key}: 10 -> 11"])
        self.assertEqual(self.problems(recs(metric={"a/passes": 2}), base), [
            f"metric {key}: 10 -> none: recorded at the base and not now (a play that did not finish its "
            "range, a row whose check failed)"])

    def test_a_parked_metric_is_compared_with_nothing(self):
        gaps = "harness-new/two_queues/a_gap_with_b_count"
        self.assertEqual(self.problems(recs(metric={gaps: 9}), recs(metric={gaps: 4})), [])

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
        self.assertEqual(self.problems(recs(gauge={f"{results.PARKED_RECORDS[0]}w/buffers@100": 5}), None), [])

    def test_a_key_of_the_base_the_leg_lacks_is_named_on_its_line_and_fails_nothing(self):
        base = recs(metric={"a/x": 1, "a/kept": 1, "replay-rt/s/whole/passes": 3,
                            "harness-new/two_queues/a_gap_no_b_count": 4, "check-rt/s/frame_1/7": 5},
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
                   base={"harness": "0123456789abc"}, jobs=["1"], problems=[], parked=[])
        self.assertEqual(results.verdict_line("8086:a7a0", leg),
                         "PASS 8086:a7a0  Intel(R) Iris(R) Xe Graphics (RPL-P) Mesa on n: "
                         "harness exit 0; 2 records; base 0123456789; jobs 1; two_queues crossed gaps: "
                         "a_gap_crossed_count 0, wait_a_gap_crossed_count 1")

    def test_the_golden_table_moving_fails(self):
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
            self.assertEqual(len(results.golden_table_moved(leg)), int(moved), text)
        leg = results.parse_job(job(("cpu", "workspace", 100, changed)))["cpu"]
        self.assertIn("333 cell(s) changed under an unchanged key and 0 under a changed profile",
                      results.golden_table_moved(leg)[0])

    def test_a_changed_harness_leaves_its_own_counts_uncompared(self):
        base = recs(metric={"harness-new/authored/pipelines_created": 8, "rt/submissions": 3})
        now = recs(metric={"harness-new/authored/pipelines_created": 10, "rt/submissions": 4})
        self.assertEqual(self.problems(now, results.base_records(base, True, True)),
                         ["metric harness-new/authored/pipelines_created: 8 -> 10",
                          "metric rt/submissions: 3 -> 4"])
        self.assertEqual(self.problems(now, results.base_records(base, False, True)),
                         ["metric rt/submissions: 3 -> 4"])

    def test_a_base_from_another_node_compares_no_count_of_instructions(self):
        base = recs(metric={"rt/submissions": 3}, gauge={"rt/buffers@drop": 0},
                    instructions={"instruction_counter/per_1000_iterations": 2000})
        now = recs(metric={"rt/submissions": 4}, gauge={"rt/buffers@drop": 0},
                   instructions={"instruction_counter/per_1000_iterations": 2100})
        self.assertEqual(self.problems(now, results.base_records(base, True, True)),
                         ["metric rt/submissions: 3 -> 4",
                          "instructions instruction_counter/per_1000_iterations: 2000 -> 2100 (+5.0%)"])
        other = results.base_records(base, True, False)
        self.assertEqual(other["instructions"], {})
        self.assertEqual(self.problems(now, other), ["metric rt/submissions: 3 -> 4"])

    def test_record_problems_leave_a_failed_suite_to_its_own_line(self):
        leg = leg_of(recs(gauge={"l/b@drop": 1}), code=100)
        leg["suites"]["rt"]["problems"] = ["record metric a/x: recorded twice"]
        records = results.leg_records(leg)[0]
        rules = ["record metric a/x: recorded twice", "gauge l/b: 1 live at device drop"]
        self.assertEqual(results.record_problems(leg, records, None), rules)
        self.assertEqual(results.leg_problems(leg, records, None), ["suite rt exited 100"] + rules)

    def test_a_suite_marked_as_run_that_printed_no_record_is_a_problem(self):
        # The harness command's, marked as run: each of its rows prints records.
        leg = leg_of(recs())
        leg["suites"]["rt"].update(run=0, ran=True)
        self.assertEqual(results.records_missing(leg), ["suite rt: ran and printed no record"])
        leg["suites"]["rt"]["records"] = recs(gauge={"harness-new/frame/b@drop": 0})
        self.assertEqual(results.records_missing(leg), [])
        # A suite of tests, which print none, and a play's records alone are not held to it.
        for run in (1247, 0):
            leg = leg_of(recs())
            leg["suites"]["rt"]["run"] = run
            self.assertEqual(results.records_missing(leg), [])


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
        ancestors = [("c3", stored("other", **{self.LEG: ["rt", "harness"]})),
                     ("c2", {"harness_tree": "k", **stored(**{self.LEG: ["harness"]})}),
                     ("c1", stored("k", **{self.LEG: ["harness"]}))]
        self.assertEqual(self.bases(ancestors), {"rt": "c3", "harness": "c1"})
        self.assertEqual(self.bases(ancestors, key="new"), {"rt": "c3"})
        self.assertEqual(self.bases(ancestors, key=None), {"rt": "c3"})
        self.assertEqual(self.bases(ancestors, key="new", any_key=True), {"rt": "c3", "harness": "c3"})


class HarnessBudgetTests(unittest.TestCase):
    def budget(self, leg_id, counts):
        return results.harness_budget(leg_id, leg_of(recs(instructions=counts)))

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
        self.assertEqual(suite["problems"], [])
        self.assertEqual(suite["records"]["gauge"], {"harness-new/device/blocks@drop": 0,
                                                     "harness-new/creates/device/blocks@drop": 0,
                                                     "harness-new/create_64MiB/buffers@100": 0})
        self.assertEqual(suite["records"]["metric"], {"harness-new/device/stamps_not_available": 0,
                                                      "harness-new/creates/device/stamps_not_available": 0,
                                                      "harness-new/create_64MiB/first_allocations": 1})
        # Without the program, the device's totals and gauges would be recorded twice.
        self.assertEqual(results.parse_suite(others + creates)["problems"],
                         ["record metric harness-new/device/stamps_not_available: recorded twice",
                          "record gauge harness-new/device/blocks@drop: recorded twice"])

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
                   base={"harness": "0123456789abc"}, jobs=["1"], problems=["harness budget frame: past"],
                   parked=["a parked line"])
        self.assertEqual(results.verdict_line("1002:744c", leg),
                         "FAIL 1002:744c  AMD Radeon RX 7900 XTX radv on n: harness exit 0; 1 records; base "
                         "0123456789; jobs 1 | harness budget frame: past | parked: 1 (a parked line)")
        leg.update(verdict="pass", base={}, problems=[], parked=[])
        self.assertEqual(results.verdict_line("1002:744c", leg),
                         "PASS 1002:744c  AMD Radeon RX 7900 XTX radv on n: harness exit 0; 1 records; no base; "
                         "jobs 1")
        leg.update(base={"rt": "aaaaaaaaaaaa", "harness": "aaaaaaaaaaaa"})
        self.assertIn("; base aaaaaaaaaa; ", results.verdict_line("1002:744c", leg))
        leg.update(base={"rt": "bbbbbbbbbbbb", "harness": "aaaaaaaaaaaa"})
        self.assertIn("; base bbbbbbbbbb (rt), aaaaaaaaaa (harness); ", results.verdict_line("1002:744c", leg))


if __name__ == "__main__":
    unittest.main()
