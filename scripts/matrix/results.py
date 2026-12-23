"""The matrix's reading of its jobs' output and its comparison rules (docs/VALIDATION.md, "The
matrix"). Pure functions over text and dictionaries: `test_results.py` checks each one.

A test records a value as a line `M2V-MATRIX <kind> <test>/<name> <value>` on its standard
output: a count, or for `time` microseconds, decimals allowed. nextest shows a passing test's
output only when asked, so every nextest run whose records a leg keeps takes NEXTEST_OUT, and its
output, standard error joined, goes through the awk program KEEP. `parse_suite` reads one suite's
output; `parse_job` reads a job that prints, per leg, `M2V-LEG <leg> begin`,
`M2V-DEVICE <leg> <field> <value>` lines, then each suite's output followed by
`M2V-SUITE <leg> <suite> exit <code>`.
"""

import hashlib
import math
import re
import statistics
from fractions import Fraction
from pathlib import Path

#: `size` is the size a harness row whose size follows the device ran at, which nothing judges.
KINDS = ("metric", "instructions", "gauge", "time", "size", "locks")
#: A gauge's key ends in the point it was read at.
GAUGE_POINTS = ("100", "200", "busy1", "busy2", "drop")
#: The pairs of points a gauge holds still between, first and second: loop iterations 100 and
#: 200, and the churn rows' two busy reads: the first after the first iteration past 1,280 of the
#: device's events since their quiet read after the 200th (the runtime's 1,024 idle events and a
#: margin of 256), the second as many iterations past it or after the 1,200th, the later.
FLAT_PAIRS = (("100", "200"), ("busy1", "busy2"))
#: The runtime's memory pool's gauges, by their last key component: its `VkDeviceMemory`
#: allocations. The pool frees an idle allocation once 250 ms and 1,024 of the device's events
#: have passed since it went idle (memory.rs's IDLE_AGE_NANOS, IDLE_EVENTS), so allocations an
#: earlier workload left idle may go between a later one's iterations 100 and 200. Such a gauge
#: fails only if it rises between the points of a pair (FLAT_PAIRS); at @drop it is 0 like any
#: other.
POOL_GAUGES = ("blocks",)
#: `instructions` may grow by this fraction over the base before it fails.
INSTRUCTIONS_BAND = 0.01
#: Record keys, by prefix, whose `metric` fails where it differs from the base's either way, and
#: where the base has it and the leg does not: the replay player's judged totals of a play on the
#: runtime (`replay-rt/STREAM/RANGE/NAME`, the validation crate's `judged_records`), each shown
#: equal between two plays of one stream at one commit on one card but those PLAY_BANDED holds to
#: a band and the barriers PLAY_SUM holds by their sum, which a play that did not finish its range
#: does not print; and the harness's idle rows' counts
#: (`harness-new/idle_frees/...`, `harness-new/idle_frees_under_commits/...`): their frees, a
#: number each row makes, those passed over and those of the quiet second, which a row whose
#: check failed does not print; and how many first uses of a pipeline waited while it was made
#: over a harness set's workloads (`harness-new/<set>/first_use_waits`), 10 in each process of the
#: authored set on all 8 cards (rounds ee1007a53b and d899f5bd24), whose times FIRST_USE_TIMES parks.
EQUAL_METRICS = ("replay-", "harness-new/idle_frees", "harness-new/authored/first_use_waits",
                 "harness-new/described/first_use_waits")
#: The slow-reuse row's counts, each held at its value on every card with no base: the long
#: Private allocations it made, one for each of its three lengths, the idle allocations it freed
#: and the Private allocations it made again within a second of a free. A leg whose base has one
#: and that does not fails too, as EQUAL_METRICS' do.
SLOW_REUSE = {"harness-new/slow_reuse/makes": 3, "harness-new/slow_reuse/frees": 0,
              "harness-new/slow_reuse/remade": 0}
#: A play's judged totals on the runtime (`replay-rt/STREAM/RANGE/NAME`) that follow the runtime's
#: grouping of command buffers into submissions, by NAME: a command buffer goes alone while its
#: queue has room and joins a held group while it has none, room comes from completions, and a
#: group about to go takes each command buffer already committed and ready behind it (submit.rs's
#: takes_next), which the host's thread timing decides, so two plays of one stream at one commit
#: on one card differ by a few (70,525 and 70,526
#: submissions on the RTX 5080). They are the submissions, and the barriers the submit thread
#: records as it sends one (`submit_barriers`: the moves home of the textures its uploads keep,
#: its last upload's end, and the like), whose count follows which submission takes an upload.
#: Each fails only where it differs from the base's by more than PLAY_BAND either way, where a
#: change to what a frame or an upload submits moves it by thousands; the round shows it beside the
#: base's every time (play_band_lines).
PLAY_RECORDS = "replay-rt/"
PLAY_BANDED = ("submissions", "submit_barriers")
PLAY_BAND = 0.001
#: A card's measured run-to-run spread of one play's PLAY_BANDED total, by card (card_of) and record
#: key: (lowest, highest, why). Where the leg's value and its base's both lie within the spread, the
#: total passes, past PLAY_BAND or not; where either lies outside it, PLAY_BAND holds as on every
#: card, so a move past the spread's edges still fails. A row's why names the reads that give its
#: edges and the pair of commits between which neither the runtime nor the replay player changed and
#: the total still moved: the proof that the spread is the run's, not the code's.
PLAY_SPREADS = {
    "10de:2c19": {
        "replay-rt/3989224/whole/submit_barriers": (
            25_890, 25_917,
            "25904, 25898, 25908, 25901, 25917 and 25890 at a8ff253277, ca112378d2, 13d88d6e63, 910b1df471, "
            "951f9fe8df and 44bce65f9c (the RTX 2080 and 3090 read 25917 at each), and 951f9fe8df to "
            "44bce65f9c, with the runtime and the replay player byte-identical, moved it 27 (-0.104%), its "
            "encode_barriers 611609 at both"),
    },
}
#: A play's barriers in two parts, by NAME: those recorded at the program's calls
#: (`encode_barriers`) and the submit thread's (`submit_barriers`). One barrier can be counted in
#: either part by timing (the RTX 3090 read 510,600 and 10,004 on one stream, then 510,601 and
#: 10,003, the sum 520,604 at both), and the submit thread's own count follows how its barriers
#: group by submission (SUM_SITES; the RTX 5080 read 25,916, 25,917 and 25,909 on one stream at one
#: commit, its encode_barriers 684,962 at each). So where the leg and its base hold both parts, their
#: sum fails only past PLAY_SUM_BAND of the base's sum either way, and each part alone only past
#: PLAY_BAND of its base's either way. What it gives up: a change that moves a stream's barriers by
#: less than PLAY_SUM_BAND passes; a sum below 10,000 has a band of 0, so any barrier added or
#: dropped fails it. Where the base lacks a part, `encode_barriers` is held exact. The round shows
#: the sum, its delta from the base's sum and both parts beside the base's (play_band_lines).
PLAY_SUM = ("encode_barriers", "submit_barriers")
#: A play's PLAY_SUM band, a fraction of the base's sum: the sum fails only where it moves by more
#: than this fraction's whole barriers (71 of the RTX 5080's 710,878; 31 of the Iris's 313,181).
PLAY_SUM_BAND = Fraction(1, 10_000)
#: The end of a sum's failure line: the five sites where the submit thread records its barriers once
#: for all that a submission carries (a part of one, for the hand-overs), so their count follows the
#: grouping of command buffers into submissions, which completions and the host's thread timing
#: decide: the moves home of the
#: textures its uploads keep, in one barrier (take_uploads; a texture's move comes there or alone at
#: the program's first upload into it, whichever is first), the end of its last upload, one between
#: two of its uploads whose zero fills meet (order_fills), two around each side of the copies of
#: textures over a buffer it carries (over.rs's record_side), and the hand-overs of memory another
#: API shares (Upload::handing).
SUM_SITES = ("; five submit-thread sites group their barriers by submission, which timing decides (submit.rs): "
             "take_uploads' moves home, each submission's upload end, order_fills, the over copies' sides and the "
             "hand-overs")
#: A GPU's slowdown over the base fails past this multiple of the median slowdown...
TIME_OUTLIER = 1.25
#: ...of at least this many GPUs.
TIME_MIN_GPUS = 3
#: Harness rows whose time a card records and nothing judges, by card (card_of), then row, then why:
#: the row's two time records on that card, its time (the steady, `harness-new/<row>`) and its GPU
#: p50 (`harness-gpu-new/<row>`, parked on every card), take no part in the cross-GPU outlier judge,
#: neither as an outlier nor in the median the other cards' are judged against, and the leg shows
#: its GPU p10, p50, p90 and steady from the harness's line (record_only_lines). Its counts and
#: gauges stay judged as every row's, and the row stays timed on every other card. Each pair is a
#: hole in the matrix (docs/VALIDATION.md, "What the matrix does not judge yet"), joined by the
#: planner's ruling, and its why names the evidence, the job and what removes it.
RECORD_ONLY_REMOVED = "; removed by a later round on a newer driver that shows one level in 3 processes"
RECORD_ONLY_TIMES = {
    "10de:2c19": {
        "row_tail_49": ("per-run GPU times from 7.5 to 21.6 ms in one process of 200 timed runs (job "
                        "m3-max-97800), and no band or floor stable to 5% across seven processes (steady 8.0 "
                        "to 13.4 ms, p10 8.1 to 10.5 ms)" + RECORD_ONLY_REMOVED),
        "row_tail_27729": ("the same word stores as row_tail_49's, whose per-run GPU times job m3-max-97800 "
                           "read; across six processes of 200 timed runs (rounds 9d92813f53, 83d11b129c, "
                           "5607136977) steady 1.89 to 2.23 ms, p10 1.89 to 2.11 ms, p50 2.09 to 3.41 ms"
                           + RECORD_ONLY_REMOVED),
        "row_tail_27730": ("the same word stores as row_tail_49's, whose per-run GPU times job m3-max-97800 "
                           "read; across six processes of 200 timed runs (rounds 9d92813f53, 83d11b129c, "
                           "5607136977) steady 1.45 to 1.68 ms, p10 1.44 to 2.39 ms, p50 2.42 to 2.45 ms"
                           + RECORD_ONLY_REMOVED),
        "sampling_deep_512x512x16": ("one process's steady time at one of two levels, about 50 to 67 us or about 78 "
                                     "to 98 us, at every commit: the two harness processes of eight pins read "
                                     "59.3 and 71.6 (a8ff253277), 80.1 and 67.4 (ca112378d2), 91.2 and 67.3 "
                                     "(13d88d6e63), 83.4 and 53.5 (910b1df471), 75.2 and 97.6 (951f9fe8df), 62.9 "
                                     "and 93.9 (44bce65f9c), 51.2 and 84.4 (1d75f200c1), 81.3 and 83.2 us "
                                     "(2868a1c5a4); 24 processes alternated between 1d75f200c1 and 2868a1c5a4 "
                                     "(jobs m3-max-104208, 104213, 104216, 104230, 104232 and 104234) put each "
                                     "build's per-process p50 at the higher level in 6 of 12" + RECORD_ONLY_REMOVED),
    },
}

#: A second harness process's records on the same card at the same commit,
#: `harness-again-<runtime>/...` and `harness-again-gpu-<runtime>/...`: the round's second harness
#: item, whose output goes through the sed program AGAIN_KEEP, measures each row's spread between
#: two processes, from which a row's first bar is set.
HARNESS_AGAIN = "harness-again-"
AGAIN_KEEP = r"s#^M2V-MATRIX \([a-z]*\) harness-#M2V-MATRIX \1 harness-again-#"
#: A re-timed row's first reading, `harness-first/<row>`, in records stored before the alternated
#: pair (HARNESS_ALONE): their re-time's reading took the row's key and their first pass's stayed
#: under this mark. Shown with the samples of such a stored commit (time_samples), judged by nothing.
FIRST_READING = "harness-first/"
#: Record keys, by prefix, whose gauge @100-to-@200 flatness, metric base comparison and cross-GPU
#: time outliers are parked, recorded and judged by nothing (a gauge's @drop still fails): the
#: rows' GPU times (harness-gpu-<runtime>/, HARNESS_GPU), which harness_rows shows; the rows'
#: median runs (harness-p50-<runtime>/, HARNESS_P50), which two_level_rows reads; the quartiles,
#: mean and mix of a row's own instructions (OWN_SPREAD); a second process's records on the same
#: card at the same commit (HARNESS_AGAIN), which measure the spread between processes; the return
#: row's time (`harness-new/returns_to_fixed/took`), recorded and bounded by nothing; a harness
#: set's first-use times (FIRST_USE_TIMES); a re-timed row's first reading (FIRST_READING); the
#: two-queue row's gaps with a run of the other queue's in them and its counts of gaps
#: (TWO_QUEUE_GAPS), its crossed gaps' among them (TWO_QUEUE_CROSSED); and a play's checks
#: (PLAY_CHECKS), which its leg names where they differ from the base's.
#: Beside a row's own instructions per timed run (`harness-<runtime>/<row>/own_per_run`, the p50,
#: which the instructions gate holds), the same runs' 25th and 75th percentiles and their mean
#: (`instructions harness-p25-`, `harness-p75-`, `harness-mean-<runtime>/<row>/own_per_run`), and
#: where the 25th and 75th differ by more than 1%, the runs below the midpoint between them and
#: those from it (`metric harness-mix-<runtime>/<row>/own_runs_below`, `own_runs_above`): a row
#: whose runs took two levels shows both and its mix, where one p50 lands on either.
OWN_SPREAD = ("harness-p25-", "harness-p75-", "harness-mean-", "harness-mix-")
#: A harness set's first-use times (`harness-new/<set>/first_use_wait_total`, `.../first_use_wait_longest`):
#: the time its first uses of a pipeline waited while the pipeline was made on the encoding thread,
#: driver compiles against a cold driver cache, which two processes of one commit on one card read
#: 25,841 and 16,975 us (the Radeon 780M, round ee1007a53b). Shown, never timed once more, judged by
#: nothing: the count beside them is held exactly (EQUAL_METRICS), and a make that grows slower at
#: the same count passes.
FIRST_USE_TIMES = ("harness-new/authored/first_use_wait_", "harness-new/described/first_use_wait_")
#: The two-queue row's gaps of its backlog (queue A) with a run of the other queue's (queue B) in
#: them, read from the GPU times recorded, `harness-new/two_queues/a_gap_with_b_p50` and `_p90`, and
#: in its signalled part `wait_a_gap_with_b_p50` and `_p90`: a gap that holds a run of B's takes
#: one of two levels, so its percentiles move between processes on unchanged code. With them, each
#: part's counts of its gaps with a run of B's in them and without (`..._count`), which timing
#: decides. Recorded and shown, judged by nothing. The gaps without a run of B's in them
#: (`a_gap_no_b_p50` and its kin) are judged as any harness row's time.
TWO_QUEUE_GAPS = tuple(f"harness-new/two_queues/{part}a_gap_{kind}"
                       for part in ("", "wait_") for kind in ("with_b", "no_b_count", "crossed_count"))
#: The two-queue row's counts, per part, of its backlog's gaps whose placed GPU times cross, the
#: next start before the last end (`harness-new/two_queues/a_gap_crossed_count`, and in its
#: signalled part `wait_a_gap_crossed_count`), which the harness times in neither kind: how often
#: the runtime's pairing of the GPU's clock with the host's moved or was read again between two
#: placements on one queue, which follows the card's clock reads, not the runtime's work. Record
#: only, as a driver's threads' instruction counts are (`.../others_per_run`): parked
#: (TWO_QUEUE_GAPS), never gated, and shown on the leg's line (verdict_line).
TWO_QUEUE_CROSSED = tuple(f"harness-new/two_queues/{part}a_gap_crossed_count" for part in ("", "wait_"))
#: A play's checks (`check-rt/STREAM/frame_F/OBJECT`, the validation crate's `judged_records`): the
#: first 48 bits of the SHA-256 of what the play read back of an object at a frame. A digest is no
#: count, so no rule for counts holds it, and it is not held equal to the base's yet: two plays of
#: one stream at one commit on one card must be shown to agree at every frame checked first. A leg
#: names each that differs from its base's (changed_checks).
PLAY_CHECKS = "check-rt/"
PARKED_RECORDS = ("harness-gpu-", "harness-p50-", *OWN_SPREAD, HARNESS_AGAIN,
                  "harness-new/returns_to_fixed/took", *FIRST_USE_TIMES, FIRST_READING, *TWO_QUEUE_GAPS,
                  PLAY_CHECKS)
#: The return row's most Private bytes (RETURN_MOST): at most RETURN_BOUND on every card, the
#: highest H1 and H2 read (518,848,512) and one unit more, and within one unit, RETURN_UNIT (the
#: Private class's block, 16 MiB), of the card's own base either way.
RETURN_MOST = "harness-new/returns_to_fixed/most_bytes"
RETURN_BOUND = 535_625_728
RETURN_UNIT = 16 << 20

#: The phrase that opens the subject of a commit allowed to change the golden table's output: the
#: translator's output through `Device::from_queries` moves only in such a commit. Only the
#: subject's start counts, so a message that merely quotes the phrase exempts nothing.
GOLDEN_FIX = "old-runtime regression fix"
#: The golden hash table's test (crates/metal2vulkan/src/tests/golden_hashes.rs) compiles through
#: `Device::from_queries`. Its failure names the cells that changed under an unchanged key and
#: those under a changed profile fingerprint: either is the table's output moving.
GOLDEN_CHANGED = re.compile(r"output changed under an unchanged key: (\d+) cell")
GOLDEN_PROFILE = re.compile(r"(\d+) under a changed profile fingerprint")

RECORD = re.compile(r"^\s*M2V-MATRIX (\S+) (\S+) (\S+)\s*$")
#: A record's key: `<test>/<name>`, each part one or more characters.
RECORD_KEY = re.compile(r"[^/]+/.+")
#: A line that opens as a record does. One that is neither a record (RECORD) nor an uncounted one
#: (UNCOUNTED), such as a key with a space in it, is its leg's problem, never skipped.
RECORD_LINE = re.compile(r"^\s*M2V-MATRIX ")
#: A test's record it did not count on this node (the lock budget's, where the node names no
#: event): `M2V-MATRIX uncounted <test>/<name>`. Its leg's line says `not counted`.
UNCOUNTED = re.compile(r"^\s*M2V-MATRIX uncounted (\S+)\s*$")
#: A passing test's line saying it skipped, as KEEP writes it: the test, then its line.
SKIPPED = re.compile(r"^M2V-SKIPPED (\S+) (.*?)\s*$")
LEG = re.compile(r"^M2V-LEG (\S+) begin\s*$")
DEVICE = re.compile(r"^M2V-DEVICE (\S+) (\S+) (.*?)\s*$")
SUITE = re.compile(r"^M2V-SUITE (\S+) (\S+) exit (-?\d+)\s*$")
# nextest: `Summary [   0.003s] 2 tests run: 1 passed, 1 failed, 0 skipped`.
NEXTEST_SUMMARY = re.compile(r"^\s*Summary \[[^\]]*\]\s+(\d+) tests? run: (\d+) passed")
# nextest's status line of a test that did not pass, as the run prints it.
NEXTEST_FAILED = re.compile(
    r"^\s*(FAIL|SIGSEGV|SIGABRT|SIGBUS|SIGILL|SIGKILL|SIGTERM|ABORT|TIMEOUT|LEAK-FAIL)"
    r" \[[^\]]*\]\s+(?:\(\s*\d+/\d+\)\s+)?(\S+ \S+)"
)
# libtest (doctests): `test result: ok. 12 passed; 0 failed; 1 ignored; ...`.
LIBTEST_RESULT = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed")
LIBTEST_FAILED = re.compile(r"^test (.+) \.\.\. FAILED\s*$")
# The harness command's line for a workload that failed on one runtime.
HARNESS_FAILED = re.compile(r"^\s*M2V-FAILED (\S+)\s*$")
# The harness command's line of a row on the runtime: the row, `new`, its dispatches, its warmup
# runs (`~` before a count the time did not settle in), then its GPU p10, p50, p90 and steady.
HARNESS_ROW = re.compile(r"^(\S+)\s+new\s+\d+\s+~?\d+\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)(?:\s|$)")

#: The output options of a nextest run whose records a leg keeps: every test's captured output,
#: a passing test's as well, printed after the run's summary line, where KEEP reads it.
NEXTEST_OUT = "--success-output final --failure-output final"
#: The words that open a device test's card line: the line naming the form its device took (the
#: row_tail exchange's QXCARD; the simd NaN test's NANCARD, NANEMU and NANQUAD; the set-layout
#: test's TAILCARD, the elements of set 1's fetch tail, 0 without one), that path's
#: evidence that it ran on the card.
CARD_LINES = ("QXCARD", "NANCARD", "NANEMU", "NANQUAD", "TAILCARD")
#: The awk program a NEXTEST_OUT run's output goes through before a leg keeps it: every line through
#: the summary line, then the output of a test that did not pass whole, and of a passing test's
#: output its records, its card lines and, behind the test's name (SKIPPED), its lines that say it
#: skipped: a test that returned with its condition unmet passes, and nothing else tells it apart.
KEEP = r"""f == 0 { print; if ($0 ~ /^ *Summary \[/) f = 1; next }
/^ +[A-Z][A-Z-]* +\[ *[0-9.]+s\]/ { k = ($1 != "PASS"); t = $NF }
!k && /SKIPPED/ { sub(/^ */, ""); print "M2V-SKIPPED " t " " $0; next }
k || /M2V-MATRIX / || /^ *(""" + "|".join(CARD_LINES) + r""") / { print }"""


def empty_records():
    return {kind: {} for kind in KINDS}


def parse_suite(lines):
    """One suite's output: tests run and passed, the tests that failed, and its records, with
    the problems of the records themselves (a line that opens as a record and is not one, an
    unknown kind, a key that is not `<test>/<name>`, a value that is not a count, a key recorded
    twice, a gauge key without its point). A key recorded twice keeps its first value and is
    listed, by kind, in `duplicated`. `rows`: the harness's row lines (HARNESS_ROW), {row: (GPU
    p10, p50, p90, steady)}, the first of a row's kept. `skipped`: {test: its SKIPPED lines, each
    once}, of the tests that passed."""
    run = passed = 0
    rows = {}
    failed, problems = [], []
    records = empty_records()
    duplicated = set()
    uncounted = []
    skipped = {}
    golden = dict(changed=0, profile=0)
    summary = False
    for line in lines:
        for kind, pattern in (("changed", GOLDEN_CHANGED), ("profile", GOLDEN_PROFILE)):
            m = pattern.search(line)
            if m:
                golden[kind] = max(golden[kind], int(m.group(1)))
        m = NEXTEST_SUMMARY.match(line)
        if m and not summary:
            summary = True
            run, passed = int(m.group(1)), int(m.group(2))
            continue
        m = LIBTEST_RESULT.match(line)
        if m:
            run += int(m.group(1)) + int(m.group(2))
            passed += int(m.group(1))
            continue
        m = NEXTEST_FAILED.match(line) or LIBTEST_FAILED.match(line) or HARNESS_FAILED.match(line)
        if m:
            name = m.group(m.lastindex)
            if name not in failed:
                failed.append(name)
            continue
        m = UNCOUNTED.match(line)
        if m:
            if m.group(1) not in uncounted:
                uncounted.append(m.group(1))
            continue
        m = SKIPPED.match(line)
        if m:
            said = skipped.setdefault(m.group(1), [])
            if m.group(2) not in said:
                said.append(m.group(2))
            continue
        m = RECORD.match(line)
        if m:
            kind, key, value = m.groups()
            if kind not in KINDS:
                problems.append(f"record {key}: unknown kind {kind}")
            elif not RECORD_KEY.fullmatch(key):
                problems.append(f"record {kind} {key}: the key is not <test>/<name>")
            elif not (re.fullmatch(r"\d+(\.\d+)?", value) if kind == "time" else value.isdigit()):
                problems.append(f"record {kind} {key}: {value} is not a "
                                + ("duration" if kind == "time" else "count"))
            elif kind == "gauge" and key.rpartition("@")[2] not in GAUGE_POINTS:
                problems.append(f"gauge {key}: the key ends in none of "
                                + ", ".join(f"@{point}" for point in GAUGE_POINTS))
            elif key in records[kind]:
                problems.append(f"record {kind} {key}: recorded twice")
                duplicated.add((kind, key))
            else:
                records[kind][key] = float(value) if kind == "time" else int(value)
            continue
        if RECORD_LINE.match(line):
            problems.append(f"record line {line.strip()!r}: not M2V-MATRIX <kind> <test>/<name> <value>")
            continue
        m = HARNESS_ROW.match(line)
        if m:
            rows.setdefault(m.group(1), tuple(float(v) for v in m.groups()[1:]))
    return dict(run=run, passed=passed, failed=failed, records=records, problems=problems,
                golden=golden, duplicated=duplicated, uncounted=uncounted, skipped=skipped,
                rows=rows)


def parse_job(text):
    """A job's legs: {leg: {"device": {field: value}, "suites": {suite: parsed suite + "exit"}}}.
    Output between a leg's markers belongs to the suite whose `M2V-SUITE` line ends it."""
    legs, leg, buffer = {}, None, []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        m = LEG.match(line)
        if m:
            leg = legs.setdefault(m.group(1), dict(device={}, suites={}))
            buffer = []
            continue
        m = DEVICE.match(line)
        if m and m.group(1) in legs:
            legs[m.group(1)]["device"].setdefault(m.group(2), m.group(3))
            continue
        m = SUITE.match(line)
        if m and m.group(1) in legs:
            suite = parse_suite(buffer)
            suite["exit"] = int(m.group(3))
            legs[m.group(1)]["suites"][m.group(2)] = suite
            buffer = []
            continue
        if leg is not None:
            buffer.append(line)
    return legs


def leg_records(leg):
    """A leg's records over its suites, and the problems of a key two suites both recorded."""
    records, problems = empty_records(), []
    for suite in leg["suites"].values():
        for kind, values in suite["records"].items():
            for key, value in values.items():
                if key in records[kind]:
                    problems.append(f"record {kind} {key}: recorded by two suites")
                records[kind][key] = value
    return records, problems


def leg_uncounted(leg):
    """The records a leg's suites said they did not count (UNCOUNTED), sorted, each once."""
    return sorted({key for suite in leg["suites"].values() for key in suite.get("uncounted", [])})


def leg_skipped(leg):
    """The tests of a leg's suites that passed and said they skipped (SKIPPED), sorted, each once."""
    return sorted({test for suite in leg["suites"].values() for test in suite.get("skipped", ())})


def new_skips(leg, bases):
    """The tests of LEG that skipped and did not at its base, sorted: each suite against its own
    base in BASES ({suite: the base's stored suite}). None where no base says what it skipped (one
    stored before skips were)."""
    told = {name: suite for name, suite in bases.items() if "skipped" in suite}
    if not told:
        return None
    return sorted({test for name, suite in told.items()
                   for test in leg["suites"].get(name, {}).get("skipped", ()) if test not in suite["skipped"]})


#: Record keys, by prefix, that the harness measures: its counts sum over its own workloads, so,
#: like its times, they compare only with a base the same harness measured.
HARNESS_RECORDS = "harness-"
#: The harness crate, whose files key the harness's records (harness_key).
HARNESS_CRATE = "crates/metal2vulkan-harness"
#: The crate's files the timed binary cannot hold, left out of the harness key: its integration
#: tests and its unit tests' module.
HARNESS_KEY_LEAVES_OUT = ("tests/", "src/tests.rs")
#: A stored document's field holding the harness key it was measured under. A document from
#: before the key holds `harness_tree` (the crate's whole tree) instead, which no key equals.
HARNESS_KEY = "harness_key"


def harness_key(listing):
    """The harness key of one commit, from LISTING, `git ls-tree -r <commit>:<HARNESS_CRATE>`'s
    output (`<mode> <type> <object>` and a tab before each file's path from the crate's root): a
    digest of every file's line but those HARNESS_KEY_LEAVES_OUT names (a directory by a trailing
    `/`, else one file). Any other file's change, a comment's among them, changes it. None where
    the listing names no file (no crate at that commit), which no stored key equals."""
    kept = []
    for line in listing.splitlines():
        _, tab, path = line.partition("\t")
        if not tab:
            raise ValueError(f"not a line of git ls-tree: {line!r}")
        if any(path.startswith(out) if out.endswith("/") else path == out
               for out in HARNESS_KEY_LEAVES_OUT):
            continue
        kept.append(line)
    return hashlib.sha1("\n".join(sorted(kept)).encode()).hexdigest() if listing.strip() else None


#: The suites of the round's harness items (round.py's HARNESS_KINDS), whose records the harness
#: measured: the harness item's own first (HARNESS_SUITE), its rows' re-time folded in (fold_retime).
HARNESS_SUITE = "harness"
HARNESS_SUITES = (HARNESS_SUITE, "harness-again", "harness-retime")


def suite_bases(leg_id, suites, ancestors, key, any_key=False):
    """Each of SUITES' base for LEG_ID, {suite: (sha, document)}, from ANCESTORS, the stored
    documents of the commit's first-parent ancestors as (sha, document), nearest first: for each
    suite, the nearest document holding LEG_ID in that suite, so a later document without it hides
    nothing; for a harness suite (HARNESS_SUITES), the nearest under the harness KEY (HARNESS_KEY;
    a KEY of None has none), or under any key where ANY_KEY. A suite with no such document has no
    base."""
    found = {}
    for sha, doc in ancestors:
        held = doc.get("legs", {}).get(leg_id, {}).get("suites", {})
        same_key = any_key or (key is not None and doc.get(HARNESS_KEY) == key)
        for name in suites:
            if name not in found and name in held and (same_key or name not in HARNESS_SUITES):
                found[name] = (sha, doc)
        if len(found) == len(suites):
            break
    return found


#: The kinds a base measured on another node does not compare: a count of instructions follows the
#: node's CPU, and a time its host too (HARNESS_ALONE's RTX 3090 on a Thunderbolt link).
NODE_KINDS = ("instructions", "time")


def base_records(records, same_harness, same_node):
    """The base's RECORDS a leg is judged against: those the harness measured only under the same
    harness (SAME_HARNESS), and the NODE_KINDS only where the base ran on the leg's node
    (SAME_NODE)."""
    return {kind: {} if kind in NODE_KINDS and not same_node else
            {key: value for key, value in values.items()
             if same_harness or not key.startswith(HARNESS_RECORDS)}
            for kind, values in records.items()}


#: The lock budget's records (`crates/metal2vulkan-runtime/src/tests/locks.rs`): the locked
#: instructions per million added commands of each kind, measured on a node whose matrix setup
#: names its CPU's locked-instruction event (`M2V_LOCK_EVENT`). The test holds the bound; the
#: matrix holds that the measurement ran where the node names the event, and carries the values.
LOCK_BUDGET = ("lock_budget/draw", "lock_budget/bound_draw", "lock_budget/dispatch")
#: A node setup's export of the event.
LOCK_EVENT = re.compile(r"\bM2V_LOCK_EVENT=\S")


def names_lock_event(setup):
    """Whether a node's matrix setup (its shell, `matrix.json`'s `setup`) names the
    locked-instruction event."""
    return bool(LOCK_EVENT.search(setup or ""))


def lock_budget_missing(records, named):
    """Each lock budget record a leg's RECORDS lack, where its node names the event (NAMED): the
    budget then measures, and a leg that printed no measurement fails. Elsewhere none: a node that
    names no event measures nothing."""
    if not named:
        return []
    return [f"lock budget {key}: not measured, though the node's setup names M2V_LOCK_EVENT"
            for key in LOCK_BUDGET if key not in records["locks"]]


def card_of(leg_id):
    """The card LEG_ID runs on, by its PCI vendor:device: the leg's name, or an extra leg's
    (extra_leg_id) before its `@`."""
    return leg_id.split("@", 1)[0]


def time_row(key):
    """The harness row whose time record KEY is: its time (`harness-new/<row>`) or its GPU p50
    (`harness-gpu-new/<row>`); else None."""
    for prefix in (HARNESS_NEW, f"{HARNESS_GPU}new/"):
        if key.startswith(prefix):
            return key[len(prefix):]
    return None


def record_only(leg_id, key):
    """Whether KEY is a harness row's time record that LEG_ID's card records and nothing judges
    (RECORD_ONLY_TIMES)."""
    return time_row(key) in RECORD_ONLY_TIMES.get(card_of(leg_id), {})


def extra_leg_id(card, node):
    """The name of CARD's leg on NODE where the lab holds the card on more than one node and the
    matrix config's `record_nodes` names another as the card's leg of record: `card@node`."""
    return f"{card}@{node}"


def leg_parked(leg, records):
    """The leg's parked gauges (PARKED_RECORDS'), one line each."""
    out = []
    gauges = records["gauge"]
    for key, value in sorted(gauges.items()):
        name, _, point = key.rpartition("@")
        was = flat_first(gauges, name, point)
        if was is not None and name.startswith(PARKED_RECORDS) and value != was[1]:
            out.append(f"gauge {name}: {was[1]} at {read_at(was[0])}, {value} at {point}")
    return out


def read_at(point):
    """A gauge's first point as a problem names it: `iteration 100`, or a busy read's own name."""
    return f"iteration {point}" if point.isdigit() else point


def flat_first(gauges, name, point):
    """Where POINT is the second of a pair (FLAT_PAIRS) and GAUGES hold NAME's read at its first:
    that first point and its value; None otherwise."""
    first = next((first for first, second in FLAT_PAIRS if second == point), None)
    if first is None or f"{name}@{first}" not in gauges:
        return None
    return first, gauges[f"{name}@{first}"]


def half_pairs(gauges):
    """The problems of GAUGES read at one point of a pair (FLAT_PAIRS) and not at the other: the read
    that is there is held to nothing. A parked gauge's (PARKED_RECORDS) is held to nothing anyway,
    and one read only at the device's drop has no pair."""
    problems = []
    for key, value in sorted(gauges.items()):
        name, _, point = key.rpartition("@")
        other = next((pair[pair[0] == point] for pair in FLAT_PAIRS if point in pair), None)
        if other is not None and f"{name}@{other}" not in gauges and not name.startswith(PARKED_RECORDS):
            problems.append(f"gauge {name}: {value} at {read_at(point)} and no read at {read_at(other)} to "
                            "hold it to")
    return problems


#: The kinds of record a leg names where its base has one and it does not (vanished): the counts and
#: the gauges a check of its own prints each time it runs.
NAMED_KINDS = ("metric", "instructions", "gauge")
#: The most keys a leg's line names of a list that can grow with a suite (vanished,
#: changed_checks); past them it says how many more.
NAMED_KEYS = 12


def vanished(records, base):
    """The keys of BASE, a leg's base records (None: none), that its RECORDS lack, `<kind> <key>`,
    by kind: a check that stopped running prints nothing, and no rule that walks the records present
    sees it. Named on the leg's line (verdict_line) and failing nothing, since a test renamed or
    removed leaves its keys the same way. Left out: the metrics whose absence fails the leg
    (EQUAL_METRICS, SLOW_REUSE), the parked records (PARKED_RECORDS) and the times."""
    if base is None:
        return []
    return [f"{kind} {key}" for kind in NAMED_KINDS for key in sorted(base[kind])
            if key not in records[kind] and not key.startswith(PARKED_RECORDS)
            and not (kind == "metric" and (key.startswith(EQUAL_METRICS) or key in SLOW_REUSE))]


def changed_checks(records, base):
    """The play checks (PLAY_CHECKS) of BASE, a leg's base records (None: none), that differ in its
    RECORDS or are not there, `STREAM/frame_F/OBJECT WAS -> NOW` in key order, each digest as the 12
    hex digits that open the play's `check` line, or `none`. Named on the leg's line (verdict_line)
    and failing nothing."""
    if base is None:
        return []
    now = records["metric"]
    return [f"{key[len(PLAY_CHECKS):]} {was:012x} -> " + (f"{now[key]:012x}" if key in now else "none")
            for key, was in sorted(base["metric"].items())
            if key.startswith(PLAY_CHECKS) and now.get(key) != was]


def named(keys):
    """KEYS in a leg's line: the first NAMED_KEYS, then how many more."""
    more = len(keys) - NAMED_KEYS
    return ", ".join(keys[:NAMED_KEYS]) + (f" and {more} more" if more > 0 else "")


def leg_problems(leg, records, base, leg_id=None):
    """What fails a leg: a suite that failed, and its records' problems (record_problems)."""
    problems = []
    for name, suite in leg["suites"].items():
        failed = suite["failed"]
        if failed or (suite["exit"] != 0 and not suite["failed"]):
            shown = ", ".join(failed[:5]) + (" ..." if len(failed) > 5 else "")
            problems.append(f"suite {name} exited {suite['exit']}"
                            + (f", {len(failed)} failed: {shown}" if failed else ""))
    return problems + record_problems(leg, records, base, leg_id)


def record_problems(leg, records, base, leg_id=None):
    """What fails a leg's RECORDS, its suites' failures aside: a record's own problem, and the
    rules against the base leg's records (BASE None: no base, so only the rules that need none).
    LEG_ID, the leg's name, gives its card's measured spreads (PLAY_SPREADS); None gives none."""
    problems = [problem for suite in leg["suites"].values() for problem in suite["problems"]]
    gauges = records["gauge"]
    for key, value in sorted(gauges.items()):
        name, _, point = key.rpartition("@")
        if point == "drop" and value != 0:
            problems.append(f"gauge {name}: {value} live at device drop")
        was = flat_first(gauges, name, point)
        if (was is not None and not name.startswith(PARKED_RECORDS) and value != was[1]
                and (name.rpartition("/")[2] not in POOL_GAUGES or value > was[1])):
            problems.append(f"gauge {name}: {was[1]} at {read_at(was[0])}, {value} at {point}")
    problems += half_pairs(gauges)
    most = records["metric"].get(RETURN_MOST)
    if most is not None and most > RETURN_BOUND:
        problems.append(f"metric {RETURN_MOST}: {most} past its bound {RETURN_BOUND}")
    for key, held in SLOW_REUSE.items():
        value = records["metric"].get(key)
        if value is not None and value != held:
            problems.append(f"metric {key}: {value}, held at {held} on every card")
    if base is not None:
        for key, value in sorted(records["metric"].items()):
            was = base["metric"].get(key)
            if was is None or key.startswith(PARKED_RECORDS) or key in SLOW_REUSE:
                continue
            summed = play_sum(key, records["metric"], base["metric"])
            if key == RETURN_MOST:
                if abs(value - was) > RETURN_UNIT:
                    problems.append(f"metric {key}: {was} -> {value}: moved more than one 16 MiB unit")
            elif play_banded(key) or summed:
                if abs(value - was) > PLAY_BAND * was and not in_spread(leg_id, key, value, was):
                    problems.append(f"metric {key}: {was} -> {value} ({moved(value, was)}): past the "
                                    f"{PLAY_BAND:.1%} band either way")
                total, base_total = map(sum, summed) if summed else (0, 0)
                if summed and abs(total - base_total) > sum_band(base_total):
                    parts = ", ".join(f"{name} {then} -> {now}" for name, now, then in zip(PLAY_SUM, *summed))
                    problems.append(f"metric {sum_key(key)}: {base_total} -> {total} ({delta(total, base_total)}; "
                                    f"{parts}): past the {float(PLAY_SUM_BAND):.2%} band ({sum_band(base_total)}) "
                                    f"either way{SUM_SITES}")
            elif value != was if key.startswith(EQUAL_METRICS) else value > was:
                problems.append(f"metric {key}: {was} -> {value}")
        for key, was in sorted(base["metric"].items()):
            if (key.startswith(EQUAL_METRICS) or key in SLOW_REUSE) and key not in records["metric"]:
                problems.append(f"metric {key}: {was} -> none: recorded at the base and not now (a play "
                                "that did not finish its range, a row whose check failed)")
        for key, value in sorted(records["instructions"].items()):
            was = base["instructions"].get(key)
            if (was is not None and not key.startswith(PARKED_RECORDS + ("harness-",))
                    and value > was * (1 + INSTRUCTIONS_BAND)):
                problems.append(f"instructions {key}: {was} -> {value} (+{(value / was - 1) * 100:.1f}%)")
    return problems


def play_banded(key):
    """Whether KEY is a play's judged total held to a band of its base's (PLAY_BANDED)."""
    return key.startswith(PLAY_RECORDS) and key.rpartition("/")[2] in PLAY_BANDED


def sum_parts(key, metrics):
    """Where KEY is a play's first PLAY_SUM part and METRICS hold every part of its play: the
    parts' keys, in PLAY_SUM's order; else None."""
    stem, _, name = key.rpartition("/")
    if not key.startswith(PLAY_RECORDS) or name != PLAY_SUM[0]:
        return None
    keys = [f"{stem}/{part}" for part in PLAY_SUM]
    return keys if all(part in metrics for part in keys) else None


def play_sum(key, metrics, base):
    """Where KEY is a play's first PLAY_SUM part and METRICS and BASE, the leg's and its base's
    `metric` records, each hold every part of its play: (the leg's parts, the base's parts), in
    PLAY_SUM's order; else None."""
    keys = sum_parts(key, metrics)
    if keys is None or not all(part in base for part in keys):
        return None
    return [metrics[part] for part in keys], [base[part] for part in keys]


def sum_key(key):
    """The name of the sum of KEY's play's PLAY_SUM parts: `replay-rt/STREAM/RANGE/encode_barriers +
    submit_barriers`."""
    return f"{key.rpartition('/')[0]}/" + " + ".join(PLAY_SUM)


def sum_band(was):
    """The whole barriers a play's PLAY_SUM may move from its base's sum WAS either way and pass."""
    return math.floor(PLAY_SUM_BAND * was)


def moved(value, was):
    """VALUE's change from WAS in percent, signed, to three places."""
    return f"{(value / was - 1) * 100:+.3f}%" if was else "from 0"


def delta(value, was):
    """VALUE's change from WAS, signed, then in percent (moved): `+7, +0.001%`."""
    return f"{value - was:+d}, {moved(value, was)}"


def against(value, was):
    """VALUE beside WAS, a base's value or None: `base WAS (moved)` or `no base`."""
    return f"base {was} ({moved(value, was)})" if was is not None else "no base"


def spread_of(leg_id, key):
    """LEG_ID's card's measured spread of the play total KEY (PLAY_SPREADS): (lowest, highest); None
    where it has none or LEG_ID is None."""
    row = PLAY_SPREADS.get(card_of(leg_id), {}).get(key) if leg_id is not None else None
    return row[:2] if row else None


def in_spread(leg_id, key, value, was):
    """Whether VALUE and its base's WAS both lie within LEG_ID's card's measured spread of KEY."""
    spread = spread_of(leg_id, key)
    return spread is not None and all(spread[0] <= v <= spread[1] for v in (value, was))


def spread_note(leg_id, key):
    """`, measured spread LOWEST to HIGHEST on CARD` where LEG_ID's card has a spread of KEY; else
    empty."""
    spread = spread_of(leg_id, key)
    return f", measured spread {spread[0]} to {spread[1]} on {card_of(leg_id)}" if spread else ""


def play_band_lines(metrics, base, leg_id=None):
    """The round's lines of a leg's banded play totals, each beside its base's: METRICS and BASE the
    leg's and its base's `metric` records, LEG_ID the leg's name. One line per PLAY_BANDED total, but
    where the leg holds every part of its play's PLAY_SUM, one line of that play's sum and each part
    instead: where the base holds every part (play_sum), the sum with its delta from the base's sum
    and its band in barriers, passing or not, and each part banded; else the parts judged alone. A
    total its card has a measured spread of (PLAY_SPREADS) shows it."""
    lines = []
    band = f"band {PLAY_BAND:.1%} either way"
    for key, value in sorted(metrics.items()):
        stem, _, name = key.rpartition("/")
        keys = sum_parts(key, metrics)
        if keys is not None:
            total = sum(metrics[part] for part in keys)
            shown = [f"{part.rpartition('/')[2]} {metrics[part]}, {against(metrics[part], base.get(part))}"
                     f"{spread_note(leg_id, part)}" for part in keys]
            if play_sum(key, metrics, base):
                was = sum(base[part] for part in keys)
                lines.append(f"{sum_key(key)} {total}, base {was} ({delta(total, was)}), band "
                             f"{float(PLAY_SUM_BAND):.2%} ({sum_band(was)}) either way; {'; '.join(shown)}; "
                             f"each part {band}")
            else:
                rules = [band if part in PLAY_BANDED else "held exact" for part in PLAY_SUM]
                lines.append(f"{sum_key(key)} {total}, no base of the sum; "
                             + "; ".join(f"{part}, {rule}" for part, rule in zip(shown, rules)))
        elif play_banded(key) and not (name in PLAY_SUM and sum_parts(f"{stem}/{PLAY_SUM[0]}", metrics)):
            lines.append(f"{key} {value}, {against(value, base.get(key))}, {band}{spread_note(leg_id, key)}")
    return lines


def most_bytes_line(metrics, base, sha):
    """The round's line of a card's return-row most bytes (RETURN_MOST) beside its base's: METRICS
    and BASE the leg's and its base's `metric` records, SHA the harness suite's base commit."""
    most = metrics.get(RETURN_MOST)
    if most is None:
        return "returns_to_fixed most_bytes: not recorded"
    was = base.get(RETURN_MOST)
    against = f"base {was} at {sha[:10]}" if was is not None and sha else "no base"
    return f"returns_to_fixed most_bytes {most}, {against} (bound {RETURN_BOUND})"


def records_missing(leg):
    """A problem for each suite of LEG whose tests ran and that printed no record: a run without
    NEXTEST_OUT, or whose output skipped KEEP, prints none, and every rule would pass it unjudged. A
    record a test said it did not count (UNCOUNTED) is one printed. A suite that runs no test (a
    play's) is held to this where its runner marks that it ran (`ran`): the harness command's,
    whose every row prints records."""
    return [f"suite {name}: " + (f"{suite['run']} tests ran" if suite["run"] else "ran")
            + " and printed no record"
            for name, suite in leg["suites"].items()
            if (suite["run"] or suite.get("ran")) and not any(suite["records"].values())
            and not suite.get("uncounted")]


def golden_table_moved(leg, messages):
    """The golden table's output moved: its test reports a cell changed under an unchanged key or
    under a changed profile fingerprint, and none of MESSAGES (the commits since the table's last
    bless) has a subject that starts with GOLDEN_FIX. One problem per suite that reports it."""
    if any(message.lstrip().lower().startswith(GOLDEN_FIX) for message in messages):
        return []
    return [f"GOLDEN TABLE MOVED: suite {name}: the golden table, compiled through "
            f"Device::from_queries, has "
            f"{s['golden']['changed']} cell(s) changed under an unchanged key and "
            f"{s['golden']['profile']} under a changed profile fingerprint, and no commit since "
            f"its last bless has a subject starting \"{GOLDEN_FIX}\""
            for name, s in leg["suites"].items()
            if s.get("golden") and (s["golden"]["changed"] or s["golden"]["profile"])]


def outlier_keys(times, bases):
    """The cross-GPU outliers of TIMES against BASES, {leg: {key: microseconds}} of the GPU legs
    now and at their bases: for each key that at least TIME_MIN_GPUS legs timed at both, a leg
    whose slowdown (now over base) is more than TIME_OUTLIER times the legs' median slowdown.
    Returns {leg: {key: (slowdown, median, legs)}}, PARKED_RECORDS keys among them. A re-timed row's
    alternated pair (HARNESS_ALONE, HARNESS_ALONE_BASE) is its verdict, judged with its own key, never
    on its own, and a stored re-timed row's first reading (FIRST_READING) is its mark, never judged. A
    row's time its leg's card records and nothing judges (record_only) is left out of its key's
    ratios."""
    out = {}
    keys = {key for values in times.values() for key in values
            if not key.startswith((HARNESS_ALONE, HARNESS_ALONE_BASE, FIRST_READING))}
    for key in sorted(keys):
        ratios = {leg: values[key] / bases[leg][key]
                  for leg, values in times.items()
                  if key in values and bases.get(leg, {}).get(key) and not record_only(leg, key)}
        if len(ratios) < TIME_MIN_GPUS:
            continue
        median = statistics.median(ratios.values())
        for leg, ratio in sorted(ratios.items()):
            if ratio > TIME_OUTLIER * median:
                out.setdefault(leg, {})[key] = (ratio, median, len(ratios))
    return out


def outliers_to_retime(found):
    """The legs of FOUND (outlier_keys) whose harness rows are re-timed beside their base's build
    before an outlier fails them: those with an outlier of a harness row's time on the runtime
    (HARNESS_NEW), whose stored base never decides it. Returns {leg: its outliers in FOUND},
    time_outliers's FIRST once they are re-timed. A PARKED_RECORDS key retimes nothing: nothing
    judges it."""
    return {leg: keys for leg, keys in found.items()
            if any(key.startswith(HARNESS_NEW) and not key.startswith(PARKED_RECORDS) for key in keys)}


#: A host can give each process a level of its own: on an RTX 3090 on a 20 Gb/s Thunderbolt 3 link,
#: sampling_deep_4x16x252 took about 37 or about 80 us of wall a run, one level a process, at equal
#: GPU time and CPU instructions (rounds b0c08e51b5, 7cda47f536 and 6b535f55c9; m3-max-51629: 39
#: processes over 13 commits at 36.8 to 40.0 us). Two passes, two processes, both landed high in
#: 6b535f55c9. And a base stored from one process can be a low draw: round 12dc61d746 failed three
#: rows high in four processes over bases timed in one, whose build an alternated job then read as
#: high in four too. So the stored base only flags a row, and a row out on its first pass (alone_rows)
#: is judged by its alternated pair alone: the leg's re-time, one job that holds the card's node,
#: runs the base's carried harness (C) and the tip's (P) in turn, C P C P, RETIME_PAIRS processes of
#: each, every process with a fresh driver cache and store and the rows in their first pass's form,
#: the tip's times kept as `harness-alone/<row>/<pair>/<runtime>` (ALONE_KEEP) and the base's as
#: `harness-alone-base/<row>/<pair>/<runtime>` (ALONE_BASE_KEEP). time_outliers compares the
#: lowest of the tip's processes with the lowest of the base's (pair_line): past TIME_OUTLIER times
#: the first pass's median and past TIME_OUTLIER times its own base it fails, high in every process;
#: within either, it passes. Past a median below 1 (the row got faster on the other GPUs) and within
#: its own base, its line notes that cross-card spread. A pair missing a process, and a base whose
#: harness the carry does not hold (NO_BASE_HARNESS), fail: no like-for-like.
HARNESS_ALONE = "harness-alone/"
HARNESS_ALONE_BASE = "harness-alone-base/"
#: The sed programs (`sed -n`) the re-time's processes go through, the tip's and the base's: each
#: re-timed row's time, the shell giving `$timed`, `$row` and `$pair`.
ALONE_KEEP = r"s#^M2V-MATRIX time harness-$timed/$row #M2V-MATRIX time harness-alone/$row/$pair/$timed #p"
ALONE_BASE_KEEP = (r"s#^M2V-MATRIX time harness-$timed/$row #M2V-MATRIX time harness-alone-base/$row/$pair/$timed "
                   r"#p")
#: How many processes of each build the pair runs, and at most how many of a leg's rows it re-times.
RETIME_PAIRS = 2
RETIME_ROWS = 8
#: The end of the line of a re-timed row whose base's harness the round's carry does not hold.
NO_BASE_HARNESS = "base harness not carried: no like-for-like"


def alone_rows(keys):
    """The rows a leg's re-time judges by their alternated pair (HARNESS_ALONE) for KEYS, its first pass's
    outliers (outliers_to_retime's {key: (slowdown, median, legs)}): its harness rows' on the
    runtime (HARNESS_NEW) that are not parked (PARKED_RECORDS), the furthest out first, at most
    RETIME_ROWS."""
    rows = sorted(((ratio / median, key[len(HARNESS_NEW):]) for key, (ratio, median, _) in keys.items()
                   if key.startswith(HARNESS_NEW) and not key.startswith(PARKED_RECORDS)), reverse=True)
    return [row for _, row in rows[:RETIME_ROWS]]


def fold_retime(times, again):
    """A leg's harness TIMES with its re-time's alternated pair from AGAIN added: the tip's processes
    (HARNESS_ALONE) and the base's (HARNESS_ALONE_BASE). The row's own key keeps its first pass's
    reading. Returns a new dict."""
    return {**times, **{key: value for key, value in again.items()
                        if key.startswith((HARNESS_ALONE, HARNESS_ALONE_BASE))}}


def pair_samples(values, row):
    """ROW's alternated pair in VALUES, a leg's times: (the tip's processes, the base's), each in
    pair order, a process that printed no reading left out."""
    return tuple([values[key] for key in (f"{prefix}{row}/{pair}/new" for pair in range(1, RETIME_PAIRS + 1))
                  if key in values] for prefix in (HARNESS_ALONE, HARNESS_ALONE_BASE))


#: The end of a failing pair's line. Two processes of each build is thin for a row that sits on
#: levels, so a failing pair is answered by one more alternated job before anything calls it a
#: regression.
PAIR_CONFIRM = ("; a failing pair is not yet a regression: one more job that holds this card's node alone "
                "alternates the two builds as the re-time does, four processes of each, and a report of the "
                "regression quotes both")


def pair_line(head, tip, base, median):
    """The verdict of a re-timed row's alternated pair, TIP and BASE (pair_samples), after HEAD, its
    first pass's line: (failed, line). It fails where either side lacks a process the other has, or
    where the lowest of the tip's over the lowest of the base's is past both TIME_OUTLIER times MEDIAN,
    the first pass's median slowdown across the GPUs, and TIME_OUTLIER, its own base's band. Within
    the median's band it passes as ever; within its own base's alone, which only a MEDIAN below 1
    leaves room for, it passes with a note of the cross-card spread: the GPUs' median and its pair's."""
    if not tip or len(tip) != len(base):
        return True, (f"{head}; the alternated pair is not whole, {len(tip)} tip against {len(base)} base "
                      "processes: no like-for-like")
    low = min(tip) / min(base)
    shown = (f"{head}; alternated with its base's build on this card, its lowest of {len(tip)} processes, "
             f"{min(tip):.1f} us, over the base build's lowest of {len(base)}, {min(base):.1f} us, is {low:.2f}x "
             f"(tip {', '.join(f'{v:.1f}' for v in tip)} us; base {', '.join(f'{v:.1f}' for v in base)} us)")
    if low <= TIME_OUTLIER * median:
        return False, f"{shown}: within {TIME_OUTLIER} times the median, so it passes"
    if low <= TIME_OUTLIER:
        return False, (f"{shown}: within {TIME_OUTLIER} times its own base, so it passes; note: on this row the GPUs "
                       f"moved {median:.2f}x (the first pass's median) and this card {low:.2f}x (its pair), a "
                       f"cross-card spread past {TIME_OUTLIER} times that median")
    return True, f"{shown}: high in every process{PAIR_CONFIRM}"


#: The end of the line of a first-pass outlier its re-time does not judge by a pair: a harness row
#: past the RETIME_ROWS furthest out, or a time no harness row's. Its one pass decides it.
NOT_RETIMED = "; not re-timed: no alternated pair holds it, so this one pass decides it"
#: A time_outliers line's key: `time <key>: ...`.
TIME_LINE = re.compile(r"^time (\S+): ")
#: How many stored commits before a failing time key's base show its samples (time_sample_lines).
EARLIER_COMMITS = 3


def time_samples(times, key):
    """KEY's samples in TIMES, a leg's time records at one commit (its re-time folded in, fold_retime,
    and its second process's, HARNESS_AGAIN, among them), each (pass, microseconds), in the order the
    passes ran: `first`, the first pass's reading (the row's own key; in a record stored before the
    alternated pair, FIRST_READING where its re-time marked it); `again`, the second process's;
    `re-time`, such a record's re-time, which holds the row's key once its first reading is marked;
    then its alternated pair, `base 1`, `alone 1`, `base 2`, `alone 2` (HARNESS_ALONE_BASE,
    HARNESS_ALONE). A pass with no reading is left out. A key that is no harness row's time on the
    runtime (HARNESS_NEW) has its one reading, `recorded`."""
    if not key.startswith(HARNESS_NEW):
        return [("recorded", times[key])] if key in times else []
    row = key[len(HARNESS_NEW):]
    marked = FIRST_READING + row in times
    found = [("first", times.get(FIRST_READING + row) if marked else times.get(key)),
             ("again", times.get(f"{HARNESS_AGAIN}new/{row}")),
             ("re-time", times.get(key) if marked else None),
             *(sample for pair in range(1, RETIME_PAIRS + 1)
               for sample in ((f"base {pair}", times.get(f"{HARNESS_ALONE_BASE}{row}/{pair}/new")),
                              (f"alone {pair}", times.get(f"{HARNESS_ALONE}{row}/{pair}/new"))))]
    return [(name, value) for name, value in found if value is not None]


def failing_time_keys(lines):
    """The keys of LINES, a leg's failing lines from time_outliers (`time <key>: ...`), in order."""
    return [m.group(1) for m in map(TIME_LINE.match, lines) if m]


def time_sample_lines(leg_id, key, sha, times, base, ancestors, harness, node):
    """The round's lines under a failing time KEY of LEG_ID (failing_time_keys), judged by nothing:
    its samples by pass (time_samples) at the commit SHA, in TIMES, the leg's time records; at BASE,
    the sha of its harness suite's base; and at the EARLIER_COMMITS stored commits before the base
    whose documents hold the leg's harness suite (the nearest where it has no base). ANCESTORS are
    the commit's stored first-parent ancestors as (sha, document), nearest first, as suite_bases
    reads them; a stored commit's samples are its harness suites' (HARNESS_SUITES). A commit measured
    under a harness key other than HARNESS, or on a node other than NODE (the leg's harness suite's
    now), says so: its times compare with these under neither rule (base_records)."""
    def held(doc):
        return doc.get("legs", {}).get(leg_id, {}).get("suites", {})

    def stored_times(doc):
        return {k: v for name in HARNESS_SUITES
                for k, v in held(doc).get(name, {}).get("records", {}).get("time", {}).items()}

    def shown(label, doc_sha, values, doc=None):
        samples = ", ".join(f"{value:.1f} ({name})" for name, value in time_samples(values, key))
        marks = []
        if doc is not None and (harness is None or doc.get(HARNESS_KEY) != harness):
            marks.append("under another harness key")
        if doc is not None and held(doc).get(HARNESS_SUITE, {}).get("node") != node:
            marks.append("on another node")
        return f"  {doc_sha[:10]}, {label}: {samples or 'none recorded'}" + "".join(f"; {mark}" for mark in marks)

    at = next((i for i, (doc_sha, _) in enumerate(ancestors) if doc_sha == base), None)
    lines = [f"time {key}: its samples by pass, in us", shown("this commit", sha, times)]
    if at is None:
        lines.append("  no base")
    else:
        lines.append(shown("its base", base, stored_times(ancestors[at][1]), ancestors[at][1]))
    earlier = [(doc_sha, doc) for doc_sha, doc in ancestors[0 if at is None else at + 1:]
               if HARNESS_SUITE in held(doc)][:EARLIER_COMMITS]
    return lines + [shown("earlier", doc_sha, stored_times(doc), doc) for doc_sha, doc in earlier]


def time_outliers(times, bases, first=None, uncarried=()):
    """Timing fails only as a cross-GPU outlier (outlier_keys). Returns ({leg: [problems]}, {leg:
    [parked]}): an outlier of a PARKED_RECORDS key is parked, not a problem. FIRST: the legs whose
    harness was re-timed for a harness row's outlier (outliers_to_retime), each with its first
    pass's outliers. A row the re-time judges (alone_rows) is judged by its alternated pair alone
    (pair_line), against its first pass's median: a problem where the pair fails, else parked with
    both sides' processes; where its leg is among UNCARRIED, the legs whose base's harness the
    round's carry does not hold, a problem with no pair (NO_BASE_HARNESS). Any other outlier, a
    harness row past the RETIME_ROWS furthest out and a time that is no harness row's among them,
    is a problem on its one pass (NOT_RETIMED where its leg was re-timed). Each leg's lines are in
    the order of their keys."""
    out, parked = {}, {}
    first = first or {}
    paired = {leg: {HARNESS_NEW + row for row in alone_rows(keys)} for leg, keys in first.items()}
    for leg, found in outlier_keys(times, bases).items():
        for key, (ratio, median, count) in found.items():
            line = f"time {key}: {ratio:.2f}x its base, against a median of {median:.2f}x over {count} GPUs"
            if key.startswith(PARKED_RECORDS):
                parked.setdefault(leg, []).append((key, line))
            elif key not in paired.get(leg, ()):
                out.setdefault(leg, []).append((key, line + (NOT_RETIMED if leg in first else "")))
    for leg, keys in paired.items():
        for key in keys:
            ratio, median, count = first[leg][key]
            head = f"time {key}: {ratio:.2f}x its base, against a median of {median:.2f}x over {count} GPUs in the first pass"
            if leg in uncarried:
                out.setdefault(leg, []).append((key, f"{head}; {NO_BASE_HARNESS}"))
                continue
            failed, line = pair_line(head, *pair_samples(times.get(leg, {}), key[len(HARNESS_NEW):]), median)
            (out if failed else parked).setdefault(leg, []).append((key, line))
    return tuple({leg: [line for _, line in sorted(lines)] for leg, lines in sorted(found.items())}
                 for found in (out, parked))


#: Why a round's harness times went unjudged, a closed set: an ancestor holds the harness suite of
#: enough legs but under another harness key; fewer legs than TIME_MIN_GPUS have a base, the key
#: aside (the node rule among the causes); no stored ancestor holds the harness suite of any leg.
UNJUDGED = (KEY_CHANGED, FEWER_LEGS, FIRST_ROUND) = (
    "harness key changed", f"fewer than {TIME_MIN_GPUS} legs with a base", "first round")
#: A round's verdict where its harness times were judged.
JUDGED = "judged"
#: A stored document's field of its rounds' harness verdicts, `{round: JUDGED or a reason}` in the
#: order the rounds ran: a round that ran no harness item stores none.
HARNESS_VERDICTS = "harness_verdicts"


def unjudged_reason(with_base, with_key, held):
    """Why a round's harness times are not judged (UNJUDGED), or None where they are, from the
    counts of the legs that ran their harness: WITH_BASE have a time base (under the same harness
    key, on the same node), WITH_KEY have an ancestor holding their harness suite under the same
    key, HELD under any key (suite_bases' ANY_KEY)."""
    if with_base >= TIME_MIN_GPUS:
        return None
    if not held:
        return FIRST_ROUND
    if with_key < TIME_MIN_GPUS <= held:
        return KEY_CHANGED
    return FEWER_LEGS


def commit_verdict(doc):
    """A stored commit's harness verdict over its rounds (HARNESS_VERDICTS): JUDGED where any of
    them judged its harness times, else the last one's reason; None where none ran the harness."""
    verdicts = list((doc.get(HARNESS_VERDICTS) or {}).values())
    if not verdicts:
        return None
    return JUDGED if JUDGED in verdicts else verdicts[-1]


def verdict_base(ancestors):
    """The base round of a round's harness verdict: (sha, commit_verdict) of the nearest of
    ANCESTORS ((sha, stored document), nearest first) whose rounds ran the harness, or None."""
    for sha, doc in ancestors:
        verdict = commit_verdict(doc)
        if verdict is not None:
            return sha, verdict
    return None


def two_unjudged(base, this):
    """The failing line where a commit's harness verdict and its base round's (verdict_base), each
    (sha, verdict), were both unjudged: `two unjudged pin rounds in a row: <base sha> <reason>,
    <this sha> <reason>`; else None."""
    if base is None or base[1] in (None, JUDGED) or this[1] in (None, JUDGED):
        return None
    return f"two unjudged pin rounds in a row: {base[0][:10]} {base[1]}, {this[0][:10]} {this[1]}"


#: A harness row's time on the runtime, `harness-new/<row>` (the harness's `--runtime new`). Its
#: time is judged only as a cross-GPU outlier (time_outliers); the frame and burst rows
#: (WALL_ROWS) are also held to their stored instruction counts (instruction_gate).
HARNESS_NEW = "harness-new/"
#: A harness row's GPU time, `harness-gpu-<runtime>/<row>`: the p50 over its timed runs of a run's
#: first GPU start to its last GPU end, scaled like its time where the device sizes the row, and
#: absent where the row has none. harness_rows shows it beside the row's time; nothing judges it
#: (PARKED_RECORDS).
HARNESS_GPU = "harness-gpu-"
#: The rows the instructions gate holds, by the start of their names: a frame's or a burst's
#: command buffers.
WALL_ROWS = ("frame", "burst")


#: The instructions gate of the frame and burst rows (WALL_ROWS), on Linux's user-space
#: instructions per timed run, each the p50 over the row's timed runs. The harness records the
#: whole process's (`instructions harness-<runtime>/<row>/per_run`), and where the runtime names
#: the threads it started (the runtime's `Gauges::threads`), the count of those and the
#: harness's own thread (`.../own_per_run`) and the rest, the threads a driver started for itself
#: (`.../others_per_run`). A driver's threads swing by millions of instructions per run between
#: processes (NVIDIA's on burst_160: 0 to 25 million), the runtime's own do not. The gate is on the
#: runtime's own: at most HARNESS_BUDGET times its stored count (STORED_INSTRUCTIONS), which
#: ratchets down. The base comparison of record_problems skips the harness's counts: this gate
#: judges them. A leg that records no instructions (the kernel refused the counter, or Windows) has
#: no gate. Every row records its counts; only these are gated on them.
INSTRUCTIONS_PER_RUN = "/per_run"
#: The runtime's own threads' count of a row.
OWN_PER_RUN = "/own_per_run"
#: The instructions gate's allowance: a row's own count is at most this times its stored count.
HARNESS_BUDGET = 1.03


def read_counts(text):
    """The stored instruction counts' TEXT: `#` comments, a header of `row` and cards (a GPU leg's
    PCI vendor:device, card_of), then per line a row and its count on each card, `-` for none.
    Returns {card: {row: count}}."""
    counts, cards = {}, None
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split()
        if cards is None:
            cards = cells[1:]
            continue
        for card, cell in zip(cards, cells[1:]):
            if cell != "-":
                counts.setdefault(card, {})[cells[0]] = int(cell)
    return counts


#: The runtime's own threads' instructions per timed run (OWN_PER_RUN) that each WALL_ROWS
#: row is held to (`instructions.tsv`, beside this file): one count per card and row, from an
#: optimised build, stored for a row whose counts at one commit lie within INSTRUCTIONS_BAND of
#: each other on every card, a row they spread wider for being named with its spread and not
#: gated. A count only ratchets down: a landing
#: that lowers a row's count by more than 1% stores the lower one, and nothing raises it without a
#: ruling.
STORED_INSTRUCTIONS = read_counts((Path(__file__).resolve().parent / "instructions.tsv").read_text())


def stored_count(leg_id, row):
    """ROW's stored count on LEG_ID's card (card_of), else None."""
    return STORED_INSTRUCTIONS.get(card_of(leg_id), {}).get(row)


def instruction_gate(leg_id, row, records):
    """ROW's instructions gate on LEG_ID from the leg's RECORDS: (problems, parked), both empty
    where ROW is not a WALL_ROWS row or the runtime recorded no whole count. The runtime's
    own count past HARNESS_BUDGET times the stored count is a problem; one more than
    INSTRUCTIONS_BAND under it, or a row with none stored, is named. A runtime that recorded
    its whole count but not its own is a problem: the gate could not run."""
    counted = records["instructions"]
    new = counted.get(f"harness-new/{row}{INSTRUCTIONS_PER_RUN}")
    if not row.startswith(WALL_ROWS) or not new:
        return [], []
    own = counted.get(f"harness-new/{row}{OWN_PER_RUN}")
    if own is None:
        return [f"harness budget {row}: instructions new {new} per run, but no count of its own threads"], []
    problems, parked = [], []
    stored = stored_count(leg_id, row)
    exact = f"harness budget {row}: instructions new own {own} per run, " + (
        f"stored {stored}, is {own / stored:.3f}" if stored else "none stored")
    if stored and own > HARNESS_BUDGET * stored:
        problems.append(f"{exact}: past {HARNESS_BUDGET} times the stored count")
    elif stored and own < (1 - INSTRUCTIONS_BAND) * stored:
        parked.append(f"{exact}: more than {INSTRUCTIONS_BAND:.0%} under the stored count, which ratchets "
                      "down to it")
    elif not stored:
        parked.append(exact)
    return problems, parked


#: The end of the name of a frames workload's row of its latency from idle, after the workload's
#: name (the harness's `FROM_IDLE`): `frame_from_idle` beside `frame`, whose time is the frames'
#: throughput. A row alone (HARNESS_ALONE) of one runs its workload.
FROM_IDLE = "_from_idle"


#: A harness row's median run, `harness-p50-<runtime>/<row>`: the run at the 50th percentile of the
#: runs whose steady window is the row's time (`harness-<runtime>/<row>`), on its scale. Nothing
#: judges it (PARKED_RECORDS): the row's time stays the steady window, and the cross-GPU outlier
#: judge with it. A re-timed row's median is its first pass's, the re-time keeping only times.
HARNESS_P50 = "harness-p50-"
#: A row whose median run is more than this multiple of its time took two levels, its steady window
#: the lower one (two_level_rows).
TWO_LEVELS = 2.0


def two_level_rows(times):
    """The harness rows on the runtime (HARNESS_NEW) in TIMES, a leg's time records, whose median run
    (HARNESS_P50) is more than TWO_LEVELS times their time: [(row, time, median)] by row. Judged by
    nothing."""
    rows = []
    for key, time in sorted(times.items()):
        if not key.startswith(HARNESS_NEW):
            continue
        row = key[len(HARNESS_NEW):]
        median = times.get(f"{HARNESS_P50}new/{row}")
        if median is not None and median > TWO_LEVELS * time:
            rows.append((row, time, median))
    return rows


def two_level_line(times):
    """A leg's line of its two-level rows (two_level_rows) in TIMES: `two-level rows: N`, then each
    row with its time and its median run. Judged by nothing."""
    rows = two_level_rows(times)
    named = "; ".join(f"{row} (steady {time:.1f} us, median {median:.1f} us)" for row, time, median in rows)
    return f"two-level rows: {len(rows)}" + (f": {named}" if rows else "")


#: The harness's creation rows, by the start of their names. A leg times them apart from the
#: other rows (the round's harness items): the process that times the others skips them, and they
#: run after it in a process of their own on a fresh driver cache and store, so no row before them
#: moves their times.
HARNESS_CREATES = "create_"
#: The sed program the creation process's output goes through: every record of the device's life,
#: of any kind (the runtime's totals, its gauges at drop), becomes
#: `harness-<runtime>/creates/device/...`, apart from the other rows' process's, so each key is
#: recorded once.
CREATES_APART = (r"s#^M2V-MATRIX \([a-z]*\) harness-\([a-z]*\)/device/#"
                 r"M2V-MATRIX \1 harness-\2/creates/device/#")


def harness_budget(leg_id, leg):
    """The harness rows of LEG, the parsed leg LEG_ID, held to the instructions gate
    (instruction_gate). Returns (problems, parked): a gated row's problems and named lines, and a
    row whose time was recorded more than once (twice by a suite, or by two suites), which has no
    one time to show, is a problem. A row's time is judged only as a cross-GPU outlier
    (time_outliers); one the card records and nothing judges is named (record_only_lines)."""
    problems, parked = [], []
    suites = leg["suites"].values()
    records = leg_records(leg)[0]
    keys = [key for suite in suites for key in suite["records"]["time"]]
    twice = ({key for key in keys if keys.count(key) > 1}
             | {key for suite in suites for kind, key in suite.get("duplicated", ()) if kind == "time"})
    for key in sorted(records["time"]):
        if not key.startswith(HARNESS_NEW):
            continue
        row = key[len(HARNESS_NEW):]
        if key in twice:
            problems.append(f"harness budget {row}: its time is recorded more than once, so it has no one "
                            "time to show")
            continue
        gated, named = instruction_gate(leg_id, row, records)
        problems += gated
        parked += named
    return problems, parked + record_only_lines(leg_id, leg)


def record_only_lines(leg_id, leg):
    """LEG's lines of the harness rows whose time LEG_ID's card records and nothing judges
    (RECORD_ONLY_TIMES), one per row and harness suite that printed the row's line: its GPU p10,
    p50, p90 and steady (parse_suite's `rows`). Judged by nothing."""
    lines = []
    rows = sorted({time_row(key) for suite in leg["suites"].values() for key in suite["records"]["time"]
                   if record_only(leg_id, key)})
    for row in rows:
        for name, suite in leg["suites"].items():
            shown = suite.get("rows", {}).get(row)
            if shown:
                p10, p50, p90, steady = shown
                lines.append(f"time {HARNESS_NEW}{row} ({name}): recorded, no time bar on {card_of(leg_id)}: "
                             f"GPU p10 {p10:.1f}, p50 {p50:.1f}, p90 {p90:.1f}, steady {steady:.1f} us")
    return lines


def harness_rows(records):
    """Every harness row timed in a leg's RECORDS, one line each: its time, its GPU time
    (HARNESS_GPU) and, where recorded, its instructions per run (with its own threads' where the
    runtime names them), `-` where it has none."""
    times, counted = records["time"], records["instructions"]
    lines = []
    for row in sorted(key[len(HARNESS_NEW):] for key in times if key.startswith(HARNESS_NEW)):
        wall, gpu = times.get(HARNESS_NEW + row), times.get(f"{HARNESS_GPU}new/{row}")
        line = (f"{row:<36} {'-' if wall is None else f'{wall:.1f}':>10} us, "
                f"GPU p50 {'-' if gpu is None else f'{gpu:.1f}':>10} us")
        instructions = counted.get(f"harness-new/{row}{INSTRUCTIONS_PER_RUN}")
        if instructions is not None:
            line += f", {instructions} instructions"
        own = counted.get(f"harness-new/{row}{OWN_PER_RUN}")
        if own is not None:
            line += f" ({own} own)"
        lines.append(line)
    return lines


def verdict_line(leg_id, leg):
    """A judged leg's one line: its verdict, device, node, suites, records, base (its suites' bases,
    `{suite: sha}`: one sha where they share it, each with its suite where not, `no base` where it
    has none), jobs, the two-queue row's crossed-gap counts where it recorded them
    (TWO_QUEUE_CROSSED), its first problems, the records it did not count, how many of its tests
    skipped and which of them did not at its base (`skipped`, `skipped_new`: leg_skipped's and
    new_skips'), the keys of its base it did not print (`vanished`, that function's), its play checks
    that differ from its base's (`checks`, changed_checks') and its parked lines."""
    tests = ", ".join(f"{name} {s['passed']}/{s['run']}" if s["run"] else f"{name} exit {s['exit']}"
                      for name, s in leg.get("suites", {}).items())
    counted = sum(len(values) for values in leg.get("records", {}).values())
    where = " ".join(part for part in (leg.get("device"), leg.get("driver")) if part)
    verdict = {"pass": "PASS", "unstable": "UNSTABLE"}.get(leg["verdict"], "FAIL")
    head = f"{verdict} {leg_id:10} {where or '?'} on {leg.get('node', '?')}"
    shas = leg.get("base") or {}
    base = ("no base" if not shas else f"base {next(iter(shas.values()))[:10]}" if len(set(shas.values())) == 1
            else "base " + ", ".join(f"{sha[:10]} ({name})" for name, sha in shas.items()))
    tail = f"{tests or 'no suite ran'}; {counted} records; {base}; jobs {' '.join(leg.get('jobs', [])) or '-'}"
    metrics = leg.get("records", {}).get("metric", {})
    crossed = [f"{key.rpartition('/')[2]} {metrics[key]}" for key in TWO_QUEUE_CROSSED if key in metrics]
    if crossed:
        tail += "; two_queues crossed gaps: " + ", ".join(crossed)
    if leg["problems"]:
        tail += " | " + " | ".join(leg["problems"][:4]) + (" ..." if len(leg["problems"]) > 4 else "")
    if leg.get("uncounted"):
        tail += " | not counted: " + ", ".join(leg["uncounted"])
    if leg.get("skipped"):
        new = leg.get("skipped_new")
        tail += f" | {len(leg['skipped'])} tests skipped" + (
            "" if new is None else f", {len(new)} of them not at its base: {named(new)}" if new else
            ", each at its base too")
    if leg.get("vanished"):
        tail += f" | {len(leg['vanished'])} of its base's records not printed: {named(leg['vanished'])}"
    if leg.get("checks"):
        tail += f" | {len(leg['checks'])} of its base's play checks differ: {named(leg['checks'])}"
    if leg.get("parked"):
        tail += f" | parked: {len(leg['parked'])} ({leg['parked'][0]}" + (" ..." if len(leg["parked"]) > 1 else "") + ")"
    return f"{head}: {tail}"
