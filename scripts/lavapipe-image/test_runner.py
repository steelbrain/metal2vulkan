"""How the lavapipe image's test runner ends, for each way a test can end.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts/lavapipe-image

runner.py runs a test through Linux's prctl, so these run on Linux alone."""

import signal
import subprocess
import sys
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "runner.py"


def run(script: str) -> subprocess.CompletedProcess[str]:
    """What runner.py answers for a test that is this shell script."""
    return subprocess.run(
        [sys.executable, "-I", str(RUNNER), "/bin/sh", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@unittest.skipUnless(sys.platform == "linux", "runner.py calls Linux's prctl")
class Ends(unittest.TestCase):
    def test_with_the_exit_code_of_its_test(self) -> None:
        for code in (0, 3):
            self.assertEqual((run(f"exit {code}").returncode, run(f"exit {code}").stderr), (code, ""))

    def test_by_the_signal_that_ended_its_test(self) -> None:
        for sent in (signal.SIGABRT, signal.SIGSEGV, signal.SIGKILL):
            with self.subTest(sent=sent.name):
                self.assertEqual(run(f"ulimit -c 0; kill -{sent.value} $$").returncode, -sent)

    def test_naming_sigkill_and_no_fault_of_its_own(self) -> None:
        said = run("kill -9 $$").stderr
        self.assertIn("was ended by SIGKILL, which the kernel sends where memory runs out", said)
        self.assertNotIn("Traceback", said)


if __name__ == "__main__":
    unittest.main()
