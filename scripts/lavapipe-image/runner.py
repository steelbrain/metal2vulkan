"""nextest's target runner in the lavapipe image (`lavapipe-image nextest`): runs a test binary as
its child and, where nextest terminates the test, prints every thread's stack of it first.

nextest ends a test that outlives its slow-timeout (.config/nextest.toml) with SIGTERM to the
runner's process group, and SIGKILL after the grace period. The test runs in a process group of its
own, so that signal reaches this runner alone, and declared traceable by any process of its user
(Yama's PR_SET_PTRACER, since Yama's ptrace_scope 1 lets a process trace only its descendants). On
SIGTERM the runner prints each thread's stack of the test with eu-stack (the image's elfutils) to
its stderr, which nextest prints with the timeout, then sends the test the signal. The test dies
with the runner (PR_SET_PDEATHSIG), and the runner ends as the test ended. Of a test that SIGKILL
ended it says so in a line first: no test sends itself that signal, and the kernel does where memory
runs out.

Run as `python3 -I runner.py BINARY [ARG]...`."""

import ctypes
import os
import resource
import signal
import subprocess
import sys

# From linux/prctl.h.
PR_SET_PDEATHSIG = 1
PR_SET_PTRACER = 0x59616D61
PR_SET_PTRACER_ANY = ctypes.c_ulong(-1).value


def prepare() -> None:
    """In the test's process, before its exec."""
    libc = ctypes.CDLL(None)
    libc.prctl(PR_SET_PTRACER, ctypes.c_ulong(PR_SET_PTRACER_ANY), 0, 0, 0)
    libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: runner.py BINARY [ARG]...")
    test = subprocess.Popen(sys.argv[1:], process_group=0, preexec_fn=prepare)
    dumped = False

    def dump(signum: int, _frame: object) -> None:
        nonlocal dumped
        if not dumped:
            dumped = True
            name = " ".join(sys.argv[1:])
            print(
                f"lavapipe-image: {signal.Signals(signum).name} for {name} (pid {test.pid}): "
                "every thread's stack of it, from eu-stack:",
                file=sys.stderr,
                flush=True,
            )
            try:
                subprocess.run(
                    ["eu-stack", "-i", "-s", "-p", str(test.pid)],
                    stdout=sys.stderr,
                    stderr=sys.stderr,
                    check=False,
                )
            except OSError as error:
                print(f"lavapipe-image: eu-stack did not run: {error}", file=sys.stderr)
            sys.stderr.flush()
        test.send_signal(signum)

    signal.signal(signal.SIGTERM, dump)
    signal.signal(signal.SIGINT, lambda signum, _frame: test.send_signal(signum))
    code = test.wait()
    if code < 0:
        # Ended by a signal: end so too, with no core of this runner.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if -code == signal.SIGKILL:  # a signal no process may set a handler for
            print(
                f"lavapipe-image: {' '.join(sys.argv[1:])} was ended by SIGKILL, which the kernel "
                "sends where memory runs out",
                file=sys.stderr,
                flush=True,
            )
        else:
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    sys.exit(code)


if __name__ == "__main__":
    main()
