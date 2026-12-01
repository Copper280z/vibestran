"""Finding the solvers, running them, and recording what ran.

Paths default to this checkout: the vibestran executable is $VIBESTRAN, else
build/vibestran under the repository root; MYSTRAN is $MYSTRAN, else
MYSTRAN/Binaries/mystran.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def vibestran_path():
    return Path(os.environ.get("VIBESTRAN", REPO / "build" / "vibestran"))


def mystran_path():
    return Path(os.environ.get("MYSTRAN", REPO / "MYSTRAN" / "Binaries" / "mystran"))


def add_vibestran_argument(parser, flag="--vibestran"):
    """A --vibestran option defaulting to vibestran_path(), resolved to an absolute path."""
    parser.add_argument(flag, type=lambda p: Path(p).resolve(), default=vibestran_path(),
                        help="the vibestran executable (default: $VIBESTRAN, else build/vibestran "
                             "in this checkout)")


def solve(vibestran, deck, quiet=True):
    """Run vibestran on deck in the deck's directory; raise if it fails."""
    deck = Path(deck)
    subprocess.run([str(Path(vibestran).resolve()), deck.name], check=True, cwd=deck.parent,
                   stdout=subprocess.DEVNULL if quiet else None)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def tool_version(*command):
    """The first output of a version command, or None when it cannot run."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def wait_with_usage(process, timeout):
    """Waits like Popen.wait and also returns the child's peak resident set in bytes."""
    deadline = time.monotonic() + timeout
    while True:
        pid, status, usage = os.wait4(process.pid, os.WNOHANG)
        if pid:
            process.returncode = os.waitstatus_to_exitcode(status)
            return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        if time.monotonic() > deadline:
            raise subprocess.TimeoutExpired(process.args, timeout)
        time.sleep(0.02)


def run_and_measure(command, env, timeout, stdout=subprocess.DEVNULL):
    """Runs a command to its end or the timeout: (outcome, detail, exit, wall s, peak RSS bytes)."""
    start = time.monotonic()
    outcome, detail = "solved", ""
    with tempfile.TemporaryFile("w+") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env)
        try:
            peak = wait_with_usage(process, timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            peak = wait_with_usage(process, 60)
            outcome = "timeout"
        else:
            if process.returncode != 0:
                stderr.seek(0)
                outcome = "crashed" if process.returncode < 0 else "failed"
                detail = f"exit {process.returncode}: {stderr.read()[-300:]}"
    return outcome, detail, process.returncode, time.monotonic() - start, peak
