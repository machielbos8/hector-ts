#!/usr/bin/env python3
"""
test_input_errors.py — negative tests for Hector's input handling.

Unlike the examples (ex1-ex9), which check that VALID input produces the right
answer, these feed ``estimatetrend`` deliberately BROKEN control and .mom files
and verify that Hector stops with a clear message and a non-zero exit code — and,
crucially, WITHOUT a Python traceback. That last check is the real guard: it
catches regressions where a malformed input crashes opaquely instead of telling
the user what is wrong.

A second, smaller set checks the warnings for Hector 2.2 keywords that Hector 3
ignores: they must be reported when they would have changed the result in 2.2
(e.g. ``estimatevaryingseasonal yes``), and stay silent when switched off.

Run standalone:
    python3 tests/test_input_errors.py
It is also invoked by ``run_examples.py`` as its final 'error-handling' section.
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile


# A valid baseline; each case mutates exactly one thing.
GOOD_CTL = (
    "DataFile        data.mom\n"
    "DataDirectory   .\n"
    "OutputFile      out.mom\n"
    "PhysicalUnit    mm\n"
    "TimeUnit        days\n"
    "ScaleFactor     1.0\n"
    "NoiseModels     White\n"
)
GOOD_MOM = "# sampling period 1.0\n" + "".join(
    "{0:.1f}  {1:.3f}\n".format(58000.0 + i, float((i % 7) - 3))
    for i in range(40)
)

# (description, ctl_text, mom_text, expected_message_fragment)
CASES = [
    ("valueless keyword line (e.g. a stray 'EOF')",
     GOOD_CTL + "EOF\n", GOOD_MOM,
     "has no value"),
    ("missing OutputFile keyword",
     GOOD_CTL.replace("OutputFile      out.mom\n", ""), GOOD_MOM,
     "required keyword 'OutputFile'"),
    ("no '# sampling period' header",
     GOOD_CTL, GOOD_MOM.replace("# sampling period 1.0\n", ""),
     "no valid sampling period"),
    ("non-numeric observation value",
     GOOD_CTL, "# sampling period 1.0\n58000.0 xyz\n58001.0 1.0\n",
     "not a number"),
    ("'# exp' header without a time constant",
     GOOD_CTL,
     "# sampling period 1.0\n# exp 58000.0\n58000.0 1.0\n58001.0 2.0\n",
     "time constant"),
    ("out-of-order epochs",
     GOOD_CTL,
     "# sampling period 1.0\n58000.0 1.0\n58001.0 2.0\n58000.5 3.0\n58002.0 4.0\n",
     "monotonically"),
    ("wrong number of columns in a data row",
     GOOD_CTL, "# sampling period 1.0\n58000.0 1.0 2.0 3.0\n58001.0 1.0\n",
     "2 or 3 columns"),
    ("no data rows (comments only)",
     GOOD_CTL, "# sampling period 1.0\n# just a comment\n",
     "no data rows"),
    ("VaryingAnnual with TS_format gen (no MJD time axis)",
     GOOD_CTL.replace("NoiseModels     White\n",
                      "NoiseModels     VaryingAnnual\nTS_format       gen\n"),
     GOOD_MOM, "requires mom or ncf"),
    ("VaryingSemiAnnual with TS_format gen (no MJD time axis)",
     GOOD_CTL.replace("NoiseModels     White\n",
                      "NoiseModels     VaryingSemiAnnual\nTS_format       gen\n"),
     GOOD_MOM, "VaryingSemiAnnual requires mom or ncf"),
    ("DataFile that does not exist",
     GOOD_CTL.replace("DataFile        data.mom\n",
                      "DataFile        does_not_exist.mom\n"), GOOD_MOM,
     "does not exist"),
    ("periods too close to separate in a short series",
     GOOD_CTL + "periodicsignals 365.25 182.625 351.6 175.8\n", GOOD_MOM,
     "365.25 and 351.6 drift apart"),
    ("the same period given twice",
     GOOD_CTL + "periodicsignals 10 10\n", GOOD_MOM,
     "period 10 is included twice"),
    ("polynomial degree out of range",
     GOOD_CTL + "DegreePolynomial 20\n", GOOD_MOM,
     "between 0 and 12"),
    ("ReferenceEpoch that is not a date",
     GOOD_CTL + "ReferenceEpoch 2000\n", GOOD_MOM,
     "Correct usage: ReferenceEpoch"),
    ("estimatemultivariate without a file",
     GOOD_CTL + "estimatemultivariate yes\n", GOOD_MOM,
     "requires MultiVariateFile"),
    ("ARFIMA without AR and MA terms",
     GOOD_CTL.replace("White", "ARFIMA") + "AR_p 0\nMA_q 0\n", GOOD_MOM,
     "cannot both be zero"),
]

# (description, program, arguments, expected message fragment): the other
# programs, started in an empty folder
PROGRAM_CASES = [
    ("date2mjd with too few arguments", "date2mjd", ["2000"], "Correct input"),
    ("mjd2date without argument", "mjd2date", [], "Correct input"),
    ("predicttrenderror without json file", "predicttrenderror", [],
     "Cannot find"),
    ("estimate_all_trends without data", "estimate_all_trends", [],
     "Could not find any"),
]

# (description, extra ctl lines, expected warning fragment or None = silent)
WARN_CASES = [
    ("estimatevaryingseasonal yes is reported",
     "estimatevaryingseasonal yes\nvaryingseasonal_N 3\n",
     "'estimatevaryingseasonal' in 'run.ctl' is ignored"),
    ("WindowFunction is reported",
     "WindowFunction Parzen\n", "'WindowFunction' in 'run.ctl' is ignored"),
    ("switched-off 2.2 keywords stay silent",
     "estimatevaryingseasonal no\nvaryingseasonal_N 6\ninterpolate no\n"
     "component Up\n", None),
]


def _estimatetrend_cmd(ctl_name):
    """Prefer the installed console script; fall back to the module."""
    exe = shutil.which("estimatetrend")
    if exe:
        return [exe, "-i", ctl_name]
    return [sys.executable, "-c",
            "import sys; sys.argv=['estimatetrend','-i',{0!r}];"
            "from hector.estimatetrend import main; main()".format(ctl_name)]


def _run_case(ctl_text, mom_text):
    """Write the (ctl, mom) pair to a temp dir and run estimatetrend on it."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "run.ctl"), "w") as fp:
            fp.write(ctl_text)
        with open(os.path.join(tmp, "data.mom"), "w") as fp:
            fp.write(mom_text)
        try:
            r = subprocess.run(_estimatetrend_cmd("run.ctl"), cwd=tmp,
                               capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return None, "<timed out — possible hang>"
        return r.returncode, (r.stdout + r.stderr)


def _program_cmd(program, args):
    """Installed console script, else the module, as for estimatetrend."""
    exe = shutil.which(program)
    if exe:
        return [exe] + args
    return [sys.executable, "-c",
            "import sys; sys.argv={0!r}; from hector.{1} import main; main()".
            format([program] + args, program)]


def _run_program(program, args, cwd, timeout=60):
    try:
        r = subprocess.run(_program_cmd(program, args), cwd=cwd,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "<timed out>"
    return r.returncode, r.stdout + r.stderr


def _batch_cases():
    """One station with a broken file between two good ones.

    The batch programs must report it, continue with the next station, leave
    the broken one out of the results and end with exit code 1.  Up to 3.2.2
    estimate_all_trends gave the broken station the results of the station
    before it, with exit code 0.

    Returns a list of (description, problem or None).
    """
    results = []
    for program, args, fname in (
            ("estimate_all_trends", ["-n", "WN", "-nograph", "-noseasonal"],
             "hector_estimatetrend.json"),
            ("find_all_offsets", ["--mom", "-n", "WN", "-maxoffsets", "1"],
             "find_all_offsets.json")):
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, "obs_files"))
            rng = random.Random(1)
            for station in ("AAAA", "BBBB", "CCCC"):
                with open(os.path.join(tmp, "obs_files", station + ".mom"),
                          "w") as fp:
                    fp.write("# sampling period 1.0\n")
                    for i in range(200):
                        value = ("xyz" if station == "BBBB" and i == 5 else
                                 "{0:.3f}".format(rng.gauss(0.0, 1.0)))
                        fp.write("{0:.1f} {1:s}\n".format(58000.0 + i, value))
            code, out = _run_program(program, args, tmp, timeout=300)
            problem = None
            try:
                with open(os.path.join(tmp, fname)) as fp:
                    stations = sorted(json.load(fp))
            except (OSError, ValueError):
                stations = None
            if code != 1:
                problem = "exit code was {0}".format(code)
            elif stations != ["AAAA", "CCCC"]:
                problem = "stations in {0}: {1}".format(fname, stations)
            elif "failed for BBBB" not in out:
                problem = "BBBB is not reported"
            results.append((program + " leaves out a broken station", problem))
    return results


def _exits_without_code():
    """Calls that end a program with exit code 0: sys.exit(), sys.exit(0)."""
    import hector
    folder = os.path.dirname(os.path.abspath(hector.__file__))
    found = []
    for name in sorted(os.listdir(folder)):
        if name.endswith((".py", ".pyx")):
            with open(os.path.join(folder, name), encoding="utf-8") as fp:
                for no, line in enumerate(fp, 1):
                    if re.search(r"\bsys\.exit\(\s*0?\s*\)", line):
                        found.append("{0}:{1}".format(name, no))
    return found


def run_error_tests(verbose=True):
    """Run all negative tests. Return True iff every case passed."""
    if verbose:
        print("\n" + "─" * 60)
        print("  error-handling  Malformed input gives a clear message, not a crash")
        print("─" * 60)
    all_ok = True
    for desc, ctl, mom, fragment in CASES:
        code, out = _run_case(ctl, mom)
        # A GOOD failure: it stopped (non-zero exit), it said what was wrong
        # (expected phrase present), and it did NOT crash (no traceback).
        no_hang  = code is not None
        nonzero  = bool(code)
        has_msg  = fragment.lower() in out.lower()
        no_trace = "Traceback (most recent call last)" not in out
        ok = no_hang and nonzero and has_msg and no_trace
        all_ok = all_ok and ok
        if verbose:
            print("    {0} {1}".format("[  OK  ]" if ok else "[ FAIL ]", desc))
            if not ok:
                why = []
                if not no_hang:
                    why.append("HANG/timeout")
                elif not nonzero:
                    why.append("exit code was {0}".format(code))
                if not has_msg:
                    why.append("missing phrase '{0}'".format(fragment))
                if not no_trace:
                    why.append("Python traceback present")
                print("             -> " + "; ".join(why))

    #--- The other programs, and the batch programs
    more = []
    for desc, program, args, fragment in PROGRAM_CASES:
        with tempfile.TemporaryDirectory() as tmp:
            code, out = _run_program(program, args, tmp)
        problem = None
        if code != 1:
            problem = "exit code was {0}".format(code)
        elif fragment.lower() not in out.lower():
            problem = "missing phrase '{0}'".format(fragment)
        elif "Traceback (most recent call last)" in out:
            problem = "Python traceback present"
        more.append((desc, problem))
    more += _batch_cases()
    found = _exits_without_code()
    more.append(("no sys.exit() without exit code in the source",
                 ", ".join(found) if found else None))
    for desc, problem in more:
        all_ok = all_ok and problem is None
        if verbose:
            print("    {0} {1}".format("[ FAIL ]" if problem else "[  OK  ]",
                                       desc))
            if problem:
                print("             -> " + problem)

    #--- Warnings: the run must still succeed (exit 0, no traceback)
    for desc, extra, fragment in WARN_CASES:
        code, out = _run_case(GOOD_CTL + extra, GOOD_MOM)
        warned = "Warning: keyword" in out
        ok = (code == 0 and "Traceback (most recent call last)" not in out
              and (fragment.lower() in out.lower() if fragment else not warned))
        all_ok = all_ok and ok
        if verbose:
            print("    {0} {1}".format("[  OK  ]" if ok else "[ FAIL ]", desc))
            if not ok:
                print("             -> exit code {0}, warning printed: {1}".
                      format(code, warned))
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if run_error_tests() else 1)
