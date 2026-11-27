"""Runs a command, measures its peak memory and writes it into the command's result file.

Usage: python3 footprint.py <result file> <command...>

The command runs under /usr/bin/time -l on macOS, which reports the peak physical footprint of the timed process
over its lifetime (resident memory plus what macOS compressed or swapped out), or /usr/bin/time -v elsewhere, which
reports the peak resident set size. After the command ends, the result file (which the command wrote) gets the field

    "driver": {"peak_footprint_mb": <MB, 2^20 bytes>, "measure": "<what was measured>", "exit": <exit status>}

which benchmarks/tables/tab_app_fixed.py reads. The command must be the runner itself, or exec it (env, sddpjl/jl.sh
and msppy/run.sh do), since time reports the timed process only, not its children. The exit status is the command's.
Without a result file (a run that was ended) nothing is written.
"""
import json
import os
import platform
import re
import subprocess
import sys


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    result, cmd = sys.argv[1], sys.argv[2:]
    mac = platform.system() == "Darwin"
    p = subprocess.run(["/usr/bin/time", "-l" if mac else "-v"] + cmd, stderr=subprocess.PIPE, text=True)
    sys.stderr.write(p.stderr)
    if mac:
        m = re.findall(r"^\s*(\d+)\s+peak memory footprint\s*$", p.stderr, re.M)
        mb, what = (int(m[-1]) / 2**20, "peak physical footprint (/usr/bin/time -l)") if m else (None, None)
    else:
        m = re.findall(r"Maximum resident set size \(kbytes\):\s*(\d+)", p.stderr)
        mb, what = (int(m[-1]) / 1024, "peak resident set size (/usr/bin/time -v)") if m else (None, None)
    if os.path.exists(result) and mb is not None:
        with open(result, encoding="utf-8") as fh:
            d = json.load(fh)
        d["driver"] = {"peak_footprint_mb": mb, "measure": what, "exit": p.returncode}
        tmp = result + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)
        os.replace(tmp, result)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
