"""Ends a command once the physical footprint of its processes passes a limit. For the runs of SDDP.jl and MSPPy, which have no guard on the footprint of their own,
and which can pass the limit while they build their models, before any iteration.
Usage: python harness/footprint_guard.py <limit in GB> <record file> <command...>
Every 2 s it adds up the physical footprint (common.footprint_mb) of the processes in its own process group, that is of the
command and its children. With harness/lib.sh's with_timeout in front, as in the drivers, the guard leads a process group
of its own, and a time limit ends the guard and the command together. Started otherwise, it makes itself the leader of a new
group first. Once the sum passes the limit it writes one JSON line to the record file (the time, the seconds since the start,
the footprint and the largest RSS seen) and ends the whole group, itself included: TERM, and KILL 10 s later. The exit status is
then 128 + 15 or 128 + 9 (with_timeout reports a signal so). Otherwise it waits for the command and exits with its status, and
the record file gets one line with the largest footprint seen, "ended": false.
The runners write their progress as they go (PHASE_LOG of sddpjl/run_sddp.jl, PROGRESS_LOG of msppy/run_msppy.py), so the
iteration and bound at the end of a run stopped here are known (harness/salvage_progress.py)."""
import json
import os
import signal
import subprocess
import sys
import time

from common import footprint_mb


def group_members(pgid):
    out = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,rss="], capture_output=True, text=True).stdout
    pids, rss = [], 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and int(parts[1]) == pgid and int(parts[0]) != os.getpid():
            pids.append(int(parts[0]))
            rss += int(parts[2])
    return pids, rss / 1024.0


def main():
    limit_mb = float(sys.argv[1]) * 1024
    record = sys.argv[2]
    cmd = sys.argv[3:]
    if os.getpgid(0) != os.getpid():
        os.setpgid(0, 0)
    pgid = os.getpgid(0)
    t0 = time.time()
    child = subprocess.Popen(cmd)
    top_fp, top_rss = 0.0, 0.0

    def write(rec):
        with open(record, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def forward(sig, _frame):          # a TERM to the guard alone (not to its group) still ends the command
        try:
            os.killpg(pgid, signal.SIGTERM)
        finally:
            os._exit(128 + sig)
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    while True:
        code = child.poll()
        if code is not None:
            write({"guard": "footprint", "ended": False, "limit_mb": limit_mb, "exit": code, "seconds": time.time() - t0,
                   "max_footprint_mb": top_fp, "max_rss_mb": top_rss, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            sys.exit(code if code >= 0 else 128 - code)
        pids, rss = group_members(pgid)
        fp = sum(v for v in (footprint_mb(p) for p in pids) if v is not None)
        top_fp, top_rss = max(top_fp, fp), max(top_rss, rss)
        if fp > limit_mb:
            write({"guard": "footprint", "ended": True, "limit_mb": limit_mb, "footprint_mb": fp, "rss_mb": rss,
                   "seconds": time.time() - t0, "unix": time.time(), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "pids": pids})
            sys.stderr.write("footprint_guard: the processes use %.0f MB, above %.0f MB: ended\n" % (fp, limit_mb))
            sys.stderr.flush()
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            os.killpg(pgid, signal.SIGTERM)
            for _ in range(100):
                if child.poll() is not None:
                    break
                time.sleep(0.1)
            os.killpg(pgid, signal.SIGKILL)
        time.sleep(2)


if __name__ == "__main__":
    main()
