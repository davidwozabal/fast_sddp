"""Ends a command once the free disk space falls below a limit, for runs whose memory may exceed the RAM. macOS writes what does not fit into the RAM to swap files on the startup disk, so a run
far beyond the RAM fills the disk instead of failing.
Usage: python harness/disk_guard.py <limit in GB> <record file> <command...>
Every 2 s it reads the free space of the volume of the swap files (os.statvfs of /System/Volumes/Data on macOS, else /, the
space available to the user, GB of 2^30 bytes) and adds up the physical footprint (common.footprint_mb) and the RSS of the
processes in its own process group, that is of the command and its children. With harness/lib.sh's with_timeout in front,
as in the drivers, the guard leads a process group of its own, and a time limit ends the guard and the command
together. Started otherwise, it makes itself the leader of a new group first.
1. Free space below the limit: one JSON line to the record file ("guard": "disk", "ended": true, the free space, the time,
   the seconds since the start, and the largest footprint and RSS seen), then the whole group ends, itself included: TERM,
   and KILL 10 s later. The exit status is then 128 + 15 or 128 + 9 (with_timeout reports a signal so).
2. Otherwise it waits for the command, exits with its status, and the record file gets one line with "ended": false, the
   least free space and the largest footprint and RSS seen.
The largest footprint seen here is a sample every 2 s of the sum over the group. The peak footprint of a run comes from
/usr/bin/time -l, which reads the lifetime maximum of the timed process itself. The runners of SDDP.jl and MSPPy write their
progress as they go (PHASE_LOG, PROGRESS_LOG), so the iteration at the end of a run ended here is known."""
import json
import os
import signal
import subprocess
import sys
import time

from common import footprint_mb

VOLUME = "/System/Volumes/Data" if os.path.isdir("/System/Volumes/Data") else "/"


def free_gb():
    s = os.statvfs(VOLUME)
    return s.f_bavail * s.f_frsize / 2.0 ** 30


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
    limit_gb = float(sys.argv[1])
    record = sys.argv[2]
    cmd = sys.argv[3:]
    if os.getpgid(0) != os.getpid():
        os.setpgid(0, 0)
    pgid = os.getpgid(0)
    t0 = time.time()
    child = subprocess.Popen(cmd)
    top_fp, top_rss, low = 0.0, 0.0, free_gb()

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
            write({"guard": "disk", "ended": False, "limit_gb": limit_gb, "volume": VOLUME, "exit": code,
                   "seconds": time.time() - t0, "min_free_gb": low, "max_footprint_mb": top_fp, "max_rss_mb": top_rss,
                   "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            sys.exit(code if code >= 0 else 128 - code)
        pids, rss = group_members(pgid)
        fp = sum(v for v in (footprint_mb(p) for p in pids) if v is not None)
        top_fp, top_rss = max(top_fp, fp), max(top_rss, rss)
        free = free_gb()
        low = min(low, free)
        if free < limit_gb:
            write({"guard": "disk", "ended": True, "limit_gb": limit_gb, "volume": VOLUME, "free_gb": free,
                   "footprint_mb": top_fp, "rss_mb": top_rss, "footprint_now_mb": fp, "rss_now_mb": rss,
                   "seconds": time.time() - t0, "unix": time.time(), "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "pids": pids})
            sys.stderr.write("disk_guard: %.1f GB free on %s, below %.1f GB: ended\n" % (free, VOLUME, limit_gb))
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
