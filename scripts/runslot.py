"""Machine-wide run slots for the example and notebook runners.

When several people (or agents) build the course on one machine at the same
time, each runner first waits for one of SLOTS lock files in /tmp, so the
examples do not fight over the CPU and their timings stay meaningful. On a
system without fcntl (Windows) this does nothing.
"""
import time

SLOTS = 2
_held = None


def acquire(slots=SLOTS):
    global _held
    try:
        import fcntl
    except ImportError:
        return
    told = False
    while True:
        for i in range(slots):
            f = open(f"/tmp/introduction-of-ai-run{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                _held = f  # kept open (and locked) until the process ends
                return
            except BlockingIOError:
                f.close()
        if not told:
            print("waiting for a free run slot (other runs in progress)...", flush=True)
            told = True
        time.sleep(3)


# one thread per run: two runs at a time on a small machine is enough
ENV = {"PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
