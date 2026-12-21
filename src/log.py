"""Timestamped, flushed logging for every long step. `from log import log`; log("what is happening")."""
import time
_T0 = time.time()

def log(*a):
    print(time.strftime("%H:%M:%S"), f"[+{time.time()-_T0:6.0f}s]", *a, flush=True)
