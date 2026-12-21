"""Video memory the MODEL'S OWN PROCESS needs on DirectML, per batch size (not the whole card, which includes other programs).
.venv-gpu\\Scripts\\python src/mem_limits.py --models models/ram_fp16_dyn.onnx:1,2,4,8,16 models/ram_fp32_dyn.onnx:1,2,4,8
Each batch size runs in a FRESH process (so memory kept by an earlier run cannot hide the need). Reads Windows' per-process counter
'\\GPU Process Memory(pid_<pid>_*)\\Dedicated Usage' (one PowerShell call, about 1 s). Reports: after loading the weights, peak while running, after running.
Does NOT try to exceed the card: sizes that would not fit are extrapolated, not forced. Writes results/mem_limits.csv."""
import argparse, csv, json, os, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(__file__))
from log import log

def proc_mb(pid):
    cmd = f"(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object {{ [math]::Round($_.Sum/1MB) }}"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True)
    try: return float(r.stdout.strip() or 0)
    except ValueError: return float("nan")

def smi_used():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True); return float(r.stdout.strip())

def child(model, batch):
    import numpy as np, onnxruntime as ort
    pid = os.getpid(); X = np.load("data/inputs.npy", mmap_mode="r")
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.enable_mem_pattern = False
    out = dict(model=os.path.basename(model), batch=batch, error=None)
    try:
        s = ort.InferenceSession(model, so, providers=[("DmlExecutionProvider", {"device_id": 0, "performance_preference": "high_performance"})])
        out["after_load_mb"] = proc_mb(pid)
        peak = [0.0]; stop = [False]
        def poll():
            while not stop[0]: peak[0] = max(peak[0], proc_mb(pid))
        th = threading.Thread(target=poll, daemon=True); th.start()
        reps = np.resize(np.arange(len(X)), batch); x = np.ascontiguousarray(X[reps])
        t = time.time(); n = 0
        while n < 4 or time.time() - t < 4: s.run(None, {"input": x}); n += 1
        stop[0] = True; th.join(5); out["peak_mb"] = peak[0]; out["after_run_mb"] = proc_mb(pid); out["calls"] = n
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("RESULT " + json.dumps(out), flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*"); ap.add_argument("--child", action="store_true"); ap.add_argument("--model"); ap.add_argument("--batch", type=int)
a = ap.parse_args()
if a.child: child(a.model, a.batch); sys.exit(0)
rows = []
log(f"card before: {smi_used():.0f} MiB used by everything (other programs included)")
for spec in a.models:
    path, bl = spec.rsplit(":", 1)
    for b in [int(v) for v in bl.split(",")]:
        log(f"{os.path.basename(path)} batch {b}: fresh process")
        r = subprocess.run([sys.executable, __file__, "--child", "--model", path, "--batch", str(b)], capture_output=True, text=True, timeout=300)
        line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
        if not line: log(f"  no result (exit {r.returncode}); stderr tail: {r.stderr[-300:]!r}"); rows.append(dict(model=os.path.basename(path), batch=b, error=f"no result, exit {r.returncode}")); continue
        d = json.loads(line[7:]); rows.append(d)
        log("  " + (f"ERROR {d['error']}" if d["error"] else f"weights {d['after_load_mb']:.0f} MB, peak {d['peak_mb']:.0f} MB, after run {d['after_run_mb']:.0f} MB ({d['calls']} calls)"))
keys = ["model", "batch", "after_load_mb", "peak_mb", "after_run_mb", "calls", "error"]
with open("results/mem_limits.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print(f"\n{'model':18s} {'batch':>5} {'weights MB':>11} {'peak MB':>9} {'after MB':>9}")
for d in rows: print(f"{d['model']:18s} {d['batch']:>5} " + (f"{d.get('after_load_mb',0):>11.0f} {d.get('peak_mb',0):>9.0f} {d.get('after_run_mb',0):>9.0f}" if not d.get("error") else f"  {d['error'][:60]}"))
log("wrote results/mem_limits.csv")
