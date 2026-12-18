"""Step 2: reference set. Photos -> data/inputs.npy, today's logits (data/logits_today_<provider>.npy), tag sets.
Photos are identified by index (sorted file order) only; data/ is git-ignored."""
import argparse, glob, json, os, sys, time
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
import preprocess as pp

ap = argparse.ArgumentParser()
ap.add_argument("--provider", required=True, choices=["cpu", "dml"])
ap.add_argument("--model", default="models/ram_plus_int8.onnx")
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()

photos = sorted(p for p in glob.glob("data/photos/*") if os.path.isfile(p) and os.path.splitext(p)[1].lower() in pp.IMAGE_EXTS)
print(len(photos), "photos")
inp = "data/inputs.npy"
if os.path.exists(inp):
    X = np.load(inp)
else:
    t = time.time(); bad = []; xs = []; kept = []
    for i, p in enumerate(photos):
        try: xs.append(pp.preprocess(p)[0]); kept.append(p)
        except Exception as e: bad.append((i, os.path.basename(p), repr(e)))
    X = np.stack(xs); np.save(inp, X)
    json.dump(kept, open("data/photo_order.json", "w")); json.dump(bad, open("data/skipped.json", "w"))
    print(f"preprocessed {len(X)} photos in {time.time()-t:.0f}s -> {inp} {X.shape} {X.nbytes/1e6:.0f} MB; SKIPPED {len(bad)} (see data/skipped.json): indices {[b[0] for b in bad]}")

so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
if a.provider == "dml":
    so.enable_mem_pattern = False
    prov = [("DmlExecutionProvider", {"device_id": 0, "performance_preference": "high_performance"})]
else:
    so.intra_op_num_threads = a.threads; prov = ["CPUExecutionProvider"]
s = ort.InferenceSession(a.model, so, providers=prov)
t = time.time()
L = np.concatenate([s.run(None, {"input": X[i:i+1]})[0] for i in range(len(X))])
print(f"{a.provider}: {len(X)} photos in {time.time()-t:.0f}s ({(time.time()-t)/len(X)*1000:.0f} ms/photo) logits {L.shape}")
np.save(f"data/logits_today_{a.provider}.npy", L)
names, thr = pp.load_tags()
tags = [[n for n, _ in pp.pick(l, names, thr)] for l in L]
json.dump(tags, open(f"data/tags_today_{a.provider}.json", "w"))
c = [len(t) for t in tags]
print(f"tags per photo: min {min(c)} mean {np.mean(c):.1f} max {max(c)}; photos with 0 tags: {sum(x==0 for x in c)}")
