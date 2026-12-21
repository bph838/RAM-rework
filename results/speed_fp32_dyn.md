# Speed on the card (DirectML), fp32 dynamic-batch model

Model `ram_fp32_dyn.onnx` (c17b), SHA-256 `51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1`.
RTX 2070 SUPER (8 GB), onnxruntime-directml 1.24.4, `ORT_ENABLE_BASIC`, memory pattern off, DmlExecutionProvider (high_performance).
Method: `src/bench_gpu.py`, 3 warm-up calls then the mean of 12, real photos as input, 3 identical runs on 2026-12-21 (14:23-14:25).
Other programs held about 1.7 GB of the card and 5-43% utilisation before each run (see `util_before_run_pct`), so absolute numbers carry some noise.
Raw: `bench_fp32_dyn.csv`, `bench_fp32_dyn_run2.csv`, `bench_fp32_dyn_run3.csv`. Harness check on today's int8 file: `bench_int8_today.csv`.

| Batch | ms/photo (mean of 3 runs; range) | vs batch 1 | ms/call | GPU util | Peak card memory (whole card) |
|---|---|---|---|---|---|
| 1 | 107.8 (107.5-107.9) | n/a | 107.8 | 50-60% | 3.9 GB |
| 2 | 140.5 (140.2-140.8) | 30% slower | 281 | 60% | 4.3 GB |
| 4 | 105.6 (104.7-106.2) | 2% cheaper | 423 | 74% | 5.2 GB |
| 8 | 90.5 (90.3-90.6) | **16.1% cheaper** (15.8-16.3) | 724 | 85% | 6.8 GB |

- Batch 1 measured again at the end of each run: 109.4 ms (no drift).
- First call for a new shape: batch 2 about 300-320 ms, batch 4 about 450 ms, batch 8 about 765 ms (steady state 281 / 423 / 724).
- Today's int8 file at batch 1 (same machine, same harness): 117.6 ms/photo (brief: 115). fp32 at batch 1 is 8% faster than it; fp32 at batch 8
  is about 23% cheaper per photo than it.
- Brief section 5 rule (stop if batch 8 is not at least 15% cheaper per photo than batch 1): **met, narrowly (16.1%)**.
- Not checked: nodes falling back to the CPU on DirectML (ORT warns that some nodes were not assigned to the preferred provider);
  fp16 and int8 variants; memory limits on 6 GB and 4 GB cards (peak at batch 8 was 6.8 GB for the whole card, about 5.1 GB excluding other programs).

## Experiment: folding the shape plumbing (negative result, 2026-12-21)

`src/fold_shapes.py` replaced 180 `Gather(Shape(x), i)` nodes (dimensions other than the dynamic batch) with constants: the file
`ram_fp32_dyn_folded.onnx` (1,850,318,731 bytes, SHA-256 `8480c75cf362cf3bdd629559f7a091310c012e00b69412fa8db51bbec5b926f1`, local only, not uploaded).
- Same answers as the unfolded file: max logit diff exactly 0.0 at batches 1, 3 and 8 (CPU build).
- CPU-assigned nodes on DirectML: 885 -> 14 (`inspect_nodes_fp32_dyn_folded.json`).
- DirectML speed unchanged, 3 runs (`bench_fp32_dyn_folded_run*.csv`): batch 1 107.3 ms/photo, batch 4 106.0, batch 8 91.0 (15.2% cheaper than batch 1; runs: 17%, 14%, 15%).
  Peak card memory about 0.6 GB higher at batch 8 (7.4-7.6 GB vs 6.8 GB for the whole card).
- Conclusion: the per-call cost is GPU compute, not shape plumbing or CPU hops. Not shipped.
