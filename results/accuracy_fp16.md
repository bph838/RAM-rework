# Accuracy, fp16 dynamic-batch model (`ram_fp16_dyn.onnx`)

926,004,138 bytes, SHA-256 `287a2e25ee284c7d9356f11108c719f560877fb335df044f86b2cb97886ffbc2` (identical file made on this PC and on the pod). Hub copy: private repo
`BPHoops/ram-plus-batch-fp16`. Runs on the RunPod pod, 2026-12-21, onnxruntime 1.32.0 CPU build, `ORT_ENABLE_BASIC`: correctness only, not timings. Photos by index only.
Reference: fp32 PyTorch logits (`logits_pytorch.npy`) and today's int8 file on DirectML. Raw output: `compare_fp16_n200_b8_raw.txt`, `compare_fp16_n40_raw.txt`.

## 200 photos, batch 8
| Check | Result |
|---|---|
| Logits vs fp32 PyTorch | max abs diff 0.108, mean 0.00042 |
| Tags vs fp32 PyTorch | 99.97% kept (mean), worst photo 94.4%, 0.01 new/photo |
| Tags vs today's int8 (DirectML) | 96.57% kept, worst photo 66.7%, 1.15 new/photo (fp32 gave 96.57% / 1.14) |
| Same photo at positions 0..3 of a batch of 4 | max spread 0.00098 |

## First 40 photos, batches 1 and 8
| Check | Batch 1 | Batch 8 |
|---|---|---|
| Logits vs fp32 PyTorch, max / mean abs diff | 0.0261 / 0.00037 | 0.0249 / 0.00037 |
| Tags vs fp32 PyTorch | 100%, 0 new | 100%, 0 new |
| Tags vs today's int8 | 96.76%, 0.93 new/photo | 96.76%, 0.93 new/photo |

- Batch independence, batch 8 vs batch 1: max abs logit diff 7.8e-3 (fp32: 1.2e-5). The brief's 1e-4 bar is for fp32; fp16 is allowed to be looser. No tag changed on these photos.
- Mixed batch of 8 extreme photos (by tensor mean/std; indices 14, 18, 29, 39, 4, 11, 33, 26) vs each alone: max abs diff 7.8e-3; vs PyTorch 100% of tags, 0 new.
  Selected by pixel statistics, not by photo type: panoramas and screenshots are not confirmed to be in it.
- On DirectML (16 photos): fp16 keeps 99.1% of fp32's tags, 0.06 new/photo; batch 1 and batch 8 logits identical.
- On the CPU fallback, fp16 is 37% slower than today's int8 (1,538 vs 1,124 ms/photo, 4 threads): see `bench_cpu_fallback.csv`.
- Not yet checked: memory limits on 6 GB and 4 GB cards, other graphics-card vendors, the 1,000-photo final check.
