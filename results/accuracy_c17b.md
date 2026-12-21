# Accuracy, fp32 dynamic-batch export (c17b), 200 photos

Model `ram_fp32_dyn.onnx`: 1,850,348,960 bytes, SHA-256 `51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1`.
Run 2026-12-21 on the RunPod pod, onnxruntime 1.32.0 CPU build, `ORT_ENABLE_BASIC`. Correctness only, not a timing. Photos by index only.
Raw output: `compare_c17b_n200_raw.txt`. Log: `logs/compare_c17b_n200.log` on the pod.

| Check | Batch 1 | Batch 4 | Batch 8 |
|---|---|---|---|
| Logits vs fp32 PyTorch, max abs diff | 0.0002 | 0.0002 | 0.0002 |
| Logits vs fp32 PyTorch, mean abs diff | 0.00000 | 0.00000 | 0.00000 |
| Tags kept vs PyTorch (mean / min) | 100% / 100% | 100% / 100% | 100% / 100% |
| New tags per photo vs PyTorch | 0.00 | 0.00 | 0.00 |
| Logits vs today's int8 file on DirectML, max / mean abs diff | 2.20 / 0.0597 | 2.20 / 0.0597 | 2.20 / 0.0597 |
| Today's tags kept (mean / worst photo) | 96.57% / 66.7% | 96.57% / 66.7% | 96.57% / 66.7% |
| New tags per photo vs today's file | 1.14 | 1.14 | 1.14 |
| Batch independence vs batch 1, max abs logit diff | n/a | 1.24e-5 | 1.24e-5 |

- Same photo at positions 0..3 of a batch of 4, different neighbours: max spread 0.0.
- Mixed batch of 6 extreme photos (by tensor mean and std: darkest, brightest, flattest, most contrasty; indices 73, 74, 39, 151, 87, 26)
  against each alone: max abs diff 2.26e-6; against PyTorch: identical. It does not prove coverage of panoramas or screenshots, which were not selected by type.
- Brief section 6 bars: batch independence within 1e-4: **met**. Tags vs today's file (>= 98% kept, <= 1 new/photo): **not met (96.57%, 1.14)**.
  The same figures come from fp32 PyTorch itself against today's file (step 3), so the gap is today's int8 quantisation, not this export.
- The first export (c17, traced at batch 2) was wrong at every batch except 2 (max logit diff 12.6): see `models.md`.
