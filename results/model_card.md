---
license: apache-2.0
base_model: xinyu1205/recognize-anything-plus-model
library_name: onnx
pipeline_tag: image-classification
tags:
  - onnx
  - ram-plus
  - recognize-anything
  - image-tagging
  - dynamic-batch
---

# RAM++ (Swin-L, 384) as ONNX with a variable batch size

**Status: private and experimental.** A change of shape, not of model: the RAM++ weights are unchanged. The only difference from the
single-photo ONNX exports is that the batch size is variable. Validation is still in progress (see "Verified so far" below).

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `ram_fp32_dyn.onnx` | 1,850,348,960 | `51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1` |

fp32 weights, opset 17, a single file (no external data).

## Input and output

- Input `input`: `float32`, shape `[N, 3, 384, 384]`, N from 1 up (N = 1, 2, 4 and 8 tested). NCHW, RGB.
- Output `output`: `float32`, shape `[N, 4585]`: one raw **logit** per tag (no sigmoid, no thresholds applied).
- Preprocessing used for all checks: squash the photo to 384 x 384 (no crop, no letterbox) with bilinear sampling, `x = pixel / 255`,
  then `(x - mean) / std` with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- Turning logits into tags: `p = sigmoid(logit)`, keep a tag when `p > threshold[i]`. The tag list (4,585 words, in output order) and the
  per-tag thresholds are RAM++'s own `ram_tag_list.txt` and `ram_tag_list_threshold.txt`, unchanged and not included here.

## How it was made

- Original weights: `ram_plus_swin_large_14m.pth` from `xinyu1205/recognize-anything-plus-model` (3,010,210,801 bytes,
  SHA-256 `497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d`).
- Original code: `xinyu1205/recognize-anything` at commit `7cb804a8609e9f4b1a50b7f31436d2df40bb9481`.
- A small wrapper returns the logits for all 4,585 tags. It replaces upstream's per-photo Python loop with one batched `einsum`
  (same arithmetic) and replaces upstream's `window_reverse`, which computes the batch with `int(...)` and so freezes the batch size
  of the trace into the exported graph (a first export, traced at batch 2, was correct only at batch 2). The patched version uses
  `-1` for the batch. Same arithmetic, same weights.
- Export: PyTorch 2.13, `torch.onnx.export(..., dynamo=False)`, opset 17, `dynamic_axes` on the batch dimension of input and output.

## Verified so far

- The wrapper matches upstream's own arithmetic to a maximum logit difference of 3.8e-6 (fp32, PyTorch).
- ONNX Runtime (CPU build), 200 reference photos, batches 1, 4 and 8: maximum logit difference against PyTorch 0.0002 (mean 0.00000), and
  100% of the tags identical with none added.
- Batch independence: the logits for a photo differ by at most 1.2e-5 between batch 1 and batches of 4 or 8. The same photo at different positions
  of a batch gives identical logits. A batch of the most extreme photos (darkest, brightest, flattest, most contrasty) gives the same logits as
  each photo alone (max difference 2.3e-6).
- fp32 against a widely used single-photo int8 export (`anakhiu/ram-plus-onnx-int8`), 200 photos: the fp32 model keeps 96.6% of that
  file's tags with about 1.1 extra tags per photo. That gap comes from the int8 quantisation, not from this export.

Not done yet: DirectML correctness and speed, fp16 and int8 variants, memory limits at larger batches. **No speed claims are made.**
Panoramas and screenshots were not selected as test cases by type.

## Licence and lineage

RAM++ (code and weights) is Apache-2.0 (`xinyu1205/recognize-anything`). Upstream's NOTICE lists BLIP (Salesforce, BSD-3-Clause),
Swin Transformer (MIT), pytorch-image-models and transformers (Apache-2.0). Conversion tools: PyTorch (BSD-style), ONNX (Apache-2.0).
This repository's contents follow the original Apache-2.0 licence; the licence trail is not yet complete.
