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
  - fp16
---

# RAM++ (Swin-L, 384) as fp16 ONNX with a variable batch size

**Status: private and experimental. Validation is in progress.** This is the fp16 version of `BPHoops/ram-plus-batch` (the fp32 export). Same
model, same tag list and thresholds, half the file size. Input and output stay float32.

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `ram_fp16_dyn.onnx` | 926,004,138 | `287a2e25ee284c7d9356f11108c719f560877fb335df044f86b2cb97886ffbc2` |

The same file is produced on a Windows PC and on a Linux pod from the fp32 file below (identical SHA-256).
Source: `ram_fp32_dyn.onnx`, 1,850,348,960 bytes, SHA-256 `51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1`.

## Input and output

- Input `input`: `float32`, `[N, 3, 384, 384]`, N variable (1, 2, 4 and 8 tested). NCHW, RGB. Output `output`: `float32`, `[N, 4585]`, raw logits.
- Preprocessing, the logit-to-tag rule and the tag list are exactly as in the fp32 repository: squash to 384 x 384 (bilinear), `/255`, ImageNet
  mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`; `p = sigmoid(logit)`, keep a tag when `p > threshold[i]`.
  RAM++'s own tag list and thresholds are not included.

## How it was made

`onnxconverter_common` 1.16.0 (`float16.convert_float_to_float16`, `keep_io_types=True`) on the fp32 export, then one fix-up: a `Cast` node
(`/tagging_head/Cast`) that the converter left as `to=float32` while its consumers are float16 (ONNX Runtime refuses to load the file without it) is set
to `to=float16`. The converter clamped a few weights near 1e-8 to 1e-7. Nothing else in the graph is changed. Script: `src/quantize.py`.

## Verified so far

- Loads and runs on DirectML (onnxruntime-directml 1.24.4); all outputs finite.
- 16 photos, both on DirectML: fp16 keeps 99.1% of fp32's tags (worst photo 92%) with 0.06 extra tags per photo; the logits for a photo are identical at batch 1 and batch 8.
- On the CPU (onnxruntime CPU provider), 3 photos: fp16 differs from fp32 by at most 0.006 in logit.
- Speed on an RTX 2070 SUPER (DirectML, `ORT_ENABLE_BASIC`, 3 runs, ms per photo): batch 1 **61.6**, batch 2 97.3, batch 4 68.2, batch 8 **53.8**.
  The fp32 file gives 107.8 / 140.5 / 105.6 / 90.5 on the same card, and the widely used single-photo int8 file 117.6. Batch 2 and batch 4 are slower per
  photo than batch 1; use batch 1 or 8. Peak memory for the whole card at batch 8 was 3.8 GB.
- **On the CPU fp16 is slower**: 1,538 ms per photo at batch 1 with 4 threads, against 1,138 ms for fp32 and 1,124 ms for the int8 file. A fallback for machines
  without a usable graphics card should not be this file.

Not done yet: the 200-photo accuracy check against PyTorch, failure-case photos, memory limits on smaller cards, and other graphics-card vendors
(only an NVIDIA RTX card was tested).

## Licence and lineage

RAM++ (code and weights) is Apache-2.0 (`xinyu1205/recognize-anything`); upstream's NOTICE lists BLIP (BSD-3-Clause), Swin Transformer (MIT),
pytorch-image-models and transformers (Apache-2.0). `onnxconverter-common` is MIT. This repository follows the original Apache-2.0 licence; the licence
trail is not yet complete.
