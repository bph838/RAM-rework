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
  - directml
---

# RAM++ (Swin-L, 384) as an fp16 ONNX model with a variable batch size

An ONNX export of **RAM++** (Recognize Anything Plus) with a **variable batch size** and **fp16 weights**. It is a change of shape and precision, not of model:
the weights, the 4,585-tag list and the thresholds are RAM++'s own. Input and output stay `float32`, so code written for a single-photo float32 RAM++ export
only needs the new file name.

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `ram_fp16_dyn.onnx` | 926,004,138 | `287a2e25ee284c7d9356f11108c719f560877fb335df044f86b2cb97886ffbc2` |

Made from the fp32 export (1,850,348,960 bytes, SHA-256 `51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1`). The same file results on Windows and Linux.
To be sure you get exactly this file, download it from a pinned commit and check the hash.

## Input and output

- Input `input`: `float32`, `[N, 3, 384, 384]`, N variable. NCHW, RGB. Speed was measured at N = 1, 2, 4, 8 (and memory up to 16); accuracy was checked at N = 1, 4 and 8.
- Output `output`: `float32`, `[N, 4585]`: one raw **logit** per tag. No sigmoid and no thresholds are applied.
- Preprocessing used for every result below: squash the photo to 384 x 384 (no crop, no letterbox) with bilinear sampling, `x = pixel / 255`, then
  `(x - mean) / std` with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`. A different resize (for example one with antialiasing)
  changes the logits slightly; the effect on tags was not measured.
- Logits to tags: `p = sigmoid(logit)`, keep tag `i` when `p > threshold[i]` (a threshold of 1 or more switches that tag off). RAM++'s own
  `ram_tag_list.txt` (4,585 words, in output order) and `ram_tag_list_threshold.txt` are not included here; take them unchanged from the RAM++ project.

```python
import numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.enable_mem_pattern = False
s = ort.InferenceSession("ram_fp16_dyn.onnx", so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
logits = s.run(None, {"input": batch})[0]          # batch: float32 [N, 3, 384, 384], preprocessed as above
p = 1 / (1 + np.exp(-logits))                      # then compare with the per-tag thresholds
```

## Speed and memory (one PC: NVIDIA RTX 2070 SUPER, DirectML, onnxruntime-directml 1.24.4, `ORT_ENABLE_BASIC`)

Milliseconds per photo, mean of 12 timed calls after 3 warm-up calls, 3 runs each:

| Batch | fp16 (this file) | fp32 export | Single-photo int8 export (`anakhiu/ram-plus-onnx-int8`) |
|---|---|---|---|
| 1 | **61.6** | 107.8 | 117.6 |
| 2 | 97.3 | 140.5 | n/a |
| 4 | 68.2 | 105.6 | n/a |
| 8 | **53.8** | 90.5 | n/a |

- Most of the gain over the int8 file comes from fp16 itself, not from batching: batch 8 is only 12.7% cheaper per photo than batch 1 for this file.
  **Use batch 1 or batch 8.** Batch 2 is much slower per photo, and batch 4 is slower than batch 1.
- Video memory used by the process: about 900 MB for the weights plus about 200 MB per photo in the batch (1.1 GB at batch 1, 2.6 GB at batch 8, 4.2 GB at batch 16).
  Smaller cards were calculated from this, not tested.
- **On the CPU this file is slower, not faster**: 1,538 ms per photo at batch 1 with 4 threads, against 1,138 ms for the fp32 export and 1,124 ms for the int8 export
  (same PC). Do not use this file as the fallback for machines without a usable graphics card.

## Accuracy

Reference: the original PyTorch RAM++ model in fp32, on 200 varied photos. Compared with ONNX Runtime on the CPU (CPU provider) unless noted.

| Check | Result |
|---|---|
| fp16 vs the original PyTorch model, 200 photos, batch 8 | max logit difference 0.108, mean 0.0004; 99.97% of tags kept (worst photo 94.4%), 0.01 extra tags per photo |
| 40 photos, batches 1 and 8 | 100% of tags identical to PyTorch, none added |
| Same photo alone and inside a batch (batch 8 vs batch 1) | max logit difference 7.8e-3; no tag changed |
| Same photo at different positions of a batch | max logit spread 0.001 |
| A batch of the most extreme photos (darkest, brightest, flattest, most contrasty) vs each alone | max logit difference 7.8e-3 |
| fp16 vs fp32 on DirectML, 16 photos | 99.1% of tags kept, 0.06 extra tags per photo, batch 1 and batch 8 identical |
| fp16 vs the single-photo int8 export (`anakhiu/ram-plus-onnx-int8`) | 96.57% of the int8 export's tags kept, about 1.15 extra tags per photo |

The last row is lower than the others because the int8 export itself differs from the original model: the fp32 export gives the same 96.57%, and the int8 file's own
logits differ by about 2% of its tags between the CPU and DirectML. If you replace an int8 export by this file, expect roughly one tag per photo to change, mostly tags near their threshold.

## How it was made

- Original weights `ram_plus_swin_large_14m.pth` (3,010,210,801 bytes, SHA-256 `497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d`) from
  `xinyu1205/recognize-anything-plus-model`; original code `xinyu1205/recognize-anything` at commit `7cb804a8609e9f4b1a50b7f31436d2df40bb9481`.
- A small wrapper returns the logits for all 4,585 tags. It replaces upstream's per-photo Python loop by one batched `einsum` (same arithmetic), and replaces upstream's
  `window_reverse`, which computes the batch with `int(...)` and so freezes the batch size of the trace into an exported graph. The patched version uses `-1` for the batch.
- Export with PyTorch 2.13, `torch.onnx.export(..., dynamo=False)`, opset 17, a dynamic batch axis on input and output.
- fp16 with `onnxconverter_common` 1.16.0 (`float16.convert_float_to_float16`, `keep_io_types=True`), then one fix-up: a `Cast` node (`/tagging_head/Cast`) that the converter
  left as `to=float32` while its consumers are float16 (ONNX Runtime refuses to load the file otherwise) is set to `to=float16`. A few weights near 1e-8 were clamped to 1e-7.

## Limitations

- Speed and memory were measured on one PC with one NVIDIA card. fp16 on AMD or Intel cards through DirectML was not tested.
- Accuracy was checked on 200 photos (a 1,000-photo check was not done). Photos of special types such as panoramas and screenshots were not picked out by type.
- What happens when a batch does not fit in video memory (an error you can catch, a slow spill into system memory, or a driver reset) was not tested.
- The preprocessing was not checked against other image decoders.
- fp16 only. There is no int8 version of this export.

## Licence and lineage

RAM++ (code and weights) is Apache-2.0 (`xinyu1205/recognize-anything`). That project's NOTICE lists BLIP (BSD-3-Clause), Swin Transformer (MIT), pytorch-image-models and
transformers (Apache-2.0). The tools used to make this file are PyTorch (BSD-3-Clause), ONNX (Apache-2.0) and onnxconverter-common (MIT); none ships inside the file. This
repository is Apache-2.0, following the original; if you redistribute it, keep the Apache-2.0 licence text and the notices of the original project with it.
Earlier ONNX exports this work builds on: `CannotFindObject/RAM_ONNX` and `anakhiu/ram-plus-onnx-int8` (both declare Apache-2.0).
