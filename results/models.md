# Models produced or used (file name, size, SHA-256)

| File | Bytes | SHA-256 | Notes |
|---|---|---|---|
| ram_plus_int8.onnx (today's file, anakhiu/ram-plus-onnx-int8) | 872,789,856 | 44836da6724dcbdd7446632599c190426af96bd47d4457d47d876b019e10f8bd | Matches the brief. Batch fixed at 1. |
| ram_plus_swin_large_14m.pth (original RAM++ checkpoint, xinyu1205/recognize-anything-plus-model) | 3,010,210,801 | 497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d | Upstream code pinned at 7cb804a8609e9f4b1a50b7f31436d2df40bb9481 |
| **ram_fp32_dyn.onnx** (c17b) | 1,850,348,960 | 51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1 | fp32, opset 17, classic exporter (torch 2.13, dynamo=False), input `input` [batch,3,384,384], output `output` [batch,4585] logits. Needs the `window_reverse` patch in src/ram_wrapper.py (upstream bakes the traced batch with `int()`). Private HF repo BPHoops/ram-plus-batch, hub hash verified 2026-12-21. |
| ~~ram_fp32_dyn.onnx (c17, first export)~~ | 1,850,284,482 | 8a3d897ac2261d59cd90bcfbf4521f78cdddbef2fc85edf9df94a740c7542304 | BROKEN: batch 2 baked in (right only at batch 2). Do not use. |

Correct only at batch 2 means: max logit diff vs PyTorch 12.6 at batches 1, 4, 8.
| ram_fp32_dyn_folded.onnx (local experiment) | 1,850,318,731 | 8480c75cf362cf3bdd629559f7a091310c012e00b69412fa8db51bbec5b926f1 | c17b with 180 Gather(Shape) nodes folded to constants (`src/fold_shapes.py`). Identical answers, no speed gain, +0.6 GB card memory. Local only, not uploaded, not shipped. |
| ram_fp16_dyn.onnx | 926,004,138 | 287a2e25ee284c7d9356f11108c719f560877fb335df044f86b2cb97886ffbc2 | fp16 of c17b via `src/quantize.py` (onnxconverter_common 1.16.0, keep_io_types, one Cast fix-up). 61.6 ms/photo at batch 1 and 53.8 at batch 8 on the RTX 2070 SUPER (DirectML). An earlier fp16 file, `22e4104e...87d3`, failed to load in ORT and was discarded. 200-photo accuracy check done (`accuracy_fp16.md`): 99.97% of PyTorch's tags. Reproduced byte-for-byte on the pod; private HF repo `BPHoops/ram-plus-batch-fp16` (hash verified). |
