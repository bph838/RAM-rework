# Licence trail (checked 2026-12-21)

Sources: the installed packages' own metadata (`src/licence_scan.py`, on this PC), PyPI JSON metadata for the packages that were only on the pod, the Hugging Face
public API for model repos, and the `LICENSE` and `NOTICE.txt` files in the pinned upstream clone. "Declared" means what the publisher's metadata says; this is
a record of what was found, not legal advice.

## What ends up inside the files we produce
The `.onnx` files contain only the RAM++ weights and graph. The licence that governs them is the original RAM++ licence.

| Component | Licence | Source of the information |
|---|---|---|
| RAM++ weights `ram_plus_swin_large_14m.pth` (xinyu1205/recognize-anything-plus-model) | Apache-2.0 | HF repo tag and card, 2023-10-25 |
| RAM++ code `xinyu1205/recognize-anything` at commit 7cb804a8609e9f4b1a50b7f31436d2df40bb9481 | Apache-2.0 | `LICENSE` file in the clone (Apache License, Version 2.0) |
| Third-party material in upstream's `NOTICE.txt`: BLIP (Salesforce, BSD-3-Clause per that notice), Swin Transformer (MIT), pytorch-image-models, transformers | as listed in that notice | `NOTICE.txt` in the clone |
| Tag list and thresholds (`ram_tag_list*.txt`) | from RAM++ (Apache-2.0), used unchanged | upstream repo; also published unchanged in the two ONNX repos below |

Apache-2.0 asks for the licence text and notices to travel with redistributed copies; `Photos.Vision/Models/ram_plus.LICENSE` and the notices page in the app are where that belongs.
Not recorded yet: the file `ram_plus_tag_embedding_class_4585_des_51.pth` (the tag embeddings, published in the same weights repo, also Apache-2.0 per that repo) is
part of the model's lineage; its hash was not recorded in this project and where upstream's code loads it from was not re-checked.

## Today's file and its lineage (as given in the brief, repos re-checked)
| Repo | Declared licence | Notes |
|---|---|---|
| `CannotFindObject/RAM_ONNX` (first ONNX export) | Apache-2.0 | HF tag and card; modified 2024-02-03; no separate LICENSE file in the repo |
| `anakhiu/ram-plus-onnx-int8` (today's int8 file) | Apache-2.0 | HF tag and card; modified 2026-07-21; no separate LICENSE file in the repo; file SHA-256 `44836da6...10f8bd` matches the brief |

## Tools used to make and check the new files (none ships inside the model files)
| Tool | Version | Licence | Source |
|---|---|---|---|
| PyTorch | 2.13.0 (pod) | BSD-3-Clause for PyTorch itself; PyPI declares `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT` for the wheel, which bundles other components | PyPI |
| onnx | 1.24.0 | Apache-2.0 | local metadata, PyPI |
| onnxscript | 0.7.2 | MIT | local metadata |
| onnxruntime (CPU) | 1.32.0 | MIT | local metadata |
| onnxruntime-directml | 1.24.4 | MIT | local metadata |
| onnxconverter-common (fp16 conversion) | 1.16.0 | MIT (Copyright Microsoft Corporation) | PyPI |
| transformers | 4.38.2 (pinned for upstream) | Apache-2.0 | PyPI |
| timm | 0.4.12 (pinned for upstream) | Apache-2.0 (classifier) | PyPI |
| huggingface_hub | 2.8.0 on PyPI (pod version not recorded) | Apache-2.0 | PyPI |
| fairscale | 0.4.13 | BSD (classifier) | PyPI |
| scipy | 1.18.1 | BSD | PyPI |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | local metadata |
| Pillow | 13.0.0 | MIT-CMU | local metadata |
| pillow-heif | 1.9.0 | BSD-3-Clause for the package; its binary wheels bundle libheif, which is believed to be LGPL, **not verified here** | local metadata. Used only to open HEIC photos while preprocessing; not part of any shipped file. |

## Result
Every weight, code and tool licence found is Apache-2.0, MIT or BSD, so nothing here conflicts with a commercial app. The two open items are the tag-embedding file's
hash and the libheif note, neither of which affects the model files.
