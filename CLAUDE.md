# RAM++ batch re-export

Goal: an ONNX RAM++ model with a variable batch size, same answers as the existing file, measured on DirectML.
Full brief: brief/ram-batch-reexport.md. Order of work: brief/ram-batch-reexport-project-outline.md section 7.

## Rules
- Small steps. One script, run it, show the output, then the next. Say what failed, with the output.
- Never commit weights (.pth, .onnx), photos or .npy files. Record file name, size and SHA-256 of every model you produce.
- Time ONLY on onnxruntime-directml (.venv-gpu), on the local RTX 2070 SUPER. Never time on CUDA or the CPU build; the CPU build is for correctness checks.
- The app's preprocessing is fixed (src/preprocess.py): do not "improve" it.
- Do not change the tag list or thresholds. Output is raw logits, input and output names are `input` and `output`.
- If a result is a surprise (a batch is slower, tags differ), report it as it is; do not tune until it looks good.
- Check a licence before using any weights or converter that is not Apache-2.0 or MIT, and write it down in results/licences.md.
- Ask before downloading anything over 1 GB, and before installing anything outside the two virtual environments.

## Remote work (RunPod)
- The user's internet is slow. Big downloads, export and quantisation run on a RunPod pod the user starts; they give an SSH command.
- Photos live in one private S3 bucket (`s3://pirovai-ram-photos`, eu-west-2, AWS profile `pirovai`, account 633764557526; never the `default` profile). Always pass `--profile pirovai` locally. Pods pull the photos with `pod/pull_from_s3.sh` and rebuild the tensors using a read-only key set in the pod's environment; never paste keys in chat. Photos are not committed and are referred to by index only.
- RunPod is Linux + CUDA: use it for correctness only. DirectML timing happens locally, with files fetched via the user's Hugging Face account (BPHoops).

## Commands
- Export: .venv-export\Scripts\python src/export_onnx.py --opset 17 --out models/ram_fp32_dyn.onnx
- Compare: .venv-export\Scripts\python src/compare.py --model models/ram_fp32_dyn.onnx
- Time on the card: .venv-gpu\Scripts\python src/bench_gpu.py --model models/ram_fp32_dyn.onnx
