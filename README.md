# VayTorch and VayRetorch

Train a byte-level transformer on local text, resume a checkpoint, and open the resulting model in a persistent VayRetorch session. The CPU path uses NumPy. GPU training with `aten:cuda:0` requires CUDA PyTorch.

[Language training](LANGUAGE.md) | [Memory experiments](MEMORY.md) | [Inference and model files](INFERENCE.md)

    python train_text.py input.txt model.npz --epochs 1 --compact --recompute
    python retorch.py model.npz --export-vlm model.vlm
    python retorch.py model.vlm --interactive --temperature 0.8 --top-k 16

Use Python with numpy and psutil. The original Windows classifier archive predates the transformer and VLM1 tools. Run these commands from the source checkout.

## Windows x64 classifier

Experimental. Verify preview.zip with SHA256SUMS, extract to a new folder and use an AVX2/FMA CPU. The standalone executable and DLL train and run dense multiclass linear classifiers with float32 weights, stable softmax cross entropy and mini-batch SGD. They do not implement general autograd, deep architectures, LLM training or GPU training. Build with MinGW GCC using `./build.ps1 -Out ./out`. The standalone `vaytorch.exe` and `vaytorch.dll` need no JavaScript runtime. `preview.zip` contains a ready-to-run Windows x64 preview; verify it against `SHA256SUMS` before extraction.

## Train your own model

From the extracted folder with Python and NumPy for CSV conversion, use headerless numeric features and a final zero-based integer label column for training. Prediction rows omit labels. Use identical scaling in both commands. This example uses ten classes, 32 rows per batch, 12 epochs and a learning rate of 0.15. Supply at least 32 training rows or reduce the batch size.

    python prepare.py train.csv train.bin --train --scale 0.0625
    .\vay.exe torch train train.bin new.vt 10 32 12 0.15
    python prepare.py test.csv test.bin --scale 0.0625
    .\vay.exe torch predict test.bin new.vt labels.bin
    python -c "import numpy as np; print(np.fromfile('labels.bin',dtype='<i4'))"

Use `vaytorch.exe train ...` and `vaytorch.exe predict ...` directly. Use fresh outputs. Inputs store little-endian int32 rows and features followed by row-major float32 features and, for training only, int32 labels. VT01 stores four magic bytes, int32 input and class counts, row-major [classes,features] float32 weights and biases. The DLL expects caller-owned contiguous buffers of those lengths. Training starts at zero in the CLI and uses input order. Shuffle data before conversion if needed.

## Run a local GGUF

Requires Python with psutil and a compatible CUDA llama-server installation. The PowerShell wrapper locates LM Studio CUDA12 backend 2.45.0 or accepts -Engine. No engine, model, CUDA libraries or private inputs are distributed. A per-run local process binds to loopback with a temporary key and is closed after inference. Switching models launches a fresh session. No persistent chat state. Compare additionally requires nvidia-smi and records device 0. Reports include local prompts indirectly through generated content. Use a new report file.

    .\VayRetorch.ps1 -Model D:\models\model.gguf -Prompt "Two plus two is"
    .\VayRetorch.ps1 -Model D:\models\model.gguf -Compare -Tokens 64 -Report sample.json

The Python controller selects native engine flags. It does not change the quantization, weights or model architecture. Both profiles use one slot, 512 context by default, GPU layers 99, no warmup, greedy sampling, seed 711 and disabled prompt reuse. Lean selects load-mode none, no host buffers, no repack, zero prompt cache RAM and batches of 64. Performance depends on the engine, device, prompt lengths and memory pressure. For large contexts check the actual device budget.

## Classifier formats

    python formats.py digits.vt inputs.npy outputs.npy --chunk 128

Float32 matrices only. VT01 uses mapped weights and the DLL. NPZ and SafeTensors accept weight and bias for the same linear architecture, with safetensors installed for the latter. ONNX Runtime CPU supports models with one matrix input and a first output of class scores. ONNX and GGUF use external engines. No generic transformer conversion. Four classifier formats matched across 360 examples at chunk sizes 1, 127 and 360.

## Evidence

Get digits.csv.gz from https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/digits.csv.gz and place it alongside the compiled artifacts in OUT. bench.py checks its SHA-256. Run python bench.py OUT with NumPy, psutil and CPU PyTorch and save stdout as OUT/bench.json. Run test_cli.py OUT and test_formats.py OUT with onnx, onnxruntime and safetensors. The digits.vt example was trained on 1437 handwritten digits from this dataset with seed 114. Data source is UCI Optical Recognition of Handwritten Digits, E. Alpaydin and C. Kaynak. No dataset bundled.

One CPU thread, same float32 model, initialization, data order, loss, optimizer and steps. Each process runs 31 times, first excluded. Benchmark includes eager PyTorch 2.16.0 CPU and its optimizer versus a fused native loop called from Python. No torch.compile comparison. Median training 1.999 versus 73.992 ms, prediction of 360 rows 0.01724 versus 0.04360 ms. Both got 336 correct, identical labels and maximum weight difference 2.39e-7. Peak process working sets 38.38 versus 317.28 MB include dependencies. Native executable 23552 bytes and DLL 15872 bytes. No universal PyTorch performance or installation size claim.

Bonsai-27B-Q1_0_2.gguf, 3803452480 bytes, LM Studio llama-server fc343a8, RTX 4050 Laptop. Evidence contains generated token IDs and text hashes. For lean vs default use stream, reverse and system at 24 tokens and longforward and longlean at 64. Reverse and longlean ran lean first. Five requests per profile including one repeated prompt. Every compared token matched. Separate ablations bonsai (lean without load-mode none) increased peak RSS and long (load-mode none alone) increased latency. See flags and timings in each file.

For 64 tokens peak working set dropped from 5.38 to 5.91 GB to 1.00 GB. Final process private bytes fell 22 percent and device delta 1.9 to 3.7 percent. Median request latency fell 4.7 to 23.9 percent. Decode throughput fell in some runs, up to 3.1 percent at the median. Device deltas use nvidia-smi snapshots relative to pre-launch usage and include other activity. Windows accounts mapped file pages in working sets. System cache and private allocations differ. No 50 percent total memory, constant throughput or general quality guarantee. Tests cover short prompts only.
