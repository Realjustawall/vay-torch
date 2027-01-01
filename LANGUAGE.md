# Training and benchmark notes

The independent engine in tensor.py uses NumPy on CPU. Its graph supports first-order derivatives for the operations used in language.py. Tensor.to creates a new leaf. Keep parameters contiguous. Use trusted local checkpoints. The ATen GPU adapter requires CUDA PyTorch and implements array operations with torch kernels. Gradients and optimizer logic are in tensor.py. The alternative CuPy path has not been validated. The old preview.zip contains only the previous classifier build.

## Train

Use raw UTF-8 text or source code. The vocabulary is 256 byte values. The model uses six blocks, ten heads, width 640, a context of 64, learned positions and 29,859,840 float32 weights. Checkpoints include optimizer moments, step, model configuration, corpus digest and batch size. Plan for about 359 MB plus temporary space during replacement.

    python train_text.py input.txt model.npz --steps 100
    python train_text.py input.txt model.npz --steps 100 --resume
    python train_text.py input.txt gpu.npz --device aten:cuda:0

The final 10% of bytes are reserved before windowing. Incomplete windows are discarded. Avoid using repeated test observations to tune a model. Generation now caches keys and values until learned positions roll over. The comparison script still uses full-window decoding for both engines. This is a text completion experiment without instruction tuning.

## Reproduce

Use Python 3.10, NumPy 2.2.6, psutil and torch 2.6.0+cu126. Set OPENBLAS_NUM_THREADS to 4. Use the unmodified [Tiny Shakespeare corpus](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt). Run each command in a fresh process.

    python test_language.py
    python test_language.py aten:cuda:0
    python test_layers.py
    python test_media.py
    python compare_lm.py vay input.txt 100 cpu
    python compare_lm.py torch input.txt 100 cpu
    python compare_lm.py vay input.txt 100 aten:cuda:0
    python compare_lm.py torch input.txt 100 cuda
    python report_lm.py

The report reads the saved single CPU runs (repeat-cpu and lm-torch) and three GPU runs per engine (repeat-vay and repeat-torch). Other lm files document earlier configurations. GPU trials alternated order. CPU measurements are single observations under varying system load. Compare wall time separately from process CPU time. Setup is excluded. Training includes first-step optimizer allocation and data batching. The reference uses eager AdamW with foreach disabled. Each run uses seed 711, 100 batches of 8 sequences, and 111,488 held-out targets. GPU scatter can vary between runs. Peak working set includes runtime libraries. Pool bytes are peak reserved CUDA allocator bytes, excluding other device allocations. No GPU utilization trace was recorded.

|Engine|Train s|Test s|Greedy bytes/s|Peak RAM MB|Reserved GPU MB|Top-1 %|Loss|Perplexity|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Vay CPU|65.91|42.91|40.16|754|–|24.18|2.6656|14.377|
|Torch CPU|37.25|21.76|79.07|1090|–|24.22|2.6660|14.382|
|Vay ATen|3.74|2.00|185.85|1071|747|24.18|2.6660|14.383|
|Torch CUDA|3.51|1.85|259.41|1231|581|24.22|2.6653|14.372|

The outputs remain repetitive. No question-answering, billion-scale training, or speed advantage was demonstrated. The GPU adapter still reserves more memory than the reference.

## Other paths

formats.session(model_path,dll_path) returns a reusable classifier callable. Run bench_session.py with the extracted preview directory. Measurements exclude Python startup and imports. The tiny VT01 result does not predict GGUF latency. retorch.py accepts --interactive to keep a single llama-server alive until /exit. This interactive path has not been exercised on GGUF here.

torch_backend.py depends on PyTorch for image and video classification, variational autoencoders, data workers, mixed precision, graph compilation and distributed wrappers. Only synthetic CPU updates and output shapes were checked for the media models. No trained media weights are supplied. Multi-device operation, compilation and mixed precision remain unverified. Independent higher derivatives, a graph compiler, and a full model ecosystem remain outside the implemented coverage.
