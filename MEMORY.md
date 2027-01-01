# Memory modes

For maximum numerical fidelity with a smaller working set use the first command. The second stores AdamW moments in BF16 and keeps model weights and arithmetic in FP32. The faster optional Windows CPU kernel uses GCC. Training also works without the DLL.

    python train_text.py input.txt exact.npz --recompute
    gcc -O3 -mavx2 -fno-math-errno -ffp-contract=off -shared moments.c -o moments.dll
    python train_text.py input.txt small.npz --compact --recompute

Recomputation saves one boundary per block and replays each block once during reverse mode. This costs extra compute. The model updates independent parameters as gradients become available. This assumes no aliased storage, gradient accumulation or global clipping. Reload the last good checkpoint if an update fails midway. Resume restores the stored optimizer precision. Pass --recompute again to keep the same memory policy.

The CLI maps data read-only, hashes in chunks and expands only batch IDs to int64. Training checkpoints are written one tensor at a time. Inference skips optimizer state. The comparison script retains the optimizer and uses the original in-memory corpus to match earlier runs.

## Fixed workload

See [method](LANGUAGE.md). Run python report_memory.py to summarize raw files. For compare_lm.py use vay for streamed updates, exact for FP32 replay, compact for compressed moments, and lowram for both. One run per new mode. Prior reference data uses the saved single CPU observations and GPU trial zero. Some measurements overlapped on the host. Timing comparisons are inconclusive. GPU pool is reserved allocator memory. Host RSS includes dependencies. CPU rows have no CUDA allocations. The training run covers only 51,200 targets and produces repetitive text. Small differences here do not establish general accuracy parity.

## Coverage

test_memory.py compares streaming and replay with ordinary backward at matching precision, verifies restored training and checks greedy cache rollover. test_spatial.py compares channels-last convolution and average pooling in 1D through 3D against PyTorch. test_ops.py covers orthonormal complex FFT pairs, sparse COO by dense multiplication and square matrix solve. All three accept aten:cuda:0 as an optional argument. These operators have first-order derivatives and limited layouts. The CUDA path uses PyTorch kernels.
|Run|Peak RAM MB|Pool MB|Top-1 %|Loss|Perplexity|
|---|---:|---:|---:|---:|---:|
|repeat-cpu|754.1|0.0|24.1838|2.665608|14.3767|
|stream-cpu|623.6|0.0|24.1838|2.665608|14.3767|
|exact-cpu|455.3|0.0|24.1838|2.665608|14.3767|
|lowram-cpu|337.0|0.0|24.1936|2.666894|14.3952|
|lm-torch|1089.8|0.0|24.2214|2.665984|14.3821|
|repeat-vay-0|1071.5|746.6|24.2250|2.666270|14.3862|
|stream-gpu|1076.1|620.8|24.1900|2.666069|14.3833|
|compact-gpu|1076.2|524.3|24.2026|2.666292|14.3865|
|lowram-gpu|1076.1|356.5|24.2143|2.667421|14.4028|
|repeat-torch-0|1230.5|580.9|24.2179|2.665293|14.3722|
