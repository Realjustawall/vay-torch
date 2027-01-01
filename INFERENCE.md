# Local language models

VayRetorch supports the byte transformer trained here directly from an NPZ checkpoint. Use a separate VLM file for CPU inference. The original checkpoint is needed to resume training. The GGUF route continues to use an external llama.cpp server. All examples use trusted local inputs.

## Train and resume

Use Python 3.10 with NumPy and psutil. CUDA examples require a matching PyTorch installation. CPU is the default if the device argument is omitted. The following commands reproduce the three-epoch experiment with Tiny Shakespeare from [the language guide](LANGUAGE.md).

    python train_text.py input.txt first.npz --device aten:cuda:0 --epochs 1 --batch 32 --compact
    python train_text.py input.txt third.npz --device aten:cuda:0 --resume-from first.npz --epochs 2 --batch 32

Each epoch uses all complete 64-byte windows from the first 90% of the corpus, shuffled by epoch. The last batch can be shorter. The last 10% is held out. With --resume-from the output must be new. Use --resume for in-place continuation. The checkpoint fixes optimizer precision and batch size. --epochs counts additional passes worth of updates from the saved cursor. --steps instead requests a number of additional batches. The default save interval is end of run. Use --save-every 100 for periodic saves.

The 29,859,840 parameter run used seed 711, AdamW with compact moments, and 1,003,840 training targets per epoch. Each evaluation used 111,488 held-out targets. The same split was evaluated repeatedly. GPU scatter operations can introduce run-to-run variation.

|Epoch|Steps|Next-byte top-1|Test loss|Perplexity|Training seconds including save|
|---|---:|---:|---:|---:|---:|
|1|491|40.77%|2.0011|7.397|70.53|
|3|1473|50.68%|1.6615|5.267|134.17 for epochs 2 and 3|

This run measures text completion on one corpus. Greedy output still repeats phrases. No instruction tuning or question answering evaluation was performed.

## Export and run

    python retorch.py third.npz --export-vlm third.vlm
    python retorch.py third.npz --export-vlm small.vlm --int8
    python retorch.py third.vlm --interactive --temperature 0.8 --top-k 16 --seed 711
    python retorch.py small.vlm --prompt "ROMEO:" --tokens 64 --out sample.json
    python evaluate_text.py small.vlm input.txt
    python bench_text_session.py third.npz third.vlm

PowerShell supports -ExportVlm, -Int8, -Temperature, -TopK, -Seed and -Interactive. Enter /exit to close a session. The model stays resident between prompts. Each prompt starts a fresh sequence. The token budget counts bytes. UTF-8 decoding replaces malformed sequences. Temperature zero selects greedy decoding. A fixed seed restarts the sampling sequence for each prompt.

VLM1 stores FP32 weights in layout order after a 64-byte header. VLQ1 retains both embeddings in FP32 and stores each projection as FP32 output-channel scales followed by signed 8-bit weights. Quantized projections expand one matrix at a time. Both formats omit optimizer state. File lengths and structural fields are checked. There is no embedded integrity checksum. Use files from trusted sources. Keep mapped files immutable and close sessions before moving them.

The session benchmark runs each input in a separate process. Open time excludes interpreter startup and imports. First byte includes model open. File pages may be cached by the operating system. Compare identical precision only for the output hash check. Use evaluate_text.py separately for lossy formats.

## Resource planning and measured tradeoffs

Set --width, --layers and --length when starting a model. The width must be divisible by ten. Add --plan to calculate a lower bound without allocating the model. For example, --width 2000 --layers 21 --length 1024 --compact --plan reports 1,011,072,000 parameters and 8,092,770,304 bytes of weights, moments and mask. Activations, gradients, working buffers and runtime allocations require additional space. Billion-parameter training has not been verified.

Use --offload with --device aten:cuda:0 to store AdamW moments in system RAM. The optimizer transfers one parameter's moments at a time and writes them back after the update. This trades PCIe traffic and host memory for device capacity. A small CUDA test compared updates and resumed both storage precisions. The three-epoch run above used GPU-resident optimizer state.

The CPU measurements below use one fresh process per format, 111,488 held-out targets, four requested OpenBLAS threads and batch size eight. Other tasks ran on the machine. Treat the elapsed times as observations.

|Model|File MB|Peak RAM MB|Correct|Loss|Perplexity|Seconds|
|---|---:|---:|---:|---:|---:|---:|
|[VLM1](evidence/epoch3.json)|119.44|171.13|56,502|1.661474|5.2671|86.44|
|[VLQ1](evidence/epoch3-int8.json)|30.61|84.73|56,499|1.661355|5.2664|105.04|

The [session run](evidence/session-epoch3.json) produced identical 64-byte greedy output for NPZ and VLM1. VLM1 opened in 1.19 ms and reached its first generated byte in 57.94 ms including open. Peak process RAM during generation was 156.48 MB. These results do not establish a sub-millisecond cold start. Trained weights and datasets are local artifacts excluded from git.
