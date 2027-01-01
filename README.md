# VayTorch & VayRetorch • VAY Compute

Three CPU programs written in VAY. The [VAY compiler](https://github.com/Realjustawall/vay/tree/native/compute/VAY) translates Compute modules into C++ and runs MinGW-w64 at build time. The executables contain the linked runtime. No interpreter or external model server is required.

## Build on Windows x64

Use PowerShell with gcc and g++ from the same MinGW-w64 installation on PATH. Set $vay to the VAY directory inside the compiler checkout. Start with a new output directory.

```powershell
$vay = '../vay/VAY'
& "$vay/native/direct/build.ps1"
$bin = (New-Item -ItemType Directory bin).FullName
Copy-Item "$env:TEMP/vay.exe" $bin
foreach ($module in 'vaytorch','train-text','vayretorch') {
    & "$bin/vay.exe" compute "$module.vay" "$bin/$module.exe"
    if ($LASTEXITCODE) { throw $module }
}
& "$vay/native/direct/test-compute.ps1" "$bin/vay.exe"
```

## Byte language model

```powershell
./bin/vay.exe torch text corpus.txt new.vlm 240 3 32 2 1
./bin/vay.exe retorch new.vlm 'ROMEO:' 64
```

Arguments after the output path are width (multiple of ten), layer count, context length, update count and batch size. Two updates exercise the pipeline only. Use a new file for each run. The trainer reads raw bytes, uses the first 90% rounded down to whole blocks of ten, and prints mean next-byte cross-entropy per update. It uses ten causal heads, learned positions, pre-normalization, ReLU, explicit backward passes and AdamW with seed 711. The VLM1 export contains weights only. Supply an extra path to write a separate training checkpoint, followed by an optional input checkpoint to resume.

```powershell
./bin/vay.exe torch text corpus.txt part1.vlm 40 2 16 7 4 part1.state
./bin/vay.exe torch text corpus.txt part2.vlm 40 2 16 13 4 part2.state part1.state
```

The second call executes 13 additional updates. Keep the corpus bytes, width, layers, context and batch size unchanged. The checkpoint stores parameters, AdamW moments, cursor, step and a corpus checksum. It requires an extra contiguous buffer and is limited to 268,435,456 float slots including the header. Only use trusted local checkpoints. Prior NPZ checkpoints are incompatible. Use new paths for both outputs. If the checkpoint write fails, the weight export may already exist.

Inference accepts VLM1 float32 and VLQ1 signed int8 projections with per-column scales. It loads the model in memory and caches keys and values until the context slides. Greedy generation emits raw bytes. Prompt encoding follows the host narrow command line.

## Linear classifier

```powershell
./bin/vay.exe torch train train.bin classifier.vt 10 32 12 0.15
./bin/vay.exe torch predict test.bin classifier.vt labels.bin
```

Training arguments are class count, mini-batch size, epochs and SGD learning rate. Input starts with uint32 row and feature counts, followed by row-major float32 features and, for training only, uint32 zero-based labels. Prediction outputs one uint32 per row. All fields are little-endian.

## Migration status

This is a CPU subset. The [previous implementation](https://github.com/Realjustawall/vay-torch/tree/26ffa71) includes features still being migrated, including general tensor APIs, automatic differentiation, accelerator paths, legacy optimizer checkpoint import and mapped inference. Historical evidence files describe earlier implementations. They do not measure these programs.
