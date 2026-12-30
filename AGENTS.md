# NanoASR engineering guide

NanoASR is a single-threaded, offline speech recognition experiment. The main constraint is peak resident memory on CPU. Preserve accuracy while reducing CPU time. The four-word synthetic model is a test fixture and unsuitable for real dictation. The private models/nanoasr-en-words-int4.bin, which is not in the repository, recognizes 35 single words and is also unsuitable for dictation.

## Where to work

- src/main.rs is the Rust CLI, model reader and greedy CTC decoder. src/features.rs holds feature extraction, src/model.rs the weight layout and temporal state, and src/kernels.rs the integer kernels. No external crates are needed.
- baseline/nano.c is the v0.1 comparison baseline. Keep a reproducible copy if you change it.
- python/train.py trains in NumPy and exports quantized weights. It uses the Rust command's --features mode by default. NANOASR_BIN can select a different executable.
- python/demo.py trains from synthetic Flite commands and overwrites models/demo.bin. Use a separate copy of the project when reproducing the original model.
- tests/test_train.py checks CTC gradients, training loss and numerical export error. bench/compare.py checks runtime parity and measures Linux CPU time and peak RSS. python/evaluate.py scores transcript JSONL files by ID.
- python/batch_evaluate.py runs a WAV manifest through the Rust command, one process per clip, and reports command accuracy and a confusion matrix. tests/test_batch.py covers it with fabricated fixtures.
- python/train_commands.py trains on Google Speech Commands with NumPy mini-batches on one CPU thread and can export INT4. tests/test_commands.py checks it against train.py, the engine and finite differences.
- bench/bench.py compares CPU time and peak RSS of any engine commands on macOS or Linux.

## How a prediction works

1. Read 640 signed PCM samples, or 40 ms at 16 kHz. Pad a final short block. The optional amplitude gate skips quiet blocks and resets history. It may suppress quiet voices.
2. Slide a 400-sample Hann window by 160 samples four times. Each frame produces 40 log spectral energies. The resulting 160 numbers feed the first dense layer.
3. Project to 512 channels. At each of 19 residual layers, substitute 128 channels from the preceding time step and save the current channels for the next block. The residual adds one quarter of the tanh output.
4. Project to 29 scores. Greedy CTC selects the highest, ignores blank and collapses adjacent duplicates. A blank permits the same character to appear again.
5. Keep buffers bounded. The CLI flushes emitted characters immediately. The Rust runtime reads weights once at first activity and retains them until exit.

## Compatibility and validation

The NANO0001 format starts with eight magic bytes followed by 21 matrices, each with one little-endian float32 scale per output, one float32 bias per output and signed INT8 row-major weights. The widths are 160 to 512, then 19 layers of 512 to 512, then 512 to 29. The exported file is 5,159,664 bytes. Input activations are quantized to ±2047 and held in int16. Dot products accumulate in int32. NANO0002 is the same layout with INT4 weights in the 19 residual layers: two signed 4-bit values per byte, low nibble first, range -7 to 7. The first and last matrices stay INT8. That file is 2,669,296 bytes.

Kernels take a whole matrix. The portable loops are the reference and every SIMD kernel must match them exactly: AVX2 on x86-64, sdot on ARM with dotprod, and simd128 on WebAssembly when built with -C target-feature=+simd128. ARM without dotprod uses the portable loops, which the compiler vectorizes; a hand-written vmlal kernel measured slower on Apple M2. Kernels assume input widths that are multiples of 32. If you change dimensions, handle tails and update the exporter and tests together. The sdot kernel relies on inputs staying within ±2047. Logits differ slightly between platforms because of the system math library, not the kernels.

Run make check and make compare from the project root. On an Apple Silicon Mac, test AVX2 with ROSETTA_ADVERTISE_AVX=1 cargo test --release --target x86_64-apple-darwin and confirm the output says kernel avx2 (use -- --nocapture). To exercise the static build, use NANOASR_BIN=./bin/nanoasr-linux-x86_64 python3 bench/compare.py. Benchmark the same clips on the same hardware, include compiler settings and show both wins and regressions. Keep test speakers separate from training and tuning. Synthetic agreement measures compatibility only. Avoid claiming real-world WER or power savings without measurements.

## Suggested next task for an agent

Read README.md and AGENTS.md. Reproduce the current baseline first. Add a batch evaluator for a local manifest of real, consented WAV recordings with IDs, speaker IDs and transcripts. Validate sample format and reject speaker overlap between train and test manifests. Run each clip as a new utterance, report exact command accuracy and a confusion matrix, and save predictions for evaluate.py. Include tests with fabricated fixtures. Keep inference offline and single-threaded. If no real data is available, report only fixture results and list the missing inputs. Do not retrain, upload or publish anything as part of that evaluation.
