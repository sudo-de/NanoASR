# NanoASR engineering guide

NanoASR is a single-threaded, offline speech recognition experiment. The main constraint is peak resident memory on CPU. Preserve accuracy while reducing CPU time. The four-word synthetic model is a test fixture and unsuitable for real dictation.

## Where to work

- src/main.rs contains the full Rust CLI, model reader, feature extraction, temporal state, dense kernels and greedy CTC decoder. No external crates are needed.
- nano.c is the v0.1 comparison baseline. Keep a reproducible copy if you change it.
- train.py trains in NumPy and exports quantized weights. It uses the Rust command's --features mode by default. NANOASR_BIN can select a different executable.
- demo.py trains from synthetic Flite commands and overwrites demo.bin. Use a separate directory when reproducing the original model.
- test.py checks CTC gradients, training loss and numerical export error. compare.py checks runtime parity and measures Linux CPU time and peak RSS. evaluate.py scores transcript JSONL files by ID.

## How a prediction works

1. Read 640 signed PCM samples, or 40 ms at 16 kHz. Pad a final short block. The optional amplitude gate skips quiet blocks and resets history. It may suppress quiet voices.
2. Slide a 400-sample Hann window by 160 samples four times. Each frame produces 40 log spectral energies. The resulting 160 numbers feed the first dense layer.
3. Project to 512 channels. At each of 19 residual layers, substitute 128 channels from the preceding time step and save the current channels for the next block. The residual adds one quarter of the tanh output.
4. Project to 29 scores. Greedy CTC selects the highest, ignores blank and collapses adjacent duplicates. A blank permits the same character to appear again.
5. Keep buffers bounded. The CLI flushes emitted characters immediately. The Rust runtime reads weights once at first activity and retains them until exit.

## Compatibility and validation

The NANO0001 format starts with eight magic bytes followed by 21 matrices, each with one little-endian float32 scale per output, one float32 bias per output and signed INT8 row-major weights. The widths are 160 to 512, then 19 layers of 512 to 512, then 512 to 29. The exported file is 5,159,664 bytes. Input activations are quantized to ±2047 and held in int16. Dot products accumulate in int32. The AVX2 helper assumes complete 16-element chunks. If you change dimensions, handle tails and update the exporter and tests together.

Run make check and make compare from the project root. To exercise the static build, use NANOASR_BIN=./nanoasr-linux-x86_64 python3 compare.py. Benchmark the same clips on the same hardware, include compiler settings and show both wins and regressions. Keep test speakers separate from training and tuning. Synthetic agreement measures compatibility only. Avoid claiming real-world WER or power savings without measurements.

## Suggested next task for an agent

Read README.md and AGENTS.md. Reproduce the current baseline first. Add a batch evaluator for a local manifest of real, consented WAV recordings with IDs, speaker IDs and transcripts. Validate sample format and reject speaker overlap between train and test manifests. Run each clip as a new utterance, report exact command accuracy and a confusion matrix, and save predictions for evaluate.py. Include tests with fabricated fixtures. Keep inference offline and single-threaded. If no real data is available, report only fixture results and list the missing inputs. Do not retrain, upload or publish anything as part of that evaluation.
