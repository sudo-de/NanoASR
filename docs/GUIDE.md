# NanoASR guide

Details for building, testing, training and evaluating. Run every command from the project root. Start with [README.md](../README.md) for what the project is and what it cannot do.

## Run without building on x86-64 Linux

    chmod +x bin/nanoasr-linux-x86_64
    ./bin/nanoasr-linux-x86_64 models/demo.bin < sample.s16le

Input is raw little-endian signed 16-bit mono audio at 16 kHz. The static binary needs only the model and PCM input. To generate a sample with FFmpeg and Flite, run the following command from the project root.

    ffmpeg -loglevel error -f lavfi -i flite=text=yes:voice=slt -ar 16000 -f s16le - | ./bin/nanoasr-linux-x86_64 models/demo.bin

One utterance per invocation. Transcripts go to stdout and diagnostics to stderr. Add --scalar to use the portable kernels instead of SIMD. The included static binary is the original v0.2 build: it reads INT8 models only and lacks the newer kernels, so build from source for INT4, 1-bit and language packs. Add --gate for a simple amplitude threshold with 240 ms hold. The gate avoids loading weights on all-silent input. Silence after speech retains the weights. Use --logits for raw little-endian float32 scores instead of text, one per token. In place of a model file you can pass a language pack folder. Text output is UTF-8. Only load trusted weights.

## Layout

- src: Rust engine. main.rs is the CLI, features.rs the audio front end, model.rs the network and kernels.rs the integer kernels.
- baseline: the C reference engine.
- python: training (single words and sentences), export and evaluation.
- bench: speed, memory and parity tools.
- tests: Python tests. Rust unit tests sit next to the code.
- models: the demo weights. Other files here are ignored by Git. bin: prebuilt Linux binary.
- docs: this guide, the engine notes, the model card, v0.1 notes and recorded results.

## Build and test

- cargo build --release --offline builds target/release/nanoasr with no third-party crates. The current code was tested with Rust 1.93.0. For a static build install the x86_64-unknown-linux-musl target and add --target x86_64-unknown-linux-musl.
- make demo builds Rust and tries one Flite command.
- make check runs Python and NumPy checks against Rust.
- make compare adds the C compiler, Linux /proc, FFmpeg with Flite and the C reference. For the shipped binary use NANOASR_BIN=./bin/nanoasr-linux-x86_64 python3 bench/compare.py after building C with make nano.
- make bench runs bench/bench.py, which reports CPU time and peak memory on macOS or Linux.
- WebAssembly: RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-wasip1 builds a WASI program. It has been run in Node only. Android and iOS targets pass cargo check, but there is no app library or device test yet.
- To train on Google Speech Commands: python3 python/train_commands.py DATASET OUTPUT --epochs 10. To fine-tune for INT4 or 1-bit, run it again with a new output folder and add --resume OUTPUT/model.npz and --bits 4 or --bits 1. --int4 is the same as --bits 4.
- To train sentences on LibriSpeech, use a GPU with PyTorch and soundfile installed:

      python3 python/train_sentences.py prepare OUT --train train-clean-100 --dev dev-clean --test test-clean
      python3 python/train_sentences.py train OUT --epochs 60 --hours 8

  Run the train command again to continue after a stop. Add --bits 1 to train for 1-bit weights instead of INT4. For another language, give prepare --tokens FILE: UTF-8, one character per line, the blank first. At the very end, add --test once to score the test speakers. The Rust engine cannot run this sentence model yet.
- Language packs: a folder with model.bin and tokens.txt, passed in place of a model file, for example ./target/release/nanoasr packs/bn < clip.s16le. Output is UTF-8. See ENGINE.md for the format.
- For training on your own clips run make rust first, then use the manifest example in docs/v0.1.md. The older build and benchmarking instructions there describe the C baseline only. Training consumes more RAM than inference.

## Evaluate recordings

python/batch_evaluate.py scores mono 16-bit 16 kHz WAV commands, offline and one clip at a time. It needs Python 3 but not NumPy. Put one record per line in test.jsonl, with audio paths relative to the manifest.

    {"id":"a1","speaker":"s1","audio":"clips/a1.wav","text":"yes"}

    python3 python/batch_evaluate.py models/demo.bin test.jsonl predictions.jsonl --train train.jsonl
    python3 python/evaluate.py test.jsonl predictions.jsonl

The first command prints exact command accuracy, a confusion matrix, WER and CER, and saves the raw transcripts. It checks every clip before running any, and stops if a speaker appears in both manifests, so rows in train.jsonl need a speaker field too. Without a training manifest pass --skip-speaker-check, and the report will say the overlap was not checked. Case and punctuation are ignored when scoring. Use --commands to replace the default yes, no, go and stop. An existing predictions file is never overwritten. Use only recordings whose speakers gave consent.

## Interpreting the results

The recorded v0.2 results are in docs/results. comparison.txt covers the default Linux Rust build. static.txt covers the included static executable. Each compares identical PCM input using C, Rust with automatic CPU dispatch and Rust with its portable kernel. Each timing is the median of five fresh processes after a warmup, on 60 seconds of repeated synthetic commands or gated silence. CPU time includes startup and loading. Peak RSS comes from Linux VmHWM. The tests exclude input synthesis and audio capture. These results do not establish phone battery consumption, general speech accuracy or real-world latency.

See [ENGINE.md](ENGINE.md) for how a prediction works and the model format.
