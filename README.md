# NanoASR v0.2

Single-threaded CPU speech research prototype. Rust handles inference, Python trains, and C provides a baseline. This version changes the engine and reuses v0.1 weights. Only four synthetic commands were used for training (yes, no, go, stop). The model got 12 of 12 training clips and 2 of 8 other synthetic clips right. Expect unreliable output on ordinary speech. Never use it to trigger actions.

## Run without building on x86-64 Linux

    chmod +x nanoasr-linux-x86_64
    ./nanoasr-linux-x86_64 demo.bin < sample.s16le

Input is raw little-endian signed 16-bit mono audio at 16 kHz. The static binary needs only the model and PCM input. To generate a sample with FFmpeg and Flite, run the following command from the extracted directory.

    ffmpeg -loglevel error -f lavfi -i flite=text=yes:voice=slt -ar 16000 -f s16le - | ./nanoasr-linux-x86_64 demo.bin

One utterance per invocation. Transcripts go to stdout and diagnostics to stderr. Add --scalar to bypass the explicit AVX2 path. Add --gate for a simple amplitude threshold with 240 ms hold. The gate avoids loading weights on all-silent input. Silence after speech retains the weights. Use --logits for raw little-endian float32 scores instead of text. Only load trusted weights.

## Build and test

- cargo build --release --offline builds target/release/nanoasr with no third-party crates. Tested with Rust 1.85.1. For a static build install the x86_64-unknown-linux-musl target and add --target x86_64-unknown-linux-musl.
- make demo builds Rust and tries one Flite command.
- make check runs Python and NumPy checks against Rust.
- make compare adds the C compiler, Linux /proc, FFmpeg with Flite and the C reference. For the shipped binary use NANOASR_BIN=./nanoasr-linux-x86_64 python3 compare.py after building C with make nano.
- For training run make rust first, then use the manifest example in V01.md. The older build and benchmarking instructions there describe the C baseline only. Training consumes more RAM than inference.

## Interpreting the results

comparison.txt covers the default Linux Rust build. static.txt covers the included static executable. Each compares identical PCM input using C, Rust with automatic CPU dispatch and Rust with its portable kernel. Each timing is the median of five fresh processes after a warmup, on 60 seconds of repeated synthetic commands or gated silence. CPU time includes startup and loading. Peak RSS comes from Linux VmHWM. The tests exclude input synthesis and audio capture. These results do not establish phone battery consumption, general speech accuracy or real-world latency.

See AGENTS.md for a walkthrough, model format and suggested coding-agent task. CLAUDE.md points to the same guide.
