# NanoASR

**Speech recognition for the smallest devices.**

Speech recognition should not need the cloud, a GPU or gigabytes of memory. NanoASR is built from scratch to run offline on one CPU thread, and your voice never leaves your device.

- **Tiny:** under 5 MB of model and 10 MiB of memory
- **Private:** no internet, no account, no server
- **Independent:** its own Rust engine with no third-party libraries, and its own model trained from zero
- **Open:** the engine and training code are here to read and use

## Where it is today

This is the first step. NanoASR recognizes **35 single English words**, such as "yes", "stop" and "seven". On speakers it has not heard before, it gets about 7 in 10 right.

| | Result |
|---|---|
| All 35 words | 72.7% correct |
| yes, no, go, stop | 81.7% correct |
| Model size | 2.67 MB |
| Peak memory | about 4 MB |

Accuracy is from the Google Speech Commands v0.02 test list. Memory was measured on one computer, an Apple M2. [Full results](docs/results/2026-12-30-apple-m2.md)

## Current limits

- It cannot write down sentences yet.
- It only knows English words from its list. Other words give wrong text.
- The engine can read other languages and 1-bit models, but none has been trained yet.
- It still makes many mistakes, so do not use it to control anything important.
- It has not been tested on phones.

## Try it

The 35-word model is not public. This repository includes only a small demo model, which was trained on four computer-generated words and works poorly on real voices. You can [train your own 35-word model](docs/GUIDE.md#build-and-test) from public data.

You need Rust, and FFmpeg to convert audio. Replace clip.wav with your own recording of one word.

    git clone https://github.com/sudo-de/NanoASR
    cd NanoASR
    cargo build --release
    ffmpeg -loglevel error -i clip.wav -ac 1 -ar 16000 -f s16le - | ./target/release/nanoasr models/demo.bin

## Design

| Part | Choice | Status |
|---|---|---|
| Runtime | Rust, no third-party libraries | Done |
| Training | Python: NumPy, and PyTorch for sentences | Done |
| Weight precision | 1-bit, INT4 or INT8 | Done in the engine and training. No trained 1-bit model yet |
| Tokenizer | Letters now. Word pieces later, about 256 to 1,000 per language, with its own code | Letters done |
| Speech encoder | Streaming network, binary-aware training | Done. Binary-aware training not yet tried on real speech |
| Decoder | CTC, greedy | Done |
| CPU acceleration | AVX2, ARM NEON with dotprod, WebAssembly SIMD | Done |
| Language support | Language packs: a folder with model.bin and tokens.txt | Done in the engine. Only English models so far |
| Text encoding | Unicode UTF-8 | Done |

## Roadmap

| Step | Goal | Status |
|---|---|---|
| 1. Engine | Rust, 1-bit, INT4 and INT8, language packs, one CPU thread | Done |
| 2. Single words | 35 English words | Done, 72.7% correct |
| 3. English sentences | First model that writes full sentences, then 1-bit if accuracy holds | Next |
| 4. Better sentences | Fewer than 30 wrong words in 100 on LibriSpeech test-clean | Planned |
| 5. Hindi and Bengali | One language pack each | Planned |
| 6. Mixed speech | English, Hindi and Bengali in the same sentence | Planned |
| 7. Indian languages | All 22 scheduled languages | Planned |
| 8. Phones | Android and iOS app library, tested on real devices | Planned |
| 9. Benchmarks | Open ASR Leaderboard, and the same test clips against Google, Apple and Telegram | Planned |
| 10. Global languages | 100+ languages | Later |

NanoASR Micro keeps the same limits at every step: under 5 MB of model, under 10 MiB of memory, offline. Larger versions are research targets in the [plan](docs/PLAN.md). The aim is the best accuracy for the size, not the top of the leaderboard.

## More

- [Plan](docs/PLAN.md): sizes, languages and design goals
- [Guide](docs/GUIDE.md): build, test, train and evaluate
- [Model card](docs/MODEL_CARD.md): the 35-word model
- [Engine](docs/ENGINE.md): how it works, the model formats and language packs

Code license: [Apache-2.0](LICENSE). Training data: Speech Commands v0.02 by Pete Warden, Google, CC BY 4.0. The sentence trainer uses LibriSpeech by Vassil Panayotov and others, CC BY 4.0.
