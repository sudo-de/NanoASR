# NanoASR plan

Where NanoASR is going, and why. Everything here is a research target unless the README says it is done.

## Three sizes

| | NanoASR Micro | NanoASR Lite | NanoASR Global |
|---|---|---|---|
| Parameters | about 5 million | about 50 million | about 200 million |
| Weights | 1-bit, first and last layers INT8 | same | same |
| Model size | under 1 MB | under 10 MB | under 40 MB |
| Languages | 1 per pack | 3 to 10 | 100+ |
| CPU threads | 1 | 1 | 1 or 2 |
| Offline, no GPU | Yes | Yes | Yes |

Micro is the main product and keeps the project limits: under 5 MB of model and under 10 MiB of memory. Its engine already exists: the current design has 5.09 million parameters, and its 1-bit file is 0.80 MB. No 1-bit model has been trained yet, so its accuracy is unknown.

Lite and Global go over those limits on purpose. They come later and only if Micro works.

## Size of 1-bit weights

Raw weight storage, without scales, biases and the INT8 layers:

| Parameters | 1-bit size |
|---|---|
| 5 million | 625 KB |
| 10 million | 1.25 MB |
| 25 million | 3.125 MB |
| 50 million | 6.25 MB |
| 100 million | 12.5 MB |
| 200 million | 25 MB |
| 1 billion | 125 MB |

1-bit weights usually cost accuracy. Each model will be trained in INT4 first, then in 1-bit, and the README will show both results.

## Words

NanoASR writes one letter at a time, so it can already spell words it has never heard. Word pieces (subwords) come next. They make the output shorter, which helps speed and usually accuracy:

| Language | Word | Pieces |
|---|---|---|
| English | development | develop + ment |
| Hindi | भारतीय | भारत + ीय |
| Bengali | বাংলাদেশ | বাংলা + দেশ |

Keep the number of pieces small. With CTC the last layer grows with it: 32,000 pieces at 512 channels would take about 16 MB in INT8, more than the whole Micro model. The target is about 256 to 1,000 pieces per language. The engine accepts up to 512 tokens today.

The tokenizer will be NanoASR's own code, not a third-party library.

## How it fits together

    microphone
      -> voice gate (skips silence)
      -> features (160 numbers per 40 ms)
      -> shared speech encoder (1-bit, streaming)
      -> language pack: output layer and tokens
      -> CTC decoder
      -> UTF-8 text

- Load only the packs the user needs, to save memory.
- Today a pack holds a whole model. Later the encoder will be shared and a pack will hold only its output layer and tokens.
- Mixed speech (English, Hindi and Bengali in one sentence): one pack with all three scripts. This is simpler than a separate language detector, which picks one language at a time.
- A language detector may still help when there are 100+ packs to choose from.

## Research questions

The engine is ready. The open questions are about accuracy. Each answer will be reported with its data, hardware and compiler settings, including misses.

| Question | Target | How it is measured |
|---|---|---|
| 1. Can a model under 5 MB write English sentences? | Fewer than 30 wrong words in 100 on LibriSpeech test-clean, no language model | Word error rate on unseen speakers |
| 2. How much accuracy does 1-bit cost? | Within 5 points of INT4, under 1.5 MB | Same test set, INT4 against 1-bit |
| 3. Does the design work for other languages? | Hindi and Bengali packs, each under 5 MB | Character error rate on public test sets |
| 4. Do word pieces beat letters? | Fewer errors with 256 to 1,000 pieces of our own | Same model size, pieces against letters |
| 5. Does it stay small on real devices? | Faster than real time on a low-cost phone and in a browser, under 10 MiB | CPU time and peak memory |

## Limits to be honest about

- 100+ languages in under 1 MB with good accuracy is not realistic. A shared encoder with downloadable packs is.
- Accuracy depends on training data and model size, not only on the design.
- Training needs GPUs, even though recognition runs on one CPU thread.
- Comparisons with Google, Apple or Telegram will use the same test clips for every system and will state model sizes.

See the roadmap in the [README](../README.md#roadmap).
