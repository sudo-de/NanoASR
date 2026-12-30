---
license: apache-2.0
language: en
pipeline_tag: automatic-speech-recognition
datasets:
- google/speech_commands
metrics:
- accuracy
tags:
- int4
- cpu
- rust
- keyword-spotting
---

# NanoASR

A 2.67 MB model that recognizes single spoken English words on one CPU thread. It runs offline with the NanoASR Rust engine and needs no third-party runtime packages. This is a research prototype.

**It is not a dictation model.** An earlier version scored 100% word error rate on LibriSpeech test-clean, and this one knows the same 35 words. Do not use its output to trigger actions.

## Words

backward, bed, bird, cat, dog, down, eight, five, follow, forward, four, go, happy, house, learn, left, marvin, nine, no, off, on, one, right, seven, sheila, six, stop, three, tree, two, up, visual, wow, yes, zero

## Results

Speech Commands v0.02 official test list, speakers not seen in training, exact transcript match.

| Test | Correct |
|---|---|
| All 35 words | 7997 of 11005 (72.67%) |
| yes, no, go, stop | 1338 of 1637 (81.73%) |

On an Apple M2, measured with earlier weights of the same size, 60 seconds of audio takes 0.248 s of CPU time with 4144 KiB peak resident memory. Other devices have not been measured.

## Use

    git clone https://github.com/sudo-de/NanoASR
    cargo build --release
    ./target/release/nanoasr nanoasr-en-words-int4.bin < clip.s16le

Input is raw mono signed 16-bit little-endian PCM at 16 kHz, one utterance per run.

## Model and training

About 5.09 million parameters: a 512-channel temporal-shift network with 19 residual layers and a greedy character CTC decoder. Residual weights are INT4 and the first and last matrices are INT8. Trained from random weights on 84,843 Speech Commands clips with random shifts, gain and recorded background noise.

## Limitations

- Words outside the list produce wrong or meaningless text.
- follow, forward, backward and learn are right 35% to 49% of the time.
- Accuracy by accent, age, gender or noise level was not measured.

## Attribution

Trained on Speech Commands v0.02 by Pete Warden, Google, licensed CC BY 4.0.
