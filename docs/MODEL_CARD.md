---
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

# NanoASR: 35 English words

A 2.67 MB speech model, trained from zero, that recognizes 35 spoken English words offline on one CPU thread.

## Results

Tested on speakers who were not in the training data. The written word must match exactly.

| Test | Correct |
|---|---|
| All 35 words | 7997 of 11005 (72.67%) |
| yes, no, go, stop | 1338 of 1637 (81.73%) |

Test data: the official Speech Commands v0.02 test list.

Speed and memory on an Apple M2: 60 seconds of audio takes 0.248 s of CPU time and 4144 KiB of peak memory. This was measured with an earlier version of the same size. Other devices have not been measured.

## Words

backward, bed, bird, cat, dog, down, eight, five, follow, forward, four, go, happy, house, learn, left, marvin, nine, no, off, on, one, right, seven, sheila, six, stop, three, tree, two, up, visual, wow, yes, zero

## Limits

- It cannot write down sentences.
- Words outside the list give wrong text.
- follow, forward, backward and learn are right only 35% to 49% of the time.
- Accuracy for different accents, ages or noise levels was not measured.
- Do not use it to control anything important.

## Use

The model file is private. If you have access, put it in the models folder of the project:

    git clone https://github.com/sudo-de/NanoASR
    cd NanoASR
    cargo build --release
    ffmpeg -loglevel error -i clip.wav -ac 1 -ar 16000 -f s16le - | ./target/release/nanoasr models/nanoasr-en-words-int4.bin

Say one word per clip.

## How it was made

The network has about 5.09 million parameters: 512 channels and 19 layers that pass information forward in time. It writes one letter at a time. Most weights are stored in 4 bits (INT4). It was trained on 84,843 clips with changes in timing, volume and background noise.

## License

This model is private and has no public license yet. The Apache-2.0 license of the project covers the code, not this model.

## Credit

Trained on Speech Commands v0.02 by Pete Warden, Google, licensed CC BY 4.0.
