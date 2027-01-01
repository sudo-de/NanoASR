"""Run a manifest of WAV commands through nanoasr, one process per clip, and score them.

Each manifest line is {"id":"a1","speaker":"s1","audio":"clips/a1.wav","text":"yes"}.
Audio paths are relative to the manifest. Training rows need only speaker.
"""
import argparse, json, os, subprocess, sys, wave
from collections import Counter
from pathlib import Path

from evaluate import normalize, score

BLANK, OTHER = "<blank>", "<other>"
DEFAULT_EXE = Path(__file__).resolve().parents[1]/"target"/"release"/"nanoasr"

def read_rows(path, fields):
    rows = []
    with open(path, encoding="utf8") as f:
        for number, line in enumerate(f, 1):
            where = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where}: invalid JSON ({e})") from None
            if not isinstance(row, dict):
                raise ValueError(f"{where}: expected a JSON object")
            for field in fields:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{where}: '{field}' must be a non-empty string")
            rows.append((where, row))
    if not rows:
        raise ValueError(f"{path}: empty manifest")
    return rows

def speaker_key(row):
    return row["speaker"].strip().casefold()

def read_pcm(path):
    try:
        with wave.open(str(path), "rb") as w:
            found = (w.getnchannels(), w.getframerate(), w.getsampwidth())
            if found != (1, 16000, 2):
                raise ValueError(f"{path}: need mono 16000 Hz 16-bit PCM, found "
                                 f"{found[0]} channel(s) {found[1]} Hz {8*found[2]}-bit")
            frames = w.getnframes()
            pcm = w.readframes(frames)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"{path}: not a readable PCM WAV ({e})") from None
    if not frames or len(pcm) != 2*frames:
        raise ValueError(f"{path}: empty or truncated audio")
    return pcm

def load_test(path, commands):
    """Validate every row and clip before any inference runs."""
    clips, seen = [], set()
    for where, row in read_rows(path, ("id", "speaker", "audio", "text")):
        if row["id"] in seen:
            raise ValueError(f"{where}: duplicate id {row['id']!r}")
        seen.add(row["id"])
        if normalize(row["text"]) not in commands:
            raise ValueError(f"{where}: {row['text']!r} is not one of the commands {commands}")
        audio = Path(path).parent/row["audio"]
        read_pcm(audio)
        clips.append({**row, "path": audio})
    return clips

def check_speakers(test, train_path):
    train = {speaker_key(row) for _, row in read_rows(train_path, ("speaker",))}
    shared = sorted(train & {speaker_key(row) for row in test})
    if shared:
        raise ValueError(f"Speakers in both train and test manifests: {', '.join(shared)}")

def transcribe(exe, model, pcm, flags=()):
    p = subprocess.run([str(exe), str(model), *flags], input=pcm, capture_output=True)
    if p.returncode:
        raise ValueError(f"{exe} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout.decode("utf-8").rstrip("\n")

def confusion(refs, hyps, commands):
    counts = {command: Counter() for command in commands}
    for key, text in refs.items():
        guess = normalize(hyps[key])
        column = guess if guess in commands else OTHER if guess else BLANK
        counts[normalize(text)][column] += 1
    return counts

def report(refs, hyps, commands):
    counts = confusion(refs, hyps, commands)
    correct = sum(counts[c][c] for c in commands)
    lines = [f"exact command accuracy {correct}/{len(refs)} ({100*correct/len(refs):.2f}%)",
             "confusion matrix (rows: reference, columns: prediction)"]
    columns = [*commands, BLANK, OTHER]
    width = max(map(len, columns)) + 2
    lines.append(" "*width + "".join(c.rjust(width) for c in columns))
    for c in commands:
        lines.append(c.ljust(width) + "".join(str(counts[c][k]).rjust(width) for k in columns))
    lines.append(json.dumps(score(refs, hyps)))
    return "\n".join(lines)

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("manifest", type=Path, help="test manifest")
    p.add_argument("predictions", type=Path, help="new JSONL file for evaluate.py")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", type=Path, help="training manifest, to reject shared speakers")
    group.add_argument("--skip-speaker-check", action="store_true",
                       help="run without a training manifest; the report says so")
    p.add_argument("--commands", nargs="+", default=["yes", "no", "go", "stop"])
    p.add_argument("--gate", action="store_true", help="pass --gate to nanoasr")
    args = p.parse_args(argv)
    commands = list(dict.fromkeys(map(normalize, args.commands)))
    if "" in commands:
        p.error("commands must contain letters")
    try:
        if args.predictions.exists():
            raise ValueError(f"{args.predictions} already exists, choose a new file")
        clips = load_test(args.manifest, commands)
        if args.train:
            check_speakers(clips, args.train)
        exe = os.getenv("NANOASR_BIN", str(DEFAULT_EXE))
        flags = ["--gate"] if args.gate else []
        refs = {c["id"]: c["text"] for c in clips}
        hyps = {c["id"]: transcribe(exe, args.model, read_pcm(c["path"]), flags) for c in clips}
        with open(args.predictions, "x", encoding="utf8") as f:
            for key, text in hyps.items():
                f.write(json.dumps({"id": key, "text": text}) + "\n")
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"clips {len(clips)}, speakers {len(set(map(speaker_key, clips)))}, speaker overlap "
          + ("none" if args.train else "NOT CHECKED"))
    print(report(refs, hyps, commands))
    return 0

if __name__ == "__main__":
    sys.exit(main())
