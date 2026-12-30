"""Batch evaluator tests. All audio and transcripts are fabricated, so no accuracy is implied."""
import contextlib, io, json, os, random, struct, sys, tempfile, unittest, wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"python"))
import batch_evaluate as be
import evaluate

EXE = os.getenv("NANOASR_BIN", str(be.DEFAULT_EXE))
# The stub engine answers according to the first sample of the clip.
ANSWERS = ["yes", "no", "go", "stop", "", "gno"]
STUB = f"""#!{sys.executable}
import sys
pcm = sys.stdin.buffer.read()
print({ANSWERS!r}[int.from_bytes(pcm[:2], 'little')])
"""

def wav(path, samples, channels=1, rate=16000, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels); w.setframerate(rate); w.setsampwidth(width)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))

class Batch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.stub = self.dir/"stub"
        self.stub.write_text(STUB)
        self.stub.chmod(0o755)
        self.out = self.dir/"pred.jsonl"

    def manifest(self, name, rows):
        path = self.dir/name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def clips(self, pairs):
        """pairs holds (reference, stub answer index)."""
        rows = []
        for i, (text, answer) in enumerate(pairs):
            wav(self.dir/f"{i}.wav", [answer] + [0]*999)
            rows.append({"id": f"c{i}", "speaker": f"test{i % 2}", "audio": f"{i}.wav", "text": text})
        return rows

    def run_main(self, rows, train=("train0",), exe=None, model="unused", extra=()):
        test = self.manifest("test.jsonl", rows)
        args = [str(model), str(test), str(self.out), *extra]
        if train is None:
            args.append("--skip-speaker-check")
        else:
            args += ["--train", str(self.manifest("train.jsonl", [{"speaker": s} for s in train]))]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, NANOASR_BIN=str(exe or self.stub)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = be.main(args)
        return code, out.getvalue(), err.getvalue()

    def rejected(self, rows, message, **kwargs):
        code, _, err = self.run_main(rows, **kwargs)
        self.assertEqual(code, 1)
        self.assertIn(message, err)
        self.assertFalse(self.out.exists())

    def test_report_and_predictions(self):
        code, out, err = self.run_main(self.clips(
            [("Yes", 0), ("yes", 1), ("no", 5), ("go", 2), ("stop", 4), ("stop", 3)]))
        self.assertEqual((code, err), (0, ""))
        self.assertIn("clips 6, speakers 2, speaker overlap none", out)
        self.assertIn("accuracy 3/6 (50.00%)", out)
        table = [line.split() for line in out.splitlines()]
        self.assertIn(["yes", "1", "1", "0", "0", "0", "0"], table)
        self.assertIn(["no", "0", "0", "0", "0", "0", "1"], table)
        self.assertIn(["go", "0", "0", "1", "0", "0", "0"], table)
        self.assertIn(["stop", "0", "0", "0", "1", "1", "0"], table)
        # The manifest doubles as the evaluate.py reference.
        result = evaluate.score(evaluate.load(self.dir/"test.jsonl"), evaluate.load(self.out))
        self.assertEqual((result["clips"], result["word_errors"]), (6, 3))

    def test_speaker_overlap(self):
        rows = self.clips([("yes", 0), ("no", 1)])
        self.rejected(rows, "both train and test manifests: test1", train=("a", " TEST1 "))
        code, out, _ = self.run_main(rows, train=None)
        self.assertEqual(code, 0)
        self.assertIn("NOT CHECKED", out)

    def test_bad_audio(self):
        for kwargs in ({"channels": 2}, {"rate": 8000}, {"width": 1}):
            rows = self.clips([("yes", 0)])
            wav(self.dir/"0.wav", [0]*1000, **kwargs)
            with self.subTest(kwargs):
                self.rejected(rows, "need mono 16000 Hz 16-bit")
        wav(self.dir/"0.wav", [])
        self.rejected(rows, "empty or truncated")
        wav(self.dir/"0.wav", [0]*1000)
        data = (self.dir/"0.wav").read_bytes()
        (self.dir/"0.wav").write_bytes(data[:-100])
        self.rejected(rows, "empty or truncated")
        (self.dir/"0.wav").write_bytes(b"not audio")
        self.rejected(rows, "not a readable PCM WAV")
        (self.dir/"0.wav").unlink()
        self.rejected(rows, "No such file")

    def test_bad_manifest(self):
        rows = self.clips([("yes", 0), ("no", 1)])
        self.rejected([], "empty manifest")
        self.rejected([rows[0], rows[0]], "duplicate id")
        self.rejected([{**rows[0], "text": "maybe"}], "not one of the commands")
        for field in ("id", "speaker", "audio", "text"):
            with self.subTest(field):
                self.rejected([{k: v for k, v in rows[0].items() if k != field}], f"'{field}' must be")
        self.rejected([{**rows[0], "speaker": 7}], "'speaker' must be")

    def test_keeps_existing_predictions(self):
        self.out.write_text("keep")
        code, _, err = self.run_main(self.clips([("yes", 0)]))
        self.assertEqual((code, self.out.read_text()), (1, "keep"))
        self.assertIn("already exists", err)

    def test_engine_failure(self):
        self.rejected(self.clips([("yes", 0)]), "wrong model format", exe=EXE, model=ROOT/"Cargo.toml")

    def test_real_engine_treats_clips_as_new_utterances(self):
        rng = random.Random(3)
        noise = [rng.randint(-6000, 6000) for _ in range(16000)]
        loud = [rng.randint(-20000, 20000) for _ in range(16000)]
        rows = []
        for i, samples in enumerate((noise, loud, noise)):
            wav(self.dir/f"{i}.wav", samples)
            rows.append({"id": str(i), "speaker": "fake", "audio": f"{i}.wav", "text": "yes"})
        code, _, err = self.run_main(rows, exe=EXE, model=ROOT/"models"/"demo.bin")
        self.assertEqual((code, err), (0, ""))
        predictions = evaluate.load(self.out)
        self.assertEqual(predictions["0"], predictions["2"])
        pcm = struct.pack("<16000h", *noise)
        self.assertEqual(predictions["0"], be.transcribe(EXE, ROOT/"models"/"demo.bin", pcm))
        self.assertTrue(predictions["0"])

if __name__ == "__main__":
    unittest.main()
