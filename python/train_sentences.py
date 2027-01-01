"""Train an English sentence model on LibriSpeech with PyTorch, on a GPU or CPU.

This file is self-contained so it can run in a cloud notebook. Two steps:

    python3 train_sentences.py prepare OUT --train DIR [DIR ...] --dev DIR [--test DIR]
    python3 train_sentences.py train OUT --epochs 60 --hours 8

DIR is an unpacked LibriSpeech subset. Training saves last.pt after every
epoch and continues from it when run again. Model choice uses dev clips only.
Add --test once, at the end, to score the best model on the test clips.

Features match the Rust engine: 160 numbers per 40 ms. The network looks at
most 26 blocks (1.04 s) ahead. Batch norm folds into the weights for export.

Other languages: give prepare --tokens FILE, a UTF-8 file with one character per
line and the CTC blank first. Transcripts are NFC-normalized and lowercased.
Training reads the tokens back from OUT. --bits 1 trains the pointwise layers
through 1-bit rounding (sign times mean magnitude) instead of INT4.
"""
import argparse, json, math, time, unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ALPHABET = list("_ abcdefghijklmnopqrstuvwxyz'")
SPEEDS = (0.9, 1.0, 1.1)
WIDTH, HIDDEN, BLOCKS, PAST, AHEAD = 384, 768, 13, 14, 2

# ---------- data ----------

def bands():
    n = np.arange(400)
    window = .5 - .5*np.cos(2*np.pi*n/399)
    angle = np.outer(n, 2*np.pi*700*(11**(np.arange(1, 41)/41) - 1)/16000)
    return (window[:, None]*np.cos(angle)).astype("f"), (window[:, None]*np.sin(angle)).astype("f")
COS, SIN = bands()

def features(pcm):
    """Engine features for float samples in +-1, stored as uint8: value = q/50 - 1."""
    blocks = -(-len(pcm)//640)
    x = np.zeros(240 + 640*blocks, "f")
    x[240:240 + len(pcm)] = pcm
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    power = (frames@COS)**2 + (frames@SIN)**2
    return np.rint(np.log1p(1000*power)*10).clip(0, 255).astype("u1").reshape(blocks, 160)

def utterances(root):
    rows = []
    for path in sorted(Path(root).rglob("*.trans.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            key, text = line.split(" ", 1)
            text = unicodedata.normalize("NFC", text).lower().strip()
            rows.append((key, str(path.parent/(key + ".flac")), text))
    if not rows:
        raise SystemExit(f"No LibriSpeech transcripts under {root}")
    return rows

def convert(job):
    import soundfile
    path, speed = job
    pcm, rate = soundfile.read(path, dtype="float32")
    if rate != 16000 or pcm.ndim != 1:
        raise ValueError(f"{path}: need mono 16 kHz")
    if speed != 1:
        pcm = np.interp(np.arange(0, len(pcm) - 1, speed), np.arange(len(pcm)), pcm).astype("f")
    return features(pcm)

def needed(text):
    """Fewest output steps CTC needs: one per letter, plus a blank inside doubles."""
    return len(text) + sum(a == b for a, b in zip(text, text[1:]))

def read_tokens(path):
    """UTF-8 tokens, one per line, taken exactly as written; the blank first."""
    tokens = [unicodedata.normalize("NFC", t) for t in Path(path).read_text(encoding="utf-8").split("\n")]
    if tokens[-1] == "":
        tokens.pop()
    if len(tokens) < 3 or len(set(tokens)) != len(tokens) or any(len(t) != 1 for t in tokens):
        raise SystemExit(f"{path}: need unique single characters, one per line, the blank first")
    return tokens

def prepare(args):
    global ALPHABET
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tokens:
        ALPHABET = read_tokens(args.tokens)
    (args.out/"tokens.txt").write_text("".join(t + "\n" for t in ALPHABET), encoding="utf-8")
    sets = {"train": args.train, "dev": args.dev, "test": args.test or []}
    speakers = {}
    for name, roots in sets.items():
        rows = [r for root in roots for r in utterances(root)]
        if args.limit and name == "train":
            rows = rows[::max(1, len(rows)//args.limit)][:args.limit]
        speakers[name] = {r[0].split("-")[0] for r in rows}
        if not rows:
            continue
        jobs = [(r, s) for r in rows for s in (SPEEDS if name == "train" else (1.0,))]
        index, at, skipped = [], 0, 0
        with open(args.out/f"{name}.u8", "wb") as out, ProcessPoolExecutor(args.workers) as pool:
            parts = pool.map(convert, [(r[1], s) for r, s in jobs], chunksize=16)
            for ((key, _, text), speed), part in zip(jobs, parts):
                if any(c not in ALPHABET[1:] for c in text):
                    raise ValueError(f"{key}: unexpected character in {text!r}")
                if name == "train" and needed(text) > len(part):
                    skipped += 1
                    continue
                out.write(part.tobytes())
                index.append([key, at, len(part), text])
                at += len(part)
        (args.out/f"{name}.json").write_text(json.dumps(index))
        print(f"{name}: {len(index)} clips, {at/25/3600:.2f} hours, {len(speakers[name])} speakers, "
              f"{skipped} skipped as too fast", flush=True)
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if speakers[a] & speakers[b]:
            raise SystemExit(f"Speakers shared by {a} and {b}: {sorted(speakers[a] & speakers[b])[:5]}")

def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

# ---------- model and training ----------

def train(args):
    global ALPHABET
    import torch
    from torch import nn
    import torch.nn.functional as F

    save = args.save or args.out
    save.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if (args.out/"tokens.txt").exists():
        ALPHABET = read_tokens(args.out/"tokens.txt")
    label = "INT4" if args.bits == 4 else "1-bit"

    def rounded(w):
        """Round each output row as the engine will, passing the gradient straight through.
        INT4: 15 levels. 1-bit: the sign times the mean magnitude."""
        w32 = w.float()
        if args.bits == 1:
            q = torch.where(w32 >= 0, 1., -1.)*w32.detach().abs().mean(1, keepdim=True)
        else:
            scale = w32.detach().abs().amax(1, keepdim=True).clamp_min(1e-8)/7
            q = (w32/scale).round()*scale
        return w + (q.to(w.dtype) - w).detach()

    class Point(nn.Linear):
        rounding = False
        def forward(self, x):
            return F.linear(x, rounded(self.weight) if self.rounding else self.weight, self.bias)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.time = nn.Conv1d(WIDTH, WIDTH, PAST + 1 + AHEAD, groups=WIDTH, bias=False)
            self.norm = nn.BatchNorm1d(WIDTH)
            self.up, self.down = Point(WIDTH, HIDDEN), Point(HIDDEN, WIDTH)
            self.drop = nn.Dropout(args.dropout)
            nn.init.zeros_(self.down.weight)
            nn.init.zeros_(self.down.bias)
        def forward(self, x):
            y = self.norm(self.time(F.pad(x.transpose(1, 2), (PAST, AHEAD)))).transpose(1, 2)
            return x + self.drop(self.down(self.drop(F.relu(self.up(y)))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(160, WIDTH)
            self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
            self.norm = nn.BatchNorm1d(WIDTH)
            self.last = nn.Linear(WIDTH, len(ALPHABET))
        def forward(self, x):
            x = self.first(x)
            for block in self.blocks:
                x = block(x)
            return self.last(self.norm(x.transpose(1, 2)).transpose(1, 2))

    def load(name):
        index = json.loads((args.out/f"{name}.json").read_text())
        return index, np.memmap(args.out/f"{name}.u8", "u1", "r").reshape(-1, 160)

    def batches(index, frames, shuffle):
        """Group clips of similar length so little padding is needed."""
        length = np.array([r[2] for r in index])
        order = np.argsort(length*(rng.uniform(.95, 1.05, len(index)) if shuffle else 1), kind="stable")
        groups, group = [], []
        for i in order:
            if group and (len(group) + 1)*max(length[i], max(length[k] for k in group)) > frames:
                groups.append(group)
                group = []
            group.append(i)
        groups.append(group)
        return [groups[i] for i in rng.permutation(len(groups))] if shuffle else groups

    def collate(index, data, group):
        length = [index[i][2] for i in group]
        x = np.zeros((len(group), max(length), 160), "u1")
        for row, i in zip(x, group):
            row[:index[i][2]] = data[index[i][1]:index[i][1] + index[i][2]]
        return torch.from_numpy(x).to(device, non_blocking=True).float()/50 - 1, torch.tensor(length)

    def mask(x):
        """SpecAugment: hide random bands and moments with silence."""
        x = x.view(len(x), -1, 40)
        t = torch.arange(x.shape[1], device=device)
        f = torch.arange(40, device=device)
        for _ in range(2):
            width, start = torch.rand(2, len(x), 1, device=device)
            width = width*7
            start = start*(40 - width)
            x = x.masked_fill(((f >= start) & (f < start + width))[:, None], -1.)
        for _ in range(max(1, x.shape[1]//200)):
            width, start = torch.rand(2, len(x), 1, device=device)
            width = width*min(30, .05*x.shape[1]*2)
            start = start*(x.shape[1] - width)
            x = x.masked_fill(((t >= start) & (t < start + width))[:, :, None], -1.)
        return x.reshape(len(x), -1, 160)

    def greedy(logits, length):
        best = logits.argmax(-1).cpu().numpy()
        return ["".join(ALPHABET[k] for i, k in enumerate(row[:n]) if k and (not i or row[i-1] != k))
                for row, n in zip(best, length)]

    def score(net, name, show=0):
        index, data = load(name)
        net.eval()
        wrong = words = letters = count = 0
        with torch.no_grad():
            for group in batches(index, args.frames, False):
                x, length = collate(index, data, group)
                for i, text in zip(group, greedy(net(x), length.tolist())):
                    ref = index[i][3]
                    wrong += distance(ref.split(), text.split())
                    words += len(ref.split())
                    letters += distance(ref, text)
                    count += len(ref)
                    if show:
                        print("  said :", ref[:90], "\n  wrote:", text[:90], flush=True)
                        show -= 1
        return 100*wrong/words, 100*letters/count

    net = Net().to(device)
    if args.test:
        net.load_state_dict(torch.load(save/"best.pt", map_location=device)["net"])
        for m in net.modules():
            if isinstance(m, Point):
                m.rounding = True
        print(f"test WER %.2f%% CER %.2f%% with {label} rounding" % score(net, "test", show=3))
        return

    index, data = load("train")
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": .01}, {"params": rest, "weight_decay": 0}],
                                  lr=args.lr, betas=(.9, .98))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    epoch, best = 0, float("inf")
    if (save/"last.pt").exists():
        state = torch.load(save/"last.pt", map_location=device)
        if state["epochs"] != args.epochs or state.get("bits", 4) != args.bits:
            raise SystemExit(f"last.pt was planned for {state['epochs']} epochs and {state.get('bits', 4)} bits, "
                             "use the same --epochs and --bits")
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, best = state["epoch"], state["best"]
        rng = np.random.default_rng(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
    else:
        size = 8 + sum((p.numel()*args.bits//8 if isinstance(m, Point) else p.numel()) + 8*p.shape[0]
                       for m in net.modules() for p in m.parameters(recurse=False) if p.ndim > 1)
        print(f"{sum(p.numel() for p in net.parameters())/1e6:.2f} M parameters, "
              f"about {size/1e6:.2f} MB with {label}, device {device}", flush=True)
    # Rounding is switched on for the last fifth of training, or the last half for 1-bit.
    first_int4 = args.epochs - max(1, args.epochs//(2 if args.bits == 1 else 5))
    begun = time.time()
    longest = 0
    while epoch < args.epochs:
        start = time.time()
        if epoch >= first_int4:
            if not any(m.rounding for m in net.modules() if isinstance(m, Point)):
                best = float("inf") if epoch == first_int4 else best
            for m in net.modules():
                if isinstance(m, Point):
                    m.rounding = True
        net.train()
        groups = batches(index, args.frames, True)
        total = seen = 0
        for step, group in enumerate(groups):
            done = (epoch + step/len(groups))/args.epochs
            warm = min(1, (epoch*len(groups) + step + 1)/args.warmup)
            for g in optimizer.param_groups:
                g["lr"] = args.lr*warm*(.01 + .99*.5*(1 + math.cos(math.pi*done)))
            x, length = collate(index, data, group)
            texts = [index[i][3] for i in group]
            target = torch.tensor([ALPHABET.index(c) for t in texts for c in t])
            sizes = torch.tensor([len(t) for t in texts])
            with torch.amp.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                logits = net(mask(x))
            logp = logits.float().log_softmax(-1).transpose(0, 1)
            loss = F.ctc_loss(logp, target.to(device), length.to(device), sizes.to(device), reduction="sum",
                              zero_infinity=True)/int(sizes.sum())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())*int(sizes.sum())
            seen += int(sizes.sum())
        epoch += 1
        wer, cer = score(net, "dev", show=1)
        state = {"net": net.state_dict(), "epoch": epoch, "epochs": args.epochs, "bits": args.bits,
                 "best": min(best, wer)}
        if wer < best:
            best = wer
            torch.save(state, save/"best.pt")
        state |= {"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}
        torch.save(state, save/"last.tmp")
        (save/"last.tmp").replace(save/"last.pt")
        spent = time.time() - start
        longest = max(longest, spent)
        print(f"epoch {epoch}/{args.epochs} loss {total/seen:.3f} dev WER {wer:.2f}% CER {cer:.2f}% "
              f"{label + ' ' if epoch > first_int4 else ''}{spent:.0f}s", flush=True)
        if time.time() - begun + 1.5*longest > 3600*args.hours:
            print("Time limit reached. Run the same command again to continue.")
            break

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("prepare")
    a.add_argument("out", type=Path)
    a.add_argument("--train", type=Path, nargs="+", required=True)
    a.add_argument("--dev", type=Path, nargs="+", required=True)
    a.add_argument("--test", type=Path, nargs="+")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--limit", type=int, help="use this many training clips, for smoke tests")
    a.add_argument("--tokens", type=Path, help="UTF-8 token file for another language, blank first")
    a.set_defaults(run=prepare)
    a = sub.add_parser("train")
    a.add_argument("out", type=Path)
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--hours", type=float, default=8)
    a.add_argument("--lr", type=float, default=.002)
    a.add_argument("--warmup", type=int, default=1000, help="steps")
    a.add_argument("--frames", type=int, default=24000, help="40 ms blocks per batch, padding included")
    a.add_argument("--dropout", type=float, default=.1)
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--save", type=Path, help="folder for checkpoints, if not OUT")
    a.add_argument("--device")
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--bits", type=int, choices=(4, 1), default=4, help="pointwise weight bits")
    a.add_argument("--test", action="store_true", help="score best.pt on the test clips and stop")
    a.set_defaults(run=train)
    args = p.parse_args()
    args.run(args)
