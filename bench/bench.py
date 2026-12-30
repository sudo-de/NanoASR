"""Compare CPU time and peak resident memory of engine commands on identical audio.

Example: python3 bench/bench.py "./target/nano models/demo.bin" "./target/release/nanoasr models/demo.bin"
Runs commands in rotation on 60 s of seeded noise and prints medians.
CPU time includes startup and model loading.
"""
import argparse, os, platform, random, re, shlex, statistics, struct, subprocess, sys, tempfile

def measure(command, audio):
    audio.seek(0)
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(shlex.split(command), stdin=audio, stdout=subprocess.DEVNULL, stderr=err)
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        err.seek(0)
        text = err.read().decode(errors="replace")
    if p.returncode:
        raise SystemExit(f"{command} failed: {text}")
    # Linux ru_maxrss can include the parent before exec, so use VmHWM there.
    hwm = re.search(r"VmHWM:\s+(\d+)", text)
    kib = int(hwm[1]) if hwm else usage.ru_maxrss/(1024 if sys.platform == "darwin" else 1)
    return usage.ru_utime + usage.ru_stime, kib

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("commands", nargs="+")
    p.add_argument("--runs", type=int, default=9)
    p.add_argument("--seconds", type=int, default=60)
    args = p.parse_args()
    print(platform.platform(), platform.machine())
    rng = random.Random(1)
    n = args.seconds*16000
    with tempfile.TemporaryFile() as audio:
        audio.write(struct.pack(f"<{n}h", *(rng.randint(-6000, 6000) for _ in range(n))))
        audio.flush()
        runs = {c: [] for c in args.commands}
        for c in runs:
            measure(c, audio)
        order = list(runs)
        for _ in range(args.runs):
            for c in order:
                runs[c].append(measure(c, audio))
            order = order[1:] + order[:1]
    for c, values in runs.items():
        cpu, kib = zip(*values)
        print(f"{c}\n    CPU {statistics.median(cpu):.4f} s (range {min(cpu):.4f} to {max(cpu):.4f}), "
              f"peak RSS {statistics.median(kib):.0f} KiB")
