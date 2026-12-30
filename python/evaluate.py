"""Compare transcript JSONL files with the same reference."""
import argparse, json, unicodedata

def load(path):
    rows = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            key = row["id"]
            if key in rows or not isinstance(row["text"], str):
                raise ValueError(f"Invalid or duplicate row {key}")
            rows[key] = row["text"]
    if not rows:
        raise ValueError("Empty input")
    return rows

def normalize(s):
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in unicodedata.normalize("NFC", s.casefold())).split())

def distance(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = cur
    return prev[-1]

def score(ref, hyp):
    if ref.keys() != hyp.keys():
        raise ValueError(f"Mismatched IDs: {list(ref.keys() ^ hyp.keys())[:5]}")
    words = chars = we = ce = 0
    for k in ref:
        a, b = normalize(ref[k]), normalize(hyp[k])
        words += len(a.split())
        we += distance(a.split(), b.split())
        a, b = a.replace(" ", ""), b.replace(" ", "")
        chars += len(a)
        ce += distance(a, b)
    if not chars:
        raise ValueError("No reference speech")
    return {"WER_percent": round(100*we/words, 4), "CER_percent": round(100*ce/chars, 4),
            "clips": len(ref), "word_errors": we, "reference_words": words}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("predictions", nargs="+")
    args = parser.parse_args()
    ref = load(args.reference)
    for path in args.predictions:
        print(path, json.dumps(score(ref, load(path))))
