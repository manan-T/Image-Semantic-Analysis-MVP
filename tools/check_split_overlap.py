import json
import sys
from pathlib import Path


def img_of(rec):
    # prefer dotted provenance.path if present
    cur = rec
    for k in "provenance.path".split("."):
        if not isinstance(cur, dict) or k not in cur:
            cur = None
            break
        cur = cur[k]
    return cur or rec.get("image_path")


def load_set(p):
    s = set()
    with open(p) as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            img = img_of(r)
            if img:
                s.add(Path(img).resolve().as_posix())
    return s


a, b = sys.argv[1], sys.argv[2]
A = load_set(a)
B = load_set(b)
over = A & B
print(f"train={len(A)} val={len(B)} overlap={len(over)}")
if over:
    print("examples:")
    for i, p in enumerate(list(over)[:5], 1):
        print(f"  {i}. {p}")
