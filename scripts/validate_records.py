import json, sys
from pathlib import Path
from drshym.ingest.schema import DrShymRecord

okay = True
for dom in ["medical", "satellite", "industrial"]:
    p = Path(f"data/processed/{dom}/records.jsonl")
    if not p.exists():
        print(f"[WARN] {dom}: no records.jsonl")
        okay = False
        continue
    cnt = 0
    for line in p.open():
        DrShymRecord(**json.loads(line))  # raises if invalid
        cnt += 1
    print(f"[OK] {dom}: {cnt} records")
    if cnt < 20:
        print(f"[FAIL] {dom}: < 20") ; okay = False

sys.exit(0 if okay else 1)