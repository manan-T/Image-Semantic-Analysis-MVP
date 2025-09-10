# scripts/validate_records.py
import json
import sys
from pathlib import Path

from drshym.ingest.schema import DrShymRecord

DOMAINS = ["medical", "satellite", "industrial"]


def main():
    ok = True
    for dom in DOMAINS:
        path = Path(f"data/processed/{dom}/records.jsonl")
        if not path.exists():
            print(f"[WARN] {dom}: missing data/processed/{dom}/records.jsonl")
            ok = False
            continue

        count = 0
        with path.open() as f:
            for line in f:
                DrShymRecord(**json.loads(line))  # raises if invalid
                count += 1

        status = "OK" if count >= 20 else "FAIL"
        print(f"[{status}] {dom}: {count} records (need >= 20)")
        if count < 20:
            ok = False

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
