import argparse
import json
from pathlib import Path

from tqdm import tqdm

from drshym.ingest import load_dicom, load_geotiff, load_industrial

# Extension sets
MED_EXTS = {".dcm", ".dicom"}
SAT_EXTS = {".tif", ".tiff"}
IND_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["medical", "satellite", "industrial"])
    p.add_argument("--input", required=True, help="Folder with raw files")
    p.add_argument("--out", required=True, help="Output folder for processed data")
    args = p.parse_args()

    inp = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records_path = out / "records.jsonl"
    with records_path.open("w") as f:
        for path in tqdm(sorted(inp.glob("**/*"))):
            if not path.is_file():
                continue
            try:
                suffix = path.suffix.lower()
                if args.domain == "medical" and suffix in MED_EXTS:
                    _, rec = load_dicom(str(path))
                elif args.domain == "satellite" and suffix in SAT_EXTS:
                    _, rec = load_geotiff(str(path))
                elif args.domain == "industrial" and suffix in IND_EXTS:
                    _, rec = load_industrial(str(path))
                else:
                    continue
                f.write(json.dumps(rec.model_dump()) + "\n")
            except Exception as e:  # keep ingest robust for batch runs
                tqdm.write(f"WARN: failed {path}: {e}")

    print(f"Wrote {records_path}")


if __name__ == "__main__":
    main()
