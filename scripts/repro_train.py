from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time

from drshym.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/medical.yaml", help="Hydra/YAML config")
    ap.add_argument("--task", default="seg", choices=["seg", "det"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out_dir", default="outputs/repro_train")
    args = ap.parse_args()

    set_seed(args.seed)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_info.json").write_text(
        json.dumps({"time": time.asctime(), "args": vars(args)}, indent=2)
    )

    # Delegate to your existing Hydra entrypoint
    cmd = ["python", "-m", "drshym.train", f"task={args.task}"]
    # If your train expects config overrides, add them here (kept generic)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
