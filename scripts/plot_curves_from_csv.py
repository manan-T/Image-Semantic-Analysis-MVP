# scripts/plot_curves_from_csv.py
# Usage (your current CSV):
#   python scripts/plot_curves_from_csv.py \
#       --csv eval_med_baseline/per_case_metrics.csv \
#       --out_dir eval_med_baseline
#
# If later you add columns for classification:
#   ... --label_col label --score_col score
#
import argparse
import json
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Optional: Only needed if label/score exist.
try:
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    SK_METRICS_AVAILABLE = True
except Exception:
    SK_METRICS_AVAILABLE = False


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return float("nan")


def summarize(series):
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "count": 0}
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=0)),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "count": int(vals.shape[0]),
    }


def plot_line(xs, ys, title, xlabel, ylabel, out_path):
    plt.figure()
    plt.plot(xs, ys, marker="o", linewidth=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_hist(data, title, xlabel, out_path, bins=10):
    plt.figure()
    plt.hist(data, bins=bins)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def try_plot_roc_pr_calibration(df, label_col, score_col, out_dir, metrics_out):
    """Return True if ROC/PR/Calibration were created, else False."""
    if label_col not in df.columns or score_col not in df.columns:
        return False
    if not SK_METRICS_AVAILABLE:
        return False

    y = pd.to_numeric(df[label_col], errors="coerce").dropna()
    s = pd.to_numeric(df[score_col], errors="coerce")
    s = s.loc[y.index]
    if len(y) < 2 or y.nunique() < 2:
        return False

    # ROC
    fpr, tpr, _ = roc_curve(y, s)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curve.png"))
    plt.close()

    # PR
    prec, rec, _ = precision_recall_curve(y, s)
    pr_auc = auc(rec, prec)
    plt.figure()
    plt.plot(rec, prec, lw=2, label=f"AUC={pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curve.png"))
    plt.close()

    # Simple reliability (calibration) curve (binning)
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(s, bins) - 1
    acc_per_bin, conf_per_bin, counts = [], [], []
    total = float(len(y))
    ece = 0.0
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        acc = y[m].mean()
        conf = s[m].mean()
        acc_per_bin.append(acc)
        conf_per_bin.append(conf)
        counts.append(m.sum())
        ece += (m.sum() / total) * abs(acc - conf)

    plt.figure()
    plt.plot([0, 1], [0, 1], "--", lw=1)
    if len(conf_per_bin) > 0:
        plt.plot(conf_per_bin, acc_per_bin, marker="o", lw=2)
    plt.xlabel("Predicted confidence")
    plt.ylabel("Observed accuracy")
    plt.title(f"Calibration Curve (ECE≈{ece:.3f})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "calibration_curve.png"))
    plt.close()

    # Update metrics.json
    metrics_out.update(
        {
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "ece": float(ece),
            "label_col": label_col,
            "score_col": score_col,
        }
    )
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--label_col",
        default="label",
        help="(optional) ground-truth column for ROC/PR; if absent, we fall back to metric plots.",
    )
    ap.add_argument(
        "--score_col",
        default="score",
        help="(optional) confidence/prob column for ROC/PR; if absent, we fall back to metric plots.",
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)

    # --- Try full ROC/PR/Calibration path first (if label+score exist) ---
    metrics = {}
    made_curves = try_plot_roc_pr_calibration(
        df=df,
        label_col=args.label_col,
        score_col=args.score_col,
        out_dir=str(out_dir),
        metrics_out=metrics,
    )

    # --- If not possible, fall back to per-case metric visuals (Dice/IoU/Sensitivity) ---
    if not made_curves:
        # Identify available columns
        cols = df.columns.tolist()
        # common names
        dice_col = "dice" if "dice" in cols else None
        iou_col = "iou" if "iou" in cols else None
        sens_col = "sensitivity" if "sensitivity" in cols else None

        # Index (x-axis)
        if "idx" in cols:
            xs = df["idx"]
        else:
            xs = np.arange(len(df))

        # Plot available metrics
        if dice_col:
            plot_line(
                xs,
                df[dice_col],
                "Per-case Dice",
                "case idx",
                "Dice",
                str(out_dir / "case_dice.png"),
            )
            plot_hist(df[dice_col], "Dice Distribution", "Dice", str(out_dir / "hist_dice.png"))

        if iou_col:
            plot_line(
                xs, df[iou_col], "Per-case IoU", "case idx", "IoU", str(out_dir / "case_iou.png")
            )
            plot_hist(df[iou_col], "IoU Distribution", "IoU", str(out_dir / "hist_iou.png"))

        if sens_col:
            # Sensitivity is constant 1.0 in your sample, but we’ll still plot.
            plot_line(
                xs,
                df[sens_col],
                "Per-case Sensitivity",
                "case idx",
                "Sensitivity",
                str(out_dir / "case_sensitivity.png"),
            )
            plot_hist(
                df[sens_col],
                "Sensitivity Distribution",
                "Sensitivity",
                str(out_dir / "hist_sensitivity.png"),
            )

        # Summaries
        if dice_col:
            metrics["dice_summary"] = summarize(df[dice_col])
        if iou_col:
            metrics["iou_summary"] = summarize(df[iou_col])
        if sens_col:
            metrics["sensitivity_summary"] = summarize(df[sens_col])

    # Save metrics.json (merge if exists)
    metrics_json = out_dir / "metrics.json"
    if metrics_json.exists():
        try:
            cur = json.load(open(metrics_json))
            cur.update(metrics)
            metrics = cur
        except Exception:
            pass
    json.dump(metrics, open(metrics_json, "w"), indent=2)

    # Minimal HTML report you can open in the demo
    def img_tag(name):
        p = out_dir / name
        return (
            f'<img src="{name}" style="max-width:520px;margin:8px;border:1px solid #ddd;border-radius:8px" />'
            if p.exists()
            else ""
        )

    html = f"""
    <html><head><meta charset="utf-8"><title>DrShym Eval Report</title></head>
    <body style="font-family:system-ui,Segoe UI,Roboto,Helvetica,Arial,sans-serif;padding:20px;line-height:1.45">
      <h2 style="margin:0 0 6px">DrShym – Validation Report</h2>
      <div style="color:#666;margin-bottom:16px">Source: {args.csv}</div>

      <h3>Key Numbers</h3>
      <pre style="background:#f6f8fa;padding:12px;border-radius:8px">{json.dumps(metrics, indent=2)}</pre>

      <h3>Curves / Plots</h3>
      {img_tag("roc_curve.png")}
      {img_tag("pr_curve.png")}
      {img_tag("calibration_curve.png")}
      {img_tag("case_dice.png")}
      {img_tag("hist_dice.png")}
      {img_tag("case_iou.png")}
      {img_tag("hist_iou.png")}
      {img_tag("case_sensitivity.png")}
      {img_tag("hist_sensitivity.png")}
    </body></html>
    """
    (out_dir / "report.html").write_text(html, encoding="utf-8")
    print(f"Wrote: {out_dir/'metrics.json'} and {out_dir/'report.html'}")


if __name__ == "__main__":
    main()
