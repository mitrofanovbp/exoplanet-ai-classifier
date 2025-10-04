from __future__ import annotations
import argparse, os, json, joblib
import pandas as pd
from .data_prep import prepare_inference_frame

# Heuristic set of "nice-to-read" columns to show in the text report if present:
READABLE_KEYS = [
    "kepler_name", "kepoi_name", "kepid",
    "koi_period", "koi_prad", "koi_depth", "koi_model_snr",
    "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",
    "ra", "dec"
]


def pick_identifier(row: pd.Series) -> str:
    for k in ["kepler_name", "kepoi_name", "kepid"]:
        if k in row.index and pd.notna(row[k]):
            return str(row[k])
    return f"row_{int(row.name)}"


def render_row_block(row: pd.Series, proba: float, thr: float) -> str:
    label = "YES (likely exoplanet)" if proba >= thr else "NO (likely false/uncertain)"
    parts = [f"ID: {pick_identifier(row)}",
             f"Decision: {label}",
             f"Probability: {proba:.4f}",
             f"Threshold: {thr:.4f}"]
    # Add a few readable attributes if present
    for k in READABLE_KEYS:
        if k in row.index and pd.notna(row[k]):
            val = row[k]
            parts.append(f"{k}: {val}")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Inference on new CSV with saved pipeline.")
    ap.add_argument("--model", default="outputs/best_model.joblib")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/predictions.csv")
    ap.add_argument("--features", default="outputs/feature_columns.json")
    ap.add_argument("--threshold", default="outputs/best_threshold.txt")
    ap.add_argument("--extra-leaky", default="", help="comma-separated, optional")
    ap.add_argument("--drop-meta", action="store_true", default=True)
    ap.add_argument("--coerce-numeric-first", action="store_true", default=True)
    # Text report controls
    ap.add_argument("--readable-out", default="outputs/predictions_readable.txt")
    ap.add_argument("--max-rows-in-report", type=int, default=1000, help="limit report size")
    args = ap.parse_args()

    model = joblib.load(args.model)
    raw = pd.read_csv(args.data)

    extra_leaky = [c.strip() for c in args.extra_leaky.split(",") if c.strip()] or None
    X_new = prepare_inference_frame(
        raw,
        drop_meta=args.drop_meta,
        extra_leaky=extra_leaky,
        coerce_numeric_first=args.coerce_numeric_first,
    )

    # Align to training features
    with open(args.features) as f:
        feats = json.load(f)
    X_new = X_new.reindex(columns=feats)

    # Predict
    proba = model.predict_proba(X_new)[:, 1] if hasattr(model, "predict_proba") else None
    thr = 0.5
    if os.path.exists(args.threshold):
        try:
            thr = float(open(args.threshold).read().strip())
        except Exception:
            pass
    pred = (proba >= thr).astype(int) if proba is not None else model.predict(X_new)

    # Save CSV
    out = raw.copy()
    out["prediction"] = pred
    if proba is not None:
        out["proba"] = proba
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)

    # Human-readable TXT
    os.makedirs(os.path.dirname(args.readable_out), exist_ok=True)
    with open(args.readable_out, "w") as f:
        f.write("EXOPLANET IDENTIFICATION — PREDICTION SUMMARY\n")
        f.write("=============================================\n\n")
        f.write("Decision rule: if predicted probability >= threshold → class 1 (likely exoplanet); else class 0.\n")
        f.write(f"Model file: {args.model}\n")
        f.write(f"Threshold used: {thr:.4f}\n")
        f.write(f"Features count: {len(feats)} (identical order as in training)\n")
        if extra_leaky:
            f.write(f"Extra columns dropped as leakage: {extra_leaky}\n")
        f.write("\n")

        limit = min(args.max_rows_in_report, len(out))
        f.write(f"Listing first {limit} objects (out of {len(out)}):\n\n")
        for i in range(limit):
            row = raw.iloc[i]
            p = float(proba[i]) if proba is not None else float("nan")
            f.write(render_row_block(row, p, thr))
            f.write("\n" + "-" * 60 + "\n")

        f.write("\nDONE.\n")

    print(f"[predict] Saved predictions to {args.out} and readable report to {args.readable_out} (threshold={thr})")


if __name__ == "__main__":
    main()
