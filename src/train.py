from __future__ import annotations
import argparse, json, os, shutil
from typing import Dict, Any, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, classification_report,
    precision_recall_curve, roc_curve, auc, confusion_matrix
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

from .data_prep import prepare_training_frame


# ---------- helpers ----------

def save_plot_roc_pr(y_true, y_prob, outdir: str, name: str):
    os.makedirs(outdir, exist_ok=True)
    if y_prob is None:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"ROC curve ({name}), AUC={roc_auc:.3f}")
    plt.xlabel("FPR");
    plt.ylabel("TPR")
    plt.tight_layout();
    plt.savefig(os.path.join(outdir, f"roc_{name}.png"));
    plt.close()

    p, r, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(r, p)
    plt.figure()
    plt.plot(r, p)
    plt.title(f"PR curve ({name}), AUC={pr_auc:.3f}")
    plt.xlabel("Recall");
    plt.ylabel("Precision")
    plt.tight_layout();
    plt.savefig(os.path.join(outdir, f"pr_{name}.png"));
    plt.close()


def save_confusion(y_true, y_pred, outdir: str, name: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion matrix ({name})");
    plt.colorbar()
    plt.xlabel("Predicted");
    plt.ylabel("True")
    plt.tight_layout();
    plt.savefig(os.path.join(outdir, f"cm_{name}.png"));
    plt.close()


def tune_threshold_by_f1(y_true, y_prob) -> Tuple[float, float]:
    p, r, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2 * p * r / (p + r + 1e-12)
    idx = np.nanargmax(f1)
    # precision_recall_curve returns thresholds of length n-1
    thr_used = thr[idx - 1] if idx > 0 and (idx - 1) < len(thr) else 0.5
    return float(max(0.0, min(1.0, thr_used))), float(np.nanmax(f1))


def build_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    preproc = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler(with_mean=False))])
    rf = RandomForestClassifier(
        n_estimators=500, max_depth=None,
        random_state=random_state, n_jobs=-1,
        class_weight="balanced_subsample"
    )
    lr = LogisticRegression(max_iter=5000, n_jobs=-1, random_state=random_state, class_weight="balanced")
    return {
        "random_forest": Pipeline([("pre", preproc), ("clf", rf)]),
        "log_reg": Pipeline([("pre", preproc), ("clf", lr)]),
    }


def load_data(
        path: str, target: str,
        *, drop_meta: bool, candidate_as: Optional[int],
        drop_candidates_entirely: bool, extra_leaky: Optional[list[str]],
        coerce_numeric_first: bool
) -> pd.DataFrame:
    df = pd.read_csv(path)
    return prepare_training_frame(
        df, target=target, drop_meta=drop_meta,
        candidate_as=candidate_as,
        drop_candidates_entirely=drop_candidates_entirely,
        extra_leaky=extra_leaky,
        coerce_numeric_first=coerce_numeric_first
    )


# ---------- train/eval ----------

def train_and_evaluate(
        original_df: pd.DataFrame, target: str, outdir: str,
        *, n_splits: int, test_size: float, random_state: int,
        group_col: Optional[str] = None, do_threshold_tuning: bool = True,
        prep_summary: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    df = original_df
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    # Data stats
    data_stats = {
        "n_rows_total": int(len(df)),
        "n_features": int(X.shape[1]),
        "class_balance_total": {int(k): int(v) for k, v in y.value_counts().to_dict().items()}
    }

    # Save feature order for inference
    feature_cols = X.columns.tolist()
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f)
    with open(os.path.join(outdir, "training_config.json"), "w") as f:
        json.dump({"target": target}, f)

    # Split (optionally by group)
    if group_col and group_col in df.columns:
        groups = df[group_col]
        gkf = GroupKFold(n_splits=5)
        train_idx, test_idx = next(gkf.split(X, y, groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        split_used = f"GroupKFold by '{group_col}' (5 folds, first split used for test)"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        split_used = f"Stratified train/test split (test_size={test_size}, seed={random_state})"

    data_stats["class_balance_test"] = {int(k): int(v) for k, v in y_test.value_counts().to_dict().items()}

    models = build_pipelines(random_state=random_state)
    results = {}
    best_name, best_f1 = None, -1.0
    best_thr = 0.5

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # For summary report
    top_features = None

    for name, pipe in models.items():
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        pipe.fit(X_train, y_train)

        # Persist model
        joblib.dump(pipe, os.path.join(outdir, f"{name}.joblib"))

        y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

        thr = 0.5
        tuned_f1 = None
        if do_threshold_tuning and y_prob is not None:
            thr, tuned_f1 = tune_threshold_by_f1(y_train, pipe.predict_proba(X_train)[:, 1])

        y_pred = (y_prob >= thr).astype(int) if y_prob is not None else pipe.predict(X_test)

        if y_prob is not None:
            pd.Series(y_prob, name="proba").to_csv(os.path.join(outdir, f"probs_{name}.csv"), index=False)
            with open(os.path.join(outdir, f"threshold_{name}.txt"), "w") as f:
                f.write(str(thr))

        metrics = {
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred)),
        }
        if y_prob is not None:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))
            except Exception:
                pass
        if tuned_f1 is not None:
            metrics["tuned_f1_on_train"] = float(tuned_f1)
            metrics["used_threshold"] = float(thr)

        with open(os.path.join(outdir, f"classification_report_{name}.txt"), "w") as f:
            f.write(classification_report(y_test, y_pred, digits=4))
        save_confusion(y_test, y_pred, outdir, name)
        if y_prob is not None:
            save_plot_roc_pr(y_test, y_prob, outdir, name)

        # Feature importance for RF
        if name == "random_forest":
            try:
                importances = pipe.named_steps["clf"].feature_importances_
                imp = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
                imp.to_csv(os.path.join(outdir, "feature_importance_rf.csv"))
                top_features = imp.head(10).round(4).to_dict()
            except Exception:
                pass

        results[name] = metrics
        if metrics["f1"] > best_f1:
            best_f1, best_name, best_thr = metrics["f1"], name, thr

    # Save metrics & best model marker
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(outdir, "best_model.txt"), "w") as f:
        f.write(best_name or "random_forest")
    with open(os.path.join(outdir, "best_threshold.txt"), "w") as f:
        f.write(str(best_thr))

    shutil.copy(os.path.join(outdir, f"{best_name}.joblib"), os.path.join(outdir, "best_model.joblib"))
    pd.Series(y_test, name="y_true").to_csv(os.path.join(outdir, "y_true.csv"), index=False)

    # -------- Human-readable summary --------
    summary_path = os.path.join(outdir, "summary_report.txt")
    with open(summary_path, "w") as f:
        f.write("EXOPLANET IDENTIFICATION — TRAINING SUMMARY\n")
        f.write("===========================================\n\n")
        f.write(f"Best model: {best_name}\n")
        f.write(f"Decision threshold (prob >= thr => class 1): {best_thr:.3f}\n")
        f.write(f"Split strategy: {split_used}\n\n")

        f.write("Data stats:\n")
        f.write(f" - Rows total: {data_stats['n_rows_total']}\n")
        f.write(f" - Features used: {data_stats['n_features']}\n")
        f.write(f" - Class balance total (1/0): {data_stats['class_balance_total']}\n")
        f.write(f" - Class balance test (1/0): {data_stats['class_balance_test']}\n\n")

        f.write("Model selection criteria:\n")
        f.write(" - We trained multiple baselines and picked the model with the highest F1 on the held-out test set.\n")
        f.write(" - The probability threshold was tuned to maximize F1 on the training split.\n\n")

        if prep_summary:
            f.write("Preprocessing & rules:\n")
            for k, v in prep_summary.items():
                f.write(f" - {k}: {v}\n")
            f.write("\n")

        f.write("Metrics (per model):\n")
        for m, vals in results.items():
            f.write(f" * {m} -> {json.dumps(vals)}\n")
        f.write("\n")

        if top_features:
            f.write("Top features (RandomForest):\n")
            for k, v in top_features.items():
                f.write(f" - {k}: {v}\n")
            f.write("\n")

        f.write("Artifacts:\n")
        f.write(" - best_model.joblib, feature_columns.json, best_threshold.txt\n")
        f.write(" - metrics.json, classification_report_*.txt, roc_*.png, pr_*.png, cm_*.png\n")
        f.write("\nDONE.\n")

    return {"results": results, "best_model": best_name, "best_threshold": best_thr, "summary_report": summary_path}


# ---------- CLI ----------

def parse_args():
    ap = argparse.ArgumentParser(description="Universal exoplanet classifier training.")
    ap.add_argument("--data", default="data/clean/merged.csv")
    ap.add_argument("--target", default="has_planet")
    ap.add_argument("--outdir", default="outputs")

    # Prep options
    ap.add_argument("--drop-meta", action="store_true", default=True)
    ap.add_argument("--candidate-as", default="0", help="'0' | '1' | 'none'")
    ap.add_argument("--drop-candidates-entirely", action="store_true")
    ap.add_argument("--extra-leaky", default="", help="comma-separated list")
    ap.add_argument("--coerce-numeric-first", action="store_true", default=True)

    # Split/seed
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--group-by", default="", help="group column for GroupKFold (e.g., kepid)")

    # Tuning
    ap.add_argument("--no-threshold-tuning", action="store_true")

    return ap.parse_args()


def main():
    args = parse_args()
    cand_as = None if str(args.candidate_as).lower() in ("none", "null") else int(args.candidate_as)
    extra_leaky = [c.strip() for c in args.extra_leaky.split(",") if c.strip()] or None

    prep_summary = {
        "candidate handling": ("drop CANDIDATE" if args.drop_candidates_entirely
                               else f"map CANDIDATE to {cand_as if cand_as is not None else 'DROP'}"),
        "leakage removal": "drop koi_pdisposition, koi_score, koi_fpflag_* (and extra if provided)",
        "coerce numeric": str(args.coerce_numeric_first),
        "drop meta columns": str(args.drop_meta),
        "group split": args.group_by or "none",
    }

    df = load_data(
        args.data, args.target,
        drop_meta=args.drop_meta, candidate_as=cand_as,
        drop_candidates_entirely=args.drop_candidates_entirely,
        extra_leaky=extra_leaky, coerce_numeric_first=args.coerce_numeric_first
    )
    out = train_and_evaluate(
        df, args.target, args.outdir,
        n_splits=args.n_splits, test_size=args.test_size, random_state=args.seed,
        group_col=(args.group_by or None),
        do_threshold_tuning=(not args.no_threshold_tuning),
        prep_summary=prep_summary
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
