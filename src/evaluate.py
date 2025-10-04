from __future__ import annotations
import argparse, os, json
import pandas as pd
import matplotlib.pyplot as plt


def plot_hist(series: pd.Series, title: str, path: str):
    plt.figure();
    plt.hist(series.dropna(), bins=30)
    plt.title(title);
    plt.xlabel("Value");
    plt.ylabel("Count")
    plt.tight_layout();
    plt.savefig(path);
    plt.close()


def plot_bar_from_counts(counts: pd.Series, title: str, path: str):
    plt.figure();
    counts.plot(kind="bar")
    plt.title(title);
    plt.xlabel("Class");
    plt.ylabel("Count")
    plt.tight_layout();
    plt.savefig(path);
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="outputs/metrics.json")
    ap.add_argument("--probs", default=None)
    ap.add_argument("--y_true", default="outputs/y_true.csv")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if os.path.exists(args.metrics):
        with open(args.metrics) as f:
            metrics = json.load(f)
        with open(os.path.join(args.outdir, "metrics_readable.txt"), "w", encoding="utf-8") as f:
            for model, m in metrics.items():
                f.write(f"== {model} ==\n")
                for k, v in m.items():
                    f.write(f"{k}: {v}\n")
                f.write("\n")

    if args.probs and os.path.exists(args.probs):
        probs = pd.read_csv(args.probs).iloc[:, 0]
        plot_hist(probs, "Probability distribution (positive class)", os.path.join(args.outdir, "probs_hist.png"))

    if args.y_true and os.path.exists(args.y_true):
        y = pd.read_csv(args.y_true).iloc[:, 0]
        plot_bar_from_counts(y.value_counts(), "Class balance (test set)",
                             os.path.join(args.outdir, "class_balance.png"))


if __name__ == "__main__":
    main()
