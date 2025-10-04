from __future__ import annotations
import argparse, os, glob
import pandas as pd


def read_csvs(folder: str) -> list[pd.DataFrame]:
    paths = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in: {folder}")
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        df["__source__"] = os.path.basename(p)
        dfs.append(df)
    return dfs


def align_and_merge(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    # UNION of columns; align by name, missing -> NaN
    all_cols = sorted(set().union(*[df.columns for df in dfs]))
    aligned = [df.reindex(columns=all_cols) for df in dfs]
    merged = pd.concat(aligned, ignore_index=True)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/raw")
    ap.add_argument("--out_path", default="data/clean/merged.csv")
    args = ap.parse_args()
    dfs = read_csvs(args.in_dir)
    merged = align_and_merge(dfs)
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    merged.to_csv(args.out_path, index=False)
    print(f"[ingest] Merged shape: {merged.shape}, saved to {args.out_path}")


if __name__ == "__main__":
    main()
