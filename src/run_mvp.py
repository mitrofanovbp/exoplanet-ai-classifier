from __future__ import annotations
import argparse, os, subprocess, sys, glob


def run(cmd):
    print(">>", " ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(res.stdout);
        print(res.stderr);
        raise SystemExit(res.returncode)
    else:
        print(res.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="has_planet")
    ap.add_argument("--in_dir", default="data/raw")
    ap.add_argument("--merged", default="data/clean/merged.csv")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--group-by", default="", help="GroupKFold column, e.g., kepid")
    ap.add_argument("--candidate-as", default="0", help="'0'|'1'|'none'")
    ap.add_argument("--drop-candidates-entirely", action="store_true")
    args = ap.parse_args()

    run([sys.executable, "-m", "src.ingest", "--in_dir", args.in_dir, "--out_path", args.merged])

    # Train with safer defaults
    train_cmd = [
        sys.executable, "-m", "src.train",
        "--data", args.merged,
        "--target", args.target,
        "--outdir", args.outdir,
        "--candidate-as", args.candidate_as,
    ]
    if args.drop_candidates_entirely:
        train_cmd.append("--drop-candidates-entirely")
    if args.group_by:
        train_cmd += ["--group-by", args.group_by]

    run(train_cmd)

    # Evaluate helper (hist + class balance)
    probs = None
    cand = glob.glob(os.path.join(args.outdir, "probs_*.csv"))
    if cand: probs = cand[0]
    eval_cmd = [sys.executable, "-m", "src.evaluate", "--outdir", args.outdir, "--y_true",
                os.path.join(args.outdir, "y_true.csv")]
    if probs: eval_cmd += ["--probs", probs]
    run(eval_cmd)

    print("[run_mvp] Done. Artifacts in:", args.outdir)


if __name__ == "__main__":
    main()
