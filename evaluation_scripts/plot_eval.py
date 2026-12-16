#!/usr/bin/env python3
"""Plot per-position rollout curves written by eval_rollout.py.

    python plot_eval.py --results-dir results --prefix 64 --names baseline ncl -o rollout_k64.png

Three panels, one line per model:
  1. exposure gap (rollout NLL - teacher-forced NLL) at each position
  2. token mismatch rate (generated token != true token)
  3. codebook drift (cosine distance between generated and true codebook vectors)
Position = index in the 16x16 token grid (raster order). The dashed line marks the
end of the true prefix.
"""
import argparse
import csv
from pathlib import Path


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: [(int(r["position"]), float(r[k])) for r in rows if r[k] not in ("", None)]
    return {k: col(k) for k in ("exposure_gap", "mismatch", "codebook_dist")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--prefix", type=int, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("exposure_gap", "exposure gap (nats)\nrollout NLL - TF NLL"),
              ("mismatch", "token mismatch rate"),
              ("codebook_dist", "codebook drift\n(cosine distance)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 8), sharex=True)
    colors = ["#2a6fdb", "#e4572e", "#29a36a", "#8e44ad"]
    for i, name in enumerate(args.names):
        path = Path(args.results_dir) / f"{name}_k{args.prefix}_per_position.csv"
        if not path.exists():
            raise SystemExit(f"missing {path}: run eval_rollout.py with --name {name} and this prefix")
        data = read(path)
        for ax, (key, _) in zip(axes, panels):
            if data[key]:
                xs, ys = zip(*data[key])
                ax.plot(xs, ys, color=colors[i % len(colors)], label=name, linewidth=1.5)
    for ax, (_, label) in zip(axes, panels):
        ax.axvline(args.prefix, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    axes[0].set_title(f"Self-conditioned rollout after a true prefix of {args.prefix} tokens")
    axes[-1].set_xlabel("token position")
    fig.tight_layout()
    out = args.out or f"rollout_k{args.prefix}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
