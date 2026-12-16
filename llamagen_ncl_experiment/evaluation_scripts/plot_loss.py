#!/usr/bin/env python3
"""Plot LlamaGen training loss from one or more log files.

Log files from a resumed run are joined in the order you give them. Steps that
appear twice (a resume repeats part of an epoch) use the value from the later file.

Usage:
  # one run, split over two logs (original run + resume)
  python plot_loss.py logs/train.log logs/train_resume.log -o baseline_loss.png

  # compare runs: --run NAME FILE [FILE ...], repeat for each run
  python plot_loss.py --run baseline logs/train.log logs/train_resume.log \
                      --run NCL logs/ncl_train_*.log -o loss_comparison.png

Options:
  --smooth 0.9          EMA smoothing for the solid line (0 = off)
  --steps-per-epoch 295 adds an epoch axis on top (9,469 images / batch 32)
Also writes one CSV per run (step, loss) next to the PNG, for your report.
"""
import argparse
import math
import re
import statistics
import sys
from pathlib import Path

# LlamaGen (DiT-style) log line:
#   (step=0000100) Train Loss: 8.1234, Train Steps/Sec: 2.10
PRIMARY = re.compile(r"step=(\d+)\).*?Loss:\s*([-+0-9.eE]+|nan|inf)"
                     r"(?:.*?Steps/Sec:\s*([0-9.]+))?", re.IGNORECASE)
FALLBACK = re.compile(r"step\D{0,3}(\d+).*?loss\D{0,3}([-+0-9.eE]+|nan|inf)", re.IGNORECASE)


def parse_logs(files):
    losses, speeds = {}, []
    for f in files:
        n = 0
        with open(f, errors="replace") as fh:
            for line in fh:
                m = PRIMARY.search(line) or FALLBACK.search(line)
                if not m:
                    continue
                try:
                    step, loss = int(m.group(1)), float(m.group(2))
                except ValueError:
                    continue
                losses[step] = loss          # later files overwrite repeated steps
                if m.re is PRIMARY and m.group(3):
                    speeds.append(float(m.group(3)))
                n += 1
        print(f"  {f}: {n} loss lines")
    steps = sorted(losses)
    return steps, [losses[s] for s in steps], speeds


def ema(values, weight):
    out, last = [], None
    for v in values:
        if not math.isfinite(v):
            out.append(float("nan"))
            continue
        last = v if last is None else weight * last + (1 - weight) * v
        out.append(last)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="log files for a single run")
    ap.add_argument("--run", nargs="+", action="append", metavar=("NAME", "FILE"),
                    help="NAME followed by its log files; repeat to compare runs")
    ap.add_argument("-o", "--out", default="loss_curve.png")
    ap.add_argument("--smooth", type=float, default=0.9)
    ap.add_argument("--steps-per-epoch", type=float, default=None)
    ap.add_argument("--title", default="LlamaGen-B training loss (Imagenette)")
    args = ap.parse_args()

    runs = []
    if args.run:
        for r in args.run:
            if len(r) < 2:
                sys.exit(f"--run {r[0]}: give at least one log file after the name")
            runs.append((r[0], r[1:]))
    if args.files:
        runs.append(("train", args.files))
    if not runs:
        ap.error("give log files, or use --run NAME FILE ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2a6fdb", "#e4572e", "#29a36a", "#8e44ad", "#f2a541"]

    for i, (name, files) in enumerate(runs):
        print(f"{name}:")
        steps, losses, speeds = parse_logs(files)
        if not steps:
            print(f"  WARNING: no loss values found for {name}; check the log format")
            continue
        finite = [l for l in losses if math.isfinite(l)]
        bad = len(losses) - len(finite)
        print(f"  steps {steps[0]}..{steps[-1]} ({len(steps)} points)")
        if finite:
            print(f"  loss first {finite[0]:.4f}  last {finite[-1]:.4f}  min {min(finite):.4f}")
        if bad:
            print(f"  WARNING: {bad} nan/inf values")
        if speeds:
            print(f"  median speed {statistics.median(speeds):.2f} steps/sec")

        csv = out.with_name(f"{out.stem}_{name}.csv")
        csv.write_text("step,loss\n" + "".join(f"{s},{l}\n" for s, l in zip(steps, losses)))
        print(f"  wrote {csv}")

        c = colors[i % len(colors)]
        if args.smooth > 0:
            ax.plot(steps, losses, color=c, alpha=0.25, linewidth=0.8)
            ax.plot(steps, ema(losses, args.smooth), color=c, linewidth=2, label=name)
        else:
            ax.plot(steps, losses, color=c, linewidth=1.5, label=name)

    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(args.title)
    ax.grid(alpha=0.3)
    if len(runs) > 1:
        ax.legend()
    if args.steps_per_epoch:
        spe = args.steps_per_epoch
        top = ax.secondary_xaxis("top", functions=(lambda s: s / spe, lambda e: e * spe))
        top.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
