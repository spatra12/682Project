"""
plot_results.py
---------------
STEP 6: collect everything in runs/ and produce the figures + table for the final report.

Outputs (in --out_dir, default runs/report):
    fig_training_curves.png   training / validation loss of every run
    fig_exposure_gap.png      step-wise exposure gap (ratio and, for token models, KL ratio)
    fig_fid_vs_latency.png    quality / speed trade-off
    results_table.md / .csv   one row per experiment

Example:
    python plot_results.py --runs_dir runs --cfg_scale 1.0
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def smooth(v, k=5):
    out = []
    for i in range(len(v)):
        w = v[max(0, i - k + 1): i + 1]
        out.append(sum(w) / len(w))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out_dir", default="runs/report")
    p.add_argument("--cfg_scale", type=float, default=1.0)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    runs = {}
    for d in sorted(glob.glob(f"{args.runs_dir}/*/")):
        name = os.path.basename(os.path.normpath(d))
        log = load_json(f"{d}/log.json")
        if log is None:
            continue
        runs[name] = dict(log=log, metrics=load_json(f"{d}/metrics_cfg{args.cfg_scale}.json"),
                          gap=load_json(f"{d}/exposure_gap.json"))
    if not runs:
        print("no runs with log.json found")
        return
    print("runs found:", ", ".join(runs))

    # ---------------- 1) training curves ----------------
    fam = {"token": [n for n, r in runs.items() if r["log"]["args"]["model"] == "token"],
           "nextx": [n for n, r in runs.items() if r["log"]["args"]["model"] == "nextx"]}
    titles = {"token": "Discrete next-token models (cross-entropy)",
              "nextx": "Next-X models (flow-matching / MSE loss)"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, key in zip(axes, ["token", "nextx"]):
        for n in fam[key]:
            tr = runs[n]["log"]["train"]
            if tr:
                (line,) = ax.plot([s for s, _ in tr], smooth([l for _, l in tr]), label=f"{n} (train)")
            va = runs[n]["log"]["val"]
            if va:
                ax.plot([s for s, _ in va], [l for _, l in va], "--", marker="o", ms=3,
                        color=line.get_color() if tr else None, label=f"{n} (val)")
        ax.set_title(titles[key]); ax.set_xlabel("training step"); ax.set_ylabel("loss")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("Losses are only comparable within one family (CE vs. regression-type loss)")
    fig.tight_layout(); fig.savefig(f"{args.out_dir}/fig_training_curves.png", dpi=160); plt.close(fig)

    # ---------------- 2) exposure gap ----------------
    gap_runs = {n: r["gap"] for n, r in runs.items() if r["gap"]}
    if gap_runs:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for n, g in gap_runs.items():
            axes[0].plot(g["position"], smooth(g["ratio"], 3), label=f"{n} (slope {g['ratio_slope']:.2f})")
            if "kl_ratio" in g:
                axes[1].plot(g["position"], smooth(g["kl_ratio"], 3), label=n)
        axes[0].axhline(1.0, color="gray", lw=0.8, ls=":")
        axes[0].set_title("Feature gap ratio  ||F(free)-F(tf)||^2 / reference")
        axes[1].set_title("Token models: KL(tf || free) / reference KL")
        for ax in axes:
            ax.set_xlabel("relative position in the sequence (i / length)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(f"{args.out_dir}/fig_exposure_gap.png", dpi=160); plt.close(fig)

    # ---------------- 3) table ----------------
    rows = []
    for n, r in runs.items():
        a, m, g = r["log"]["args"], r["metrics"] or {}, r["gap"] or {}
        rows.append(dict(
            run=n, model=a["model"], cell=a["cell_size"] if a["model"] == "nextx" else "-",
            head=a["head"] if a["model"] == "nextx" else "softmax", NCL="yes" if a["ncl"] else "no",
            params_M=round(r["log"]["params"] / 1e6, 1), ar_steps=r["log"]["seq_len"],
            final_val_loss=round(r["log"]["val"][-1][1], 4) if r["log"]["val"] else "",
            train_min=round(r["log"].get("train_time_sec", 0) / 60, 1),
            FID=round(m["FID"], 2) if "FID" in m else "", IS=round(m["IS"], 2) if "IS" in m else "",
            sec_per_image=round(m["sec_per_image"], 4) if "sec_per_image" in m else "",
            gap_ratio_mean=round(g["ratio_mean"], 3) if g else "", gap_slope=round(g["ratio_slope"], 3) if g else ""))
    keys = list(rows[0].keys())
    with open(f"{args.out_dir}/results_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    with open(f"{args.out_dir}/results_table.md", "w") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
    print(open(f"{args.out_dir}/results_table.md").read())

    # ---------------- 4) FID vs latency ----------------
    pts = [(r["sec_per_image"], r["FID"], r["run"]) for r in rows if r["FID"] != "" and r["sec_per_image"] != ""]
    if pts:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for x, y, n in pts:
            ax.scatter(x, y); ax.annotate(n, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("sampling time per image (s)"); ax.set_ylabel("FID (lower is better)")
        ax.set_title("Quality vs. inference cost"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{args.out_dir}/fig_fid_vs_latency.png", dpi=160); plt.close(fig)
    print(f"figures saved to {args.out_dir}")


if __name__ == "__main__":
    main()
