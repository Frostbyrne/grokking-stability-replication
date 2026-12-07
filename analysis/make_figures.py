#!/usr/bin/env python3
"""Generate the report figures (docs/fig/*.png) and a key-numbers file
(analysis/key_numbers.json) directly from the raw per-run CSVs:

  results/repro/<config>/<seed>/metrics.csv   authors' code (long format: epoch index, input_type, metric, layer, value)
  indep/results/<condition>/seed<k>.csv       independent NumPy implementation (wide format, real epochs)

Usage:  python analysis/make_figures.py        (needs numpy + matplotlib only)

If upstream/paper_plots.ipynb is present, the authors' own plotted outputs for
Fig. 2 (train fraction 0.6 / 0.7) and Fig. 6 (MLP) are also extracted, unchanged,
to docs/fig/upstream/ for side-by-side comparison (MIT licence, (c) Lucas Prieto).
"""
import base64
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPRO = os.path.join(ROOT, "results", "repro")
INDEP = os.path.join(ROOT, "indep", "results")
OUT = os.path.join(ROOT, "docs", "fig")
SEEDS = ["42", "1", "2"]
CHANCE = 1 / 113

# Categorical slots (validated default palette, light mode); figures are drawn on a light surface.
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "violet": "#6250d6",
     "red": "#e34948", "gray": "#8a8984"}
DTYPE_COL = {"float16": C["blue"], "float32": C["orange"], "float64": C["aqua"]}
SEED_LS = {"42": "-", "1": "--", "2": ":", "0": "-", }
INK = "#0b0b0b"
INK2 = "#52514e"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#b8b7b2", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "legend.fontsize": 8.5,
})


# ----------------------------------------------------------------------------- loading
def load_repro(config, seed):
    """Return dict with 'epoch' array and series keyed by (input_type, metric[, layer])."""
    d = os.path.join(REPRO, config, seed)
    with open(os.path.join(d, "args.json")) as f:
        args = json.load(f)
    with open(os.path.join(d, "runinfo.json")) as f:
        info = json.load(f)
    lf = args["log_frequency"]
    ser = defaultdict(dict)
    wsq = defaultdict(float)
    with open(os.path.join(d, "metrics.csv")) as f:
        for r in csv.DictReader(f):
            i = int(r["epoch"])
            v = float(r["value"]) if r["value"] not in ("", "nan") else math.nan
            if r["metric_name"] == "weights_l2":
                ser[("w", r["layer"])][i] = v
                wsq[i] += v * v
            else:
                ser[(r["input_type"], r["metric_name"])][i] = v
    idx = sorted(ser[("test", "accuracy")])
    out = {"epoch": np.array(idx) * lf, "args": args, "info": info}
    for k, m in ser.items():
        out[k] = np.array([m.get(i, math.nan) for i in idx])
    out["wnorm"] = np.sqrt(np.array([wsq[i] for i in idx]))
    return out


def load_indep(cond, seed):
    p = os.path.join(INDEP, cond, f"seed{seed}.csv")
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else math.nan for r in rows]) for k in rows[0]}


def first_cross(x, y, thr):
    w = np.where(y > thr)[0]
    return int(x[w[0]]) if len(w) else None


# ----------------------------------------------------------------------------- helpers
def seed_lines(ax, config, metric, color, label, seeds=SEEDS, scale=1.0, lw=1.8, **kw):
    for j, s in enumerate(seeds):
        r = load_repro(config, s)
        y = r[metric] if metric != "wnorm" else r["wnorm"]
        ax.plot(r["epoch"], y * scale, color=color, ls=SEED_LS[s], lw=lw,
                label=label if j == 0 else None, **kw)


def seed_legend(ax, seeds=SEEDS, loc="lower right", prefix="seed "):
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=INK2, ls=SEED_LS[s], lw=1.5, label=f"{prefix}{s}") for s in seeds]
    leg = ax.legend(handles=h, loc=loc, fontsize=8)
    ax.add_artist(leg)


def kfmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: "0" if v == 0 else (f"{v/1000:g}k" if abs(v) >= 1000 else f"{v:g}")))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote docs/fig/" + name)


# ----------------------------------------------------------------------------- figures
def fig_c1():
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.5), sharex=True)
    for row, tf in enumerate(["0.4", "0.6", "0.7"]):
        a_acc, a_sc = axes[row]
        for dt, tag in [("float16", "ce16"), ("float32", "ce32"), ("float64", "ce64")]:
            cfg = f"fig2_tf{tf}_{tag}"
            seed_lines(a_acc, cfg, ("test", "accuracy"), DTYPE_COL[dt], f"{dt} loss", scale=100)
            seed_lines(a_sc, cfg, ("train", "softmax_collapse"), DTYPE_COL[dt], f"{dt} loss", scale=100)
        a_acc.axhline(100 * CHANCE, color=C["gray"], lw=1, ls="-.")
        a_acc.set_ylim(-2, 102)
        a_sc.set_ylim(-2, 102)
        eps = "1e-30" if tf == "0.4" else "1e-25"
        a_acc.set_title(f"train fraction {tf} (Adam eps {eps}): test accuracy")
        a_sc.set_title(f"train fraction {tf}: Softmax Collapse fraction")
        a_acc.set_ylabel("test accuracy (%)")
        a_sc.set_ylabel("train samples with SC (%)")
        if row == 0:
            a_acc.legend(loc="center right")
            seed_legend(a_sc, loc="center right")
    for a in axes[-1]:
        a.set_xlabel("epoch")
        kfmt(a)
    fig.suptitle("C1 / Fig. 2 - authors' code, add mod 113, lr 5e-4, 20k epochs, no regularization; "
                 "3 seeds (line style)", fontsize=11)
    fig.tight_layout()
    save(fig, "c1_fig2_precision.png")


def fig_c2():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    seed_lines(axes[0], "fig1_stablemax_ce64", ("test", "accuracy"), C["aqua"], "StableMax, float64 loss", scale=100)
    seed_lines(axes[0], "fig1_softmax_ce64", ("test", "accuracy"), C["orange"], "softmax, float64 loss", scale=100)
    axes[0].set_title("add mod 113 (Fig. 1, 80k epochs)")
    seed_lines(axes[1], "fig4_product_stablemax_ce64", ("test", "accuracy"), C["aqua"], "StableMax, float64 loss", scale=100)
    axes[1].set_title("product mod 113 (Fig. 4, 100k epochs)")
    seed_lines(axes[2], "fig4_parity_stablemax_ce64", ("test", "accuracy"), C["aqua"], "StableMax, float64 loss", scale=100)
    axes[2].set_title("sparse parity n=40, k=3 (Fig. 4, 100k)")
    axes[0].legend(loc="upper left")
    seed_legend(axes[2], loc="lower right")
    axes[0].set_ylabel("test accuracy (%)")
    for a in axes:
        a.set_xlabel("epoch")
        a.set_ylim(-2, 102)
        kfmt(a)
    fig.suptitle("C2 - StableMax without regularization (authors' code; logged every 5000 epochs)", fontsize=11)
    fig.tight_layout()
    save(fig, "c2_stablemax.png")


def fig_eps():
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    a, b, c, d = axes.ravel()
    seed_lines(a, "fig1_stablemax_ce64", ("test", "accuracy"), C["aqua"], "eps 1e-25 (upstream default)", scale=100)
    seed_lines(a, "robust_fig1_stablemax_ce64_eps1e-8", ("test", "accuracy"), C["violet"], "eps 1e-8 (PyTorch default)", scale=100)
    a.set_title("StableMax add mod 113 (Fig. 1 command): test accuracy")
    a.set_ylabel("test accuracy (%)")
    a.set_ylim(-2, 102)
    a.legend(loc="upper left")
    seed_legend(a, loc="center right")
    seed_lines(b, "fig1_stablemax_ce64", "wnorm", C["aqua"], "eps 1e-25")
    seed_lines(b, "robust_fig1_stablemax_ce64_eps1e-8", "wnorm", C["violet"], "eps 1e-8")
    b.set_yscale("log")
    b.set_title("StableMax: total weight L2 norm")
    b.set_ylabel("||theta||_2 (log)")
    b.legend(loc="lower right")
    for tag, col, lab in [("ce32", C["orange"], "float32"), ("ce64", C["aqua"], "float64")]:
        seed_lines(c, f"fig2_tf0.4_{tag}", ("train", "softmax_collapse"), col, f"{lab}, eps 1e-30", scale=100)
        seed_lines(c, f"robust_fig2_tf0.4_{tag}_eps1e-8", ("train", "softmax_collapse"), col,
                   f"{lab}, eps 1e-8", scale=100, alpha=0.45, lw=3.2)
        seed_lines(d, f"fig2_tf0.4_{tag}", ("test", "accuracy"), col, f"{lab}, eps 1e-30", scale=100)
        seed_lines(d, f"robust_fig2_tf0.4_{tag}_eps1e-8", ("test", "accuracy"), col,
                   f"{lab}, eps 1e-8", scale=100, alpha=0.45, lw=3.2)
    c.set_title("Fig. 2 (train fraction 0.4): SC fraction")
    c.set_ylabel("train samples with SC (%)")
    c.legend(loc="upper left")
    d.set_title("Fig. 2 (train fraction 0.4): test accuracy")
    d.axhline(100 * CHANCE, color=C["gray"], lw=1, ls="-.", label="chance (1/113)")
    d.set_ylabel("test accuracy (%)")
    d.set_ylim(0, 2)
    d.legend(loc="upper right", ncol=2)
    for x in axes.ravel():
        x.set_xlabel("epoch")
        kfmt(x)
    fig.suptitle("Robustness: Adam epsilon (authors' code, 3 seeds each; line style = seed)", fontsize=11)
    fig.tight_layout()
    save(fig, "eps_robustness.png")


def fig_c3():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    a, b, c = axes
    seed_lines(a, "fig1_orthograd", ("test", "accuracy"), C["blue"], "⊥Grad + AdamW, test", scale=100)
    seed_lines(a, "fig1_orthograd", ("train", "accuracy"), C["blue"], "train", scale=100, alpha=0.35, lw=1.2)
    a.set_title("MLP, Fig. 1 command (lr 0.01, 300 epochs)")
    for cfg, col, lab in [("fig6_mlp_orthograd", C["blue"], "⊥Grad + AdamW"),
                          ("fig6_mlp_orthograd_sgd_stablemax", C["aqua"], "⊥Grad + SGD + StableMax"),
                          ("fig6_mlp_baseline", C["orange"], "AdamW (no ⊥Grad)")]:
        seed_lines(b, cfg, ("test", "accuracy"), col, lab, scale=100)
    b.set_title("MLP, Fig. 6 commands (500 epochs): test")
    for cfg, col, lab in [("fig6_tf_orthograd", C["blue"], "⊥Grad + AdamW"),
                          ("fig6_tf_wd1.5", C["violet"], "AdamW, weight decay 1.5"),
                          ("fig6_tf_none", C["orange"], "AdamW, no regularization")]:
        seed_lines(c, cfg, ("test", "accuracy"), col, lab, scale=100)
    c.set_title("1-layer transformer, Fig. 6 (5000 epochs): test")
    a.set_ylabel("accuracy (%)")
    seed_legend(a, loc="lower right")
    for x in axes:
        x.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
        x.set_xlabel("epoch")
        x.set_ylim(-2, 102)
    kfmt(c)
    fig.suptitle("C3 - ⊥Grad vs baselines, no weight decay unless stated (authors' code, 3 seeds)", fontsize=11)
    fig.tight_layout()
    save(fig, "c3_orthograd.png")


def fig_overlay():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    a, b, c = axes
    # C3
    for s in SEEDS:
        r = load_repro("fig1_orthograd", s)
        a.plot(r["epoch"], 100 * r[("test", "accuracy")], color=C["blue"], ls=SEED_LS[s], lw=1.8,
               label="authors' code (torch), seeds 42/1/2" if s == "42" else None)
    for k in range(3):
        r = load_indep("c3_orthograd", k)
        a.plot(r["epoch"], 100 * r["test_acc"], color=C["red"], lw=1.4, alpha=0.9,
               marker="o", ms=2.5, label="NumPy re-implementation, seeds 0/1/2" if k == 0 else None)
        r = load_indep("c3_adam", k)
        a.plot(r["epoch"], 100 * r["test_acc"], color=C["gray"], lw=1.4,
               label="NumPy, plain Adam (no ⊥Grad)" if k == 0 else None)
    a.set_title("C3: ⊥Grad, lr 0.01, 300 epochs (test)")
    a.set_ylabel("test accuracy (%)")
    a.legend(loc="lower right", fontsize=7.5)
    # C1 at 0.7
    for dt, tag in [("float32", "ce32"), ("float64", "ce64")]:
        for s in SEEDS:
            r = load_repro(f"fig2_tf0.7_{tag}", s)
            m = r["epoch"] <= 5000
            b.plot(r["epoch"][m], 100 * r[("test", "accuracy")][m], color=DTYPE_COL[dt], ls=SEED_LS[s], lw=1.6,
                   alpha=0.55, label=f"authors' code, {dt}" if s == "42" else None)
        for k in range(2):
            r = load_indep(f"c1_tf07_{'f32' if dt == 'float32' else 'f64'}", k)
            b.plot(r["epoch"], 100 * r["test_acc"], color=DTYPE_COL[dt], lw=2.4, marker="o", ms=2.5,
                   mec=INK, mew=0.4, label=f"NumPy, {dt} (seeds 0,1)" if k == 0 else None)
    b.set_title("C1: train fraction 0.7, first 5k epochs (test)")
    b.legend(loc="upper left", fontsize=7.5)
    # C2 StableMax
    for s in SEEDS:
        r = load_repro("fig1_stablemax_ce64", s)
        m = r["epoch"] <= 30000
        c.plot(r["epoch"][m], 100 * r[("test", "accuracy")][m], color=C["aqua"], ls=SEED_LS[s], lw=1.8,
               label="authors' code, seeds 42/1/2" if s == "42" else None)
    r = load_indep("c2_stablemax", 0)
    c.plot(r["epoch"], 100 * r["test_acc"], color=C["red"], lw=1.8, label="NumPy, seed 0 (25k epochs only)")
    c.set_title("C2: StableMax add mod, first 30k epochs (test)")
    c.legend(loc="upper left", fontsize=7.5)
    for x in axes:
        x.set_xlabel("epoch")
        x.set_ylim(-2, 102)
        kfmt(x)
    fig.suptitle("Independent NumPy implementation vs. authors' code (different data splits and inits; "
                 "same hyperparameters)", fontsize=11)
    fig.tight_layout()
    save(fig, "numpy_vs_authors.png")


def fig_c4():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    a, b = axes
    runs = [("c3_adam", [0, 1, 2], C["orange"], "plain Adam, lr 0.01 (frac 0.4)"),
            ("c3_orthograd", [0, 1, 2], C["blue"], "⊥Grad + Adam, lr 0.01 (frac 0.4)"),
            ("c1_tf07_f32", [0, 1], C["violet"], "Adam lr 5e-4, float32 loss (frac 0.7)"),
            ("c1_tf07_f64", [0, 1], C["aqua"], "Adam lr 5e-4, float64 loss (frac 0.7)")]
    for cond, seeds, col, lab in runs:
        for j, k in enumerate(seeds):
            r = load_indep(cond, k)
            ep, cu, cg = r["epoch"][1:-1], r["cos_update_w3"][1:-1], r["cos_neggrad_w3"][1:-1]  # last row: no update applied
            a.plot(ep, cu, color=col, lw=1.6, ls=["-", "--", ":"][j], label=lab if j == 0 else None)
            b.plot(ep, cg, color=col, lw=1.6, ls=["-", "--", ":"][j], label=lab if j == 0 else None)
    r = load_indep("c2_stablemax", 0)
    for x, key in [(a, "cos_update_w3"), (b, "cos_neggrad_w3")]:
        x.plot(r["epoch"][1:-1], r[key][1:-1], color=C["red"], lw=1.6, label="StableMax, lr 0.01 (frac 0.4)")
        x.axhline(0, color=C["gray"], lw=0.8)
        x.set_xscale("symlog", linthresh=100)
        x.set_xlabel("epoch (linear to 100, log above)")
        x.set_ylim(-0.1, 1.0)
        x.set_xlim(0, 3e4)
    a.set_title("cos(applied update, W_out)")
    b.set_title("cos(-gradient, W_out)")
    a.set_ylabel("cosine similarity")
    a.legend(loc="lower left", fontsize=7.5)
    fig.suptitle("C4 - alignment with the naive-loss-minimization direction (scale the output layer); "
                 "NumPy implementation", fontsize=11)
    fig.tight_layout()
    save(fig, "c4_nlm_cosine.png")


def extract_upstream_plots():
    nbp = os.path.join(ROOT, "upstream", "paper_plots.ipynb")
    if not os.path.exists(nbp):
        print("upstream/paper_plots.ipynb not found; skipping extraction of authors' plots")
        return
    nb = json.load(open(nbp))
    want = {6: "authors_fig2_tf0.7.png", 7: "authors_fig2_tf0.6.png", 8: "authors_fig2_tf0.4.png",
            15: "authors_fig6_mlp.png", 2: "authors_fig1_stablemax.png"}
    os.makedirs(os.path.join(OUT, "upstream"), exist_ok=True)
    for i, name in want.items():
        for o in nb["cells"][i].get("outputs", []):
            if "image/png" in o.get("data", {}):
                with open(os.path.join(OUT, "upstream", name), "wb") as f:
                    f.write(base64.b64decode(o["data"]["image/png"]))
                print("wrote docs/fig/upstream/" + name)
                break


# ----------------------------------------------------------------------------- numbers
def key_numbers():
    out = {"repro": {}, "indep": {}}
    for d in sorted(glob.glob(os.path.join(REPRO, "*", "42"))):
        cfg = os.path.basename(os.path.dirname(d))
        out["repro"][cfg] = {}
        for s in SEEDS:
            r = load_repro(cfg, s)
            te = r[("test", "accuracy")]
            sc = r[("train", "softmax_collapse")]
            out["repro"][cfg][s] = {
                "test_last_log": round(float(te[-1]), 4),
                "test_end_eval": round(r["info"].get("final_eval_test_acc_pct", float("nan")) / 100, 4),
                "test_max_logged": round(float(np.nanmax(te)), 4),
                "train_last_log": round(float(r[("train", "accuracy")][-1]), 4),
                "first_epoch_test_gt_0.9": first_cross(r["epoch"], te, 0.9),
                "first_epoch_sc_gt_0.01": first_cross(r["epoch"], sc, 0.01),
                "first_epoch_sc_gt_0.5": first_cross(r["epoch"], sc, 0.5),
                "sc_last_log": round(float(sc[-1]), 4),
                "wnorm_last_log": round(float(r["wnorm"][-1]), 1),
                "train_loss_last_log": float(r[("train", "loss")][-1]),
                "last_logged_epoch": int(r["epoch"][-1]),
            }
    for p in sorted(glob.glob(os.path.join(INDEP, "*", "seed*.csv"))):
        cond = os.path.basename(os.path.dirname(p))
        k = os.path.basename(p)[4:-4]
        r = load_indep(cond, k)
        out["indep"].setdefault(cond, {})[k] = {
            "epochs": int(r["epoch"][-1]),
            "test_final": round(float(r["test_acc"][-1]), 4),
            "test_max": round(float(np.nanmax(r["test_acc"])), 4),
            "train_final": round(float(r["train_acc"][-1]), 4),
            "first_epoch_test_ge_0.9": first_cross(r["epoch"], r["test_acc"], 0.8999),
            "sc_final": round(float(r["sc_sum1"][-1]), 4) if not math.isnan(r["sc_sum1"][-1]) else None,
            "first_epoch_sc_gt_0.01": first_cross(r["epoch"], np.nan_to_num(r["sc_sum1"]), 0.01),
            "wnorm_final": round(float(r["w_norm"][-1]), 1),
            "cos_update_w3_penultimate_log": round(float(r["cos_update_w3"][-2]), 3),
            "cos_neggrad_w3_final": round(float(r["cos_neggrad_w3"][-1]), 3),
            "cos_update_w_penultimate_log": round(float(r["cos_update_w"][-2]), 3),
        }
    with open(os.path.join(ROOT, "analysis", "key_numbers.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote analysis/key_numbers.json")


if __name__ == "__main__":
    fig_c1()
    fig_c2()
    fig_eps()
    fig_c3()
    fig_overlay()
    fig_c4()
    extract_upstream_plots()
    key_numbers()
