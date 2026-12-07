"""Summarize indep/results/<cond>/seed*.csv into per-condition mean [min, max] tables."""
import csv
import glob
import os
import sys

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]} if rows else None


def fmt(v, pct=False):
    v = np.asarray(v, float)
    if pct:
        v = 100 * v
    if np.all(np.isnan(v)):
        return "n/a"
    f = "%.1f" if pct else "%.3g"
    return (f + " [" + f + ", " + f + "]") % (np.nanmean(v), np.nanmin(v), np.nanmax(v))


def first_epoch(d, key, thr):
    idx = np.where(d[key] >= thr)[0]
    return d["epoch"][idx[0]] if len(idx) else np.nan


def summarize(cond, at_epochs=None):
    files = sorted(glob.glob(os.path.join(R, cond, "seed*.csv")))
    ds = [d for d in (load(f) for f in files) if d is not None]
    if not ds:
        return None
    out = {"cond": cond, "n": len(ds), "last_epoch": [d["epoch"][-1] for d in ds]}
    fin = lambda k: [d[k][-1] for d in ds]
    out["final_train_acc"] = fin("train_acc")
    out["final_test_acc"] = fin("test_acc")
    out["max_test_acc"] = [d["test_acc"].max() for d in ds]
    out["final_train_loss"] = fin("train_loss")
    out["final_sc_sum1"] = fin("sc_sum1")
    out["final_sc_grad0"] = fin("sc_grad0")
    out["final_w_norm"] = fin("w_norm")
    # the final logged row has no update (training ended), so use the last row with a step
    out["final_cos_update_w3"] = [d["cos_update_w3"][-2] for d in ds]
    out["final_cos_neggrad_w3"] = fin("cos_neggrad_w3")
    out["final_cos_neggrad_w"] = fin("cos_neggrad_w")
    out["epoch_train100"] = [first_epoch(d, "train_acc", 1.0) for d in ds]
    out["epoch_test90"] = [first_epoch(d, "test_acc", 0.9) for d in ds]
    out["epoch_sc50"] = [first_epoch(d, "sc_sum1", 0.5) for d in ds]
    if at_epochs:
        for e in at_epochs:
            vals = []
            for d in ds:
                i = np.where(d["epoch"] == e)[0]
                vals.append(d["test_acc"][i[0]] if len(i) else np.nan)
            out["test_acc@%d" % e] = vals
    return out


def table(conds, at_epochs=None):
    lines = []
    hdr = ("| condition | n | epochs | final train acc % | final test acc % | max test acc % | "
           "final train loss | SC frac (sum-exp==1) | SC frac (grad_y==0) | weight norm | cos(update,W3) last step | "
           "cos(-grad,W3) | epoch train=100% | epoch test>=90% | epoch SC>=50% |")
    lines.append(hdr)
    lines.append("|" + "---|" * hdr.count("|")[:-1] if False else "|" + "---|" * (hdr.count("|") - 1))
    for c in conds:
        s = summarize(c, at_epochs)
        if s is None:
            lines.append("| %s | 0 | (no data) |" % c)
            continue
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            c, s["n"], ",".join(str(int(x)) for x in s["last_epoch"]),
            fmt(s["final_train_acc"], True), fmt(s["final_test_acc"], True), fmt(s["max_test_acc"], True),
            fmt(s["final_train_loss"]), fmt(s["final_sc_sum1"]), fmt(s["final_sc_grad0"]),
            fmt(s["final_w_norm"]), fmt(s["final_cos_update_w3"]), fmt(s["final_cos_neggrad_w3"]),
            fmt(s["epoch_train100"]), fmt(s["epoch_test90"]), fmt(s["epoch_sc50"])))
    return "\n".join(lines)


def trajectory(cond, keys=("train_acc", "test_acc", "sc_sum1", "sc_grad0", "cos_update_w3", "w_norm"),
               every=None):
    files = sorted(glob.glob(os.path.join(R, cond, "seed*.csv")))
    ds = [load(f) for f in files]
    ds = [d for d in ds if d is not None]
    if not ds:
        return ""
    n = min(len(d["epoch"]) for d in ds)
    ep = ds[0]["epoch"][:n]
    sel = range(0, n, every or max(1, n // 10))
    lines = ["| epoch | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for i in list(sel) + ([n - 1] if (n - 1) not in sel else []):
        cells = []
        for k in keys:
            v = [d[k][i] for d in ds]
            cells.append(fmt(v, pct=k.endswith("acc")))
        lines.append("| %d | %s |" % (ep[i], " | ".join(cells)))
    return "\n".join(lines)


if __name__ == "__main__":
    conds = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(os.path.join(R, "*")) if os.path.isdir(p))
    print(table(conds))
    for c in conds:
        print("\n###", c)
        print(trajectory(c))
