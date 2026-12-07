"""Summarise results/repro/<config>/<seed>/ into a markdown table (stdlib only)."""
import csv, json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else "results/repro"
rows = []
for cfg in sorted(os.listdir(root)):
    d = os.path.join(root, cfg)
    if not os.path.isdir(d) or cfg.startswith("_"):
        continue
    for seed in sorted(os.listdir(d), key=lambda s: {"42": -1}.get(s, int(s) if s.isdigit() else 99)):
        sd = os.path.join(d, seed)
        info = json.load(open(os.path.join(sd, "runinfo.json"))) if os.path.exists(os.path.join(sd, "runinfo.json")) else {}
        mpath = os.path.join(sd, "metrics.csv")
        if not os.path.exists(mpath):
            rows.append((cfg, seed, "MISSING", "", "", "", "", "", "", "", info.get("runtime_s", ""))); continue
        a = json.load(open(os.path.join(sd, "args.json")))
        lf = a["log_frequency"]
        m = {}
        for r in csv.DictReader(open(mpath)):
            if r["metric_name"] in ("accuracy", "softmax_collapse", "loss"):
                m.setdefault((r["metric_name"], r["input_type"]), []).append((int(float(r["epoch"])) * lf, float(r["value"])))
        tr, te = m[("accuracy", "train")], m[("accuracy", "test")]
        sc = m.get(("softmax_collapse", "train"), [])
        first90 = next((e for e, v in te if v > 0.9), None)
        sc_on = next((e for e, v in sc if v > 0.01), None)
        rows.append((cfg, seed, f"{tr[-1][1]:.3f}", f"{te[-1][1]:.3f}",
                     f"{info['final_eval_test_acc_pct']/100:.3f}" if info.get("final_eval_test_acc_pct") is not None else "n/a",
                     f"{max(v for _, v in te):.3f}",
                     str(first90) if first90 is not None else "never",
                     f"{sc[-1][1]:.3f}" if sc else "n/a",
                     str(sc_on) if sc_on is not None else "never",
                     f"{tr[-1][0]}/{a['num_epochs']}", f"{info.get('runtime_s', float('nan'))/60:.1f}" if info else "?"))
hdr = ("config", "seed", "train acc (last log)", "test acc (last log)", "test acc (end eval)", "max test acc (logged)",
       "first logged epoch test>0.9", "SC frac (last log)", "first logged epoch SC>1%", "last logged epoch / total", "runtime min")
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    print("| " + " | ".join(map(str, r)) + " |")
