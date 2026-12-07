"""Generate .github/plans/campaign.json: every config x seed, bin-packed into
jobs by estimated cost. Commands are copied from upstream run_main_experiments.sh
(minus --device, which run_group.py appends with --seed).
Usage: python make_plan.py <sec_per_epoch_mlp> <sec_per_epoch_tf> <parallel> <budget_s>
"""
import json, sys
mlp_spe, tf_spe, par, budget = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
SEEDS = [42, 1, 2]
F2 = "--lr 0.0005 --num_epochs 20000 --log_frequency 500 --train_fraction 0.4"
F1 = "--lr 0.01 --num_epochs 80000 --log_frequency 5000 --train_fraction 0.4"
F4 = "--lr 0.01 --num_epochs 100000 --log_frequency 5000"
F6T = "--lr 0.001 --num_epochs 5000 --log_frequency 200 --train_fraction 0.4 --use_transformer"
F6M = "--num_epochs 500 --log_frequency 20 --train_fraction 0.4"
configs = [  # (name, args, epochs, kind)
 ("fig2_tf0.4_ce16", F2 + " --cross_entropy_dtype float16 --adam_epsilon 1e-30", 20000, "mlp"),
 ("fig2_tf0.4_ce32", F2 + " --cross_entropy_dtype float32 --adam_epsilon 1e-30", 20000, "mlp"),
 ("fig2_tf0.4_ce64", F2 + " --cross_entropy_dtype float64 --adam_epsilon 1e-30", 20000, "mlp"),
 ("fig1_stablemax_ce64", F1 + " --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999", 80000, "mlp"),
 ("fig1_orthograd", "--lr 0.01 --num_epochs 300 --log_frequency 10 --train_fraction 0.4 --beta2 0.99 --orthogonal_gradients", 300, "mlp"),
 ("fig1_softmax_ce64", F1 + " --cross_entropy_dtype float64", 80000, "mlp"),
 ("fig6_mlp_baseline", "--lr 0.005 " + F6M, 500, "mlp"),
 ("fig6_mlp_orthograd", "--lr 0.005 " + F6M + " --orthogonal_gradients", 500, "mlp"),
 ("fig6_mlp_orthograd_sgd_stablemax", "--lr 10 " + F6M + " --orthogonal_gradients --optimizer SGD --train_dtype float64 --loss_function stablemax --cross_entropy_dtype float64", 500, "mlp64"),
 ("fig6_tf_orthograd", F6T + " --orthogonal_gradients", 5000, "tf"),
 ("fig6_tf_wd1.5", F6T + " --weight_decay 1.5", 5000, "tf"),
 ("fig6_tf_none", F6T, 5000, "tf"),
 ("fig4_product_stablemax_ce64", F4 + " --train_fraction 0.4 --loss_function stablemax --cross_entropy_dtype float64 --binary_operation product_mod --beta2 0.999", 100000, "mlp"),
 ("fig4_parity_stablemax_ce64", F4 + " --train_fraction 0.5 --loss_function stablemax --cross_entropy_dtype float64 --dataset sparse_parity --num_noise_features 40 --num_parity_features 3 --num_samples 2000 --adam_epsilon 1e-18 --beta2 0.999", 100000, "parity"),
 ("robust_fig2_tf0.4_ce32_eps1e-8", F2 + " --cross_entropy_dtype float32 --adam_epsilon 1e-8", 20000, "mlp"),
 ("robust_fig2_tf0.4_ce64_eps1e-8", F2 + " --cross_entropy_dtype float64 --adam_epsilon 1e-8", 20000, "mlp"),
 ("robust_fig1_stablemax_ce64_eps1e-8", F1 + " --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --adam_epsilon 1e-8", 80000, "mlp"),
]
spe = {"mlp": mlp_spe, "mlp64": mlp_spe * 2, "tf": tf_spe, "parity": mlp_spe * 0.3}
runs = [dict(config=c, seed=s, args=a, est=e * spe[k]) for c, a, e, k in configs for s in SEEDS]
runs.sort(key=lambda r: -r["est"])
# greedy LPT into jobs of `par` slots; each job's makespan must stay < budget
jobs = []
for r in runs:
    best = None
    for j in jobs:
        slot = min(range(par), key=lambda i: j["load"][i])
        if j["load"][slot] + r["est"] <= budget and (best is None or j["load"][slot] < best[0]["load"][best[1]]):
            best = (j, slot)
    if best is None:
        jobs.append(dict(load=[0.0] * par, runs=[])); best = (jobs[-1], 0)
    best[0]["load"][best[1]] += r["est"]; best[0]["runs"].append(r)
out = {"parallel": par, "threads": 1, "jobs": []}
for i, j in enumerate(jobs):
    # order runs longest-first so the thread pool approximates the LPT packing
    out["jobs"].append({"id": f"j{i+1:02d}", "est_makespan_s": round(max(j["load"])),
                        "runs": [{k: r[k] for k in ("config", "seed", "args")} for r in sorted(j["runs"], key=lambda r: -r["est"])]})
json.dump(out, open(".github/plans/campaign.json", "w"), indent=1)
for j in out["jobs"]:
    print(j["id"], j["est_makespan_s"], len(j["runs"]))
