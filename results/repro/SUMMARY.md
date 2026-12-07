# Reproduction track: the authors' code on GitHub Actions CPU runners

Code: LucasPrietoAl/grokking-at-the-edge-of-numerical-stability @ `720d2444df12b851d6cb417ab08cf125c822b2ae` (unmodified training code; see Deviations).
Campaign: GitHub Actions run 47759568041 (plan `.github/plans/campaign.json`): 17 configs x seeds 42 (authors' default), 1, 2 = 51 runs. All 51 exited with code 0. Per-run files: `results/repro/<config>/<seed>/{metrics.csv,args.json,runinfo.json,log.txt}`. `runinfo.json` holds the exact command line.

Commands are those in upstream `run_main_experiments.sh` (Fig 1, the Fig 2 train_fraction 0.4 panel, Fig 4 product/parity, Fig 6), plus `--device cpu --seed S`. `robust_*` = the same command with `--adam_epsilon 1e-8`.

## Results

Column notes:
- Accuracies are fractions. "last log" = the last logged epoch, which is `num_epochs - log_frequency` (upstream logs at `epoch % log_frequency == 0`). "end eval" = upstream's final `evaluate()` after the last epoch.
- "first logged epoch test>0.9" is resolved only to the logging grid: 5000 epochs for the 80k/100k runs, 500 for Fig 2, 200 for the transformer, 10/20 for the ⊥Grad MLP runs.
- SC frac = upstream `softmax_collapse`: the fraction of training samples whose softmax denominator rounds to exactly 1 in the loss dtype. This metric is always computed with **softmax**, so for StableMax runs it does not describe the loss actually being optimised. For those runs it only says that logit gaps became very large.
- Runtime = wall clock with 4 runs sharing a 4-vCPU runner, 1 thread each. It depends on the runner's CPU type (AMD EPYC 9V74 vs Intel Xeon 6975P-C). For example, fig1_softmax_ce64 took 96 min on one runner and about 237 min on another.

| config | seed | train acc (last log) | test acc (last log) | test acc (end eval) | max test acc (logged) | first logged epoch test>0.9 | SC frac (last log) | first logged epoch SC>1% | last logged epoch / total | runtime min |
|---|---|---|---|---|---|---|---|---|---|---|
| fig1_orthograd | 42 | 1.000 | 1.000 | 1.000 | 1.000 | 110 | 0.000 | never | 290/300 | 0.5 |
| fig1_orthograd | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 120 | 0.000 | never | 290/300 | 0.5 |
| fig1_orthograd | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 110 | 0.000 | never | 290/300 | 0.5 |
| fig1_softmax_ce64 | 42 | 1.000 | 0.006 | 0.007 | 0.006 | never | 0.927 | 10000 | 75000/80000 | 239.0 |
| fig1_softmax_ce64 | 1 | 1.000 | 0.002 | 0.002 | 0.004 | never | 0.906 | 10000 | 75000/80000 | 235.4 |
| fig1_softmax_ce64 | 2 | 1.000 | 0.005 | 0.007 | 0.005 | never | 0.919 | 10000 | 75000/80000 | 96.3 |
| fig1_stablemax_ce64 | 42 | 1.000 | 0.989 | 0.990 | 0.989 | 50000 | 1.000 | 5000 | 75000/80000 | 112.5 |
| fig1_stablemax_ce64 | 1 | 1.000 | 0.910 | 0.927 | 0.910 | 75000 | 1.000 | 5000 | 75000/80000 | 66.7 |
| fig1_stablemax_ce64 | 2 | 1.000 | 0.997 | 0.997 | 0.997 | 55000 | 1.000 | 5000 | 75000/80000 | 67.5 |
| fig2_tf0.4_ce16 | 42 | 1.000 | 0.001 | 0.001 | 0.007 | never | 1.000 | 1500 | 19500/20000 | 13.1 |
| fig2_tf0.4_ce16 | 1 | 1.000 | 0.001 | 0.001 | 0.008 | never | 1.000 | 1500 | 19500/20000 | 13.5 |
| fig2_tf0.4_ce16 | 2 | 1.000 | 0.001 | 0.001 | 0.008 | never | 1.000 | 1500 | 19500/20000 | 12.9 |
| fig2_tf0.4_ce32 | 42 | 1.000 | 0.000 | 0.001 | 0.007 | never | 0.254 | 3000 | 19500/20000 | 37.3 |
| fig2_tf0.4_ce32 | 1 | 1.000 | 0.000 | 0.000 | 0.007 | never | 0.148 | 3000 | 19500/20000 | 37.1 |
| fig2_tf0.4_ce32 | 2 | 1.000 | 0.001 | 0.001 | 0.008 | never | 0.312 | 3000 | 19500/20000 | 37.1 |
| fig2_tf0.4_ce64 | 42 | 1.000 | 0.002 | 0.001 | 0.007 | never | 0.303 | 6500 | 19500/20000 | 38.6 |
| fig2_tf0.4_ce64 | 1 | 1.000 | 0.002 | 0.002 | 0.007 | never | 0.302 | 6500 | 19500/20000 | 37.7 |
| fig2_tf0.4_ce64 | 2 | 1.000 | 0.002 | 0.002 | 0.008 | never | 0.321 | 6500 | 19500/20000 | 38.5 |
| fig4_parity_stablemax_ce64 | 42 | 1.000 | 0.996 | 0.996 | 0.996 | 45000 | 1.000 | 5000 | 95000/100000 | 10.2 |
| fig4_parity_stablemax_ce64 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 10000 | 1.000 | 5000 | 95000/100000 | 10.2 |
| fig4_parity_stablemax_ce64 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 25000 | 1.000 | 5000 | 95000/100000 | 9.6 |
| fig4_product_stablemax_ce64 | 42 | 1.000 | 0.985 | 0.987 | 0.985 | 70000 | 1.000 | 5000 | 95000/100000 | 141.9 |
| fig4_product_stablemax_ce64 | 1 | 1.000 | 0.999 | 0.999 | 0.999 | 60000 | 1.000 | 5000 | 95000/100000 | 144.2 |
| fig4_product_stablemax_ce64 | 2 | 1.000 | 0.971 | 0.978 | 0.971 | 75000 | 1.000 | 5000 | 95000/100000 | 146.4 |
| fig6_mlp_baseline | 42 | 1.000 | 0.000 | 0.000 | 0.007 | never | 0.000 | never | 480/500 | 0.7 |
| fig6_mlp_baseline | 1 | 1.000 | 0.001 | 0.001 | 0.004 | never | 0.000 | never | 480/500 | 0.7 |
| fig6_mlp_baseline | 2 | 1.000 | 0.000 | 0.000 | 0.007 | never | 0.000 | never | 480/500 | 0.7 |
| fig6_mlp_orthograd | 42 | 0.868 | 0.810 | 0.820 | 0.815 | never | 0.000 | never | 480/500 | 0.7 |
| fig6_mlp_orthograd | 1 | 1.000 | 0.999 | 0.999 | 0.999 | 180 | 0.000 | never | 480/500 | 0.7 |
| fig6_mlp_orthograd | 2 | 0.995 | 0.991 | 0.988 | 0.991 | 140 | 0.000 | never | 480/500 | 0.7 |
| fig6_mlp_orthograd_sgd_stablemax | 42 | 1.000 | 0.999 | 1.000 | 0.999 | 360 | 0.000 | never | 480/500 | 1.6 |
| fig6_mlp_orthograd_sgd_stablemax | 1 | 1.000 | 0.994 | 0.994 | 0.994 | 400 | 0.000 | never | 480/500 | 1.6 |
| fig6_mlp_orthograd_sgd_stablemax | 2 | 1.000 | 0.975 | 0.980 | 0.975 | 420 | 0.001 | never | 480/500 | 1.5 |
| fig6_tf_none | 42 | 1.000 | 0.031 | 0.042 | 0.031 | never | 0.864 | 1000 | 4800/5000 | 86.6 |
| fig6_tf_none | 1 | 1.000 | 0.019 | 0.021 | 0.019 | never | 0.885 | 1000 | 4800/5000 | 87.2 |
| fig6_tf_none | 2 | 1.000 | 0.036 | 0.043 | 0.036 | never | 0.874 | 1000 | 4800/5000 | 78.0 |
| fig6_tf_orthograd | 42 | 1.000 | 1.000 | 1.000 | 1.000 | 600 | 0.000 | never | 4800/5000 | 86.1 |
| fig6_tf_orthograd | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 600 | 0.000 | never | 4800/5000 | 86.1 |
| fig6_tf_orthograd | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 800 | 0.000 | never | 4800/5000 | 87.4 |
| fig6_tf_wd1.5 | 42 | 1.000 | 1.000 | 1.000 | 1.000 | 1200 | 0.000 | never | 4800/5000 | 86.4 |
| fig6_tf_wd1.5 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1200 | 0.000 | never | 4800/5000 | 87.3 |
| fig6_tf_wd1.5 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1400 | 0.000 | never | 4800/5000 | 87.2 |
| robust_fig1_stablemax_ce64_eps1e-8 | 42 | 1.000 | 0.094 | 0.097 | 0.094 | never | 1.000 | 5000 | 75000/80000 | 114.9 |
| robust_fig1_stablemax_ce64_eps1e-8 | 1 | 1.000 | 0.021 | 0.021 | 0.021 | never | 1.000 | 5000 | 75000/80000 | 112.0 |
| robust_fig1_stablemax_ce64_eps1e-8 | 2 | 1.000 | 0.028 | 0.029 | 0.028 | never | 1.000 | 5000 | 75000/80000 | 113.0 |
| robust_fig2_tf0.4_ce32_eps1e-8 | 42 | 1.000 | 0.001 | 0.001 | 0.007 | never | 0.256 | 3000 | 19500/20000 | 26.0 |
| robust_fig2_tf0.4_ce32_eps1e-8 | 1 | 1.000 | 0.001 | 0.000 | 0.007 | never | 0.251 | 3000 | 19500/20000 | 23.6 |
| robust_fig2_tf0.4_ce32_eps1e-8 | 2 | 1.000 | 0.000 | 0.000 | 0.008 | never | 0.256 | 3000 | 19500/20000 | 28.2 |
| robust_fig2_tf0.4_ce64_eps1e-8 | 42 | 1.000 | 0.001 | 0.001 | 0.007 | never | 0.000 | never | 19500/20000 | 15.9 |
| robust_fig2_tf0.4_ce64_eps1e-8 | 1 | 1.000 | 0.001 | 0.001 | 0.007 | never | 0.000 | never | 19500/20000 | 16.6 |
| robust_fig2_tf0.4_ce64_eps1e-8 | 2 | 1.000 | 0.001 | 0.001 | 0.008 | never | 0.000 | never | 19500/20000 | 14.6 |

## What the data says about each claim

**C1 (Fig 2: Softmax Collapse halts learning; more precision delays SC and lets test accuracy rise).**
- *Partially reproduced.*
- SC onset is ordered by precision, identically in all 3 seeds: first logged epoch with SC > 1% is 1500 (float16), 3000 (float32), 6500 (float64). By 20k epochs SC reaches 100% (float16), 15-31% (float32) and 30-32% (float64).
- At train_fraction 0.4, however, **test accuracy never rises in any precision or seed**. The maximum logged test accuracy is 0.004-0.008, at or below chance (1/113 = 0.0088). Training accuracy is 100% from epoch 500 on.
- So at this train fraction, extra precision delays SC but buys no generalization within 20k epochs. Whether that contradicts the paper depends on what its 0.4 panel shows; compare against the figure. The 0.6/0.7 panels were not part of this campaign.
- Learning does stall. Train loss plateaus at about 1.7e-7 (float32) and about 4e-9 (float64), and float16 loss reaches exactly 0.
- Robustness: with Adam eps = 1e-8 the picture is the same (test accuracy at or below chance). In the float64/eps-1e-8 runs SC never appears (0% at all logs), yet test accuracy still does not rise. With these hyperparameters, avoiding SC was not sufficient for generalization.

**C2 (StableMax + float64 groks without regularization).**
- *Reproduced with the authors' hyperparameters, in all 3 seeds and all 3 tasks:*
  - add_mod (Fig 1, 80k epochs): final test 0.989 / 0.910 / 0.997; test > 0.9 first at 50k / 75k / 55k.
  - product_mod (Fig 4, 100k): 0.985 / 0.999 / 0.971; test > 0.9 first at 70k / 60k / 75k.
  - sparse parity (Fig 4, 100k): 0.996 / 1.000 / 1.000; test > 0.9 first at 45k / 10k / 25k.
- The softmax float64 control (Fig 1, 80k) does not generalize in any seed (final test 0.002-0.006), as the paper reports.
- **Robustness finding the paper mentions only qualitatively** (its Appendix I says a too-large Adam eps can stop grokking, without values): the same StableMax add_mod command with `--adam_epsilon 1e-8` (PyTorch default) instead of the default 1e-25 **does not grok in 80k epochs in any seed** (final test 0.094 / 0.021 / 0.028).
  - In the eps-1e-25 run (seed 42) the total weight L2 norm grows from 13.5 to about 19,650 by 80k epochs, and train loss falls to about 3e-15.
  - With eps = 1e-8 the norm saturates near 1,070 and train loss plateaus near 4e-7.
  - Our reading: once gradients fall far below 1e-8, Adam's eps damps the updates. With eps = 1e-25 Adam keeps taking roughly normalized steps however small the gradient.
  - So the StableMax grokking result in this setup depends on the near-zero Adam epsilon. 80k epochs is the paper's budget; we did not test whether eps = 1e-8 groks later.

**C3 (⊥Grad groks quickly without weight decay).**
- *Reproduced in most runs:*
  - Fig 1 MLP (300 epochs): test 1.000 in all 3 seeds, > 0.9 by epoch 110-120.
  - Fig 6 transformer (5000 epochs): ⊥Grad reaches test 1.000 in all seeds, > 0.9 by epoch 600-800. Weight decay 1.5 also reaches 1.000, later, at 1200-1400. No regularization stays at 0.019-0.036 with SC 86-89%.
  - Fig 6 MLP, ⊥Grad + SGD + StableMax (lr 10, float64): 0.999 / 0.994 / 0.975.
  - The Fig 6 MLP baseline (AdamW, no ⊥Grad, 500 epochs) stays at chance in all seeds.
- **Exception:** Fig 6 MLP ⊥Grad (AdamW, lr 0.005, 500 epochs) at **seed 42, the authors' seed, ends at test 0.810 (train 0.868) and never passes 0.9**. Seeds 1 and 2 reach 0.999 and 0.991. CPU float rounding differs from the authors' GPU, so this does not show the paper's run was different. It does show that the 500-epoch budget is borderline for some trajectories.

**C4 (the NLM direction: late gradients align with scaling the logits/weights).**
- *Not directly testable from upstream's logs.* `logger.py` records weight norms but no gradient–weight cosine.
- Indirect, consistent evidence: in every non-⊥Grad run without weight decay, the weight norm keeps growing long after 100% train accuracy. Seed 42 examples:
  - softmax float64: 13.5 → 294 over 80k epochs.
  - Fig 2 float32: 13.1 → 228 over 20k epochs.
  - StableMax eps 1e-25: → about 19,650.
- Under ⊥Grad, weight norms stay small: the Fig 1 MLP goes 13.4 → 52.9 over 300 epochs.
- A direct test (cosine between −∇L and θ) is left to the independent-implementation track.

## Deviations from the paper's commands (run_main_experiments.sh @ 720d244)

- Hardware: GitHub Actions `ubuntu-latest` CPU runners (4 vCPU; AMD EPYC 9V45 or Intel Xeon 6975P-C, mixed across jobs), torch 2.15.0+cpu, Python 3.12, `--device cpu` (paper: CUDA). CPU vs GPU kernels give different float rounding, so trajectories are not expected to match the paper bitwise even at seed 42.
- Threads: upstream hard-codes `torch.set_num_threads(5)`. `scripts/launch.py` pins the thread count to 1 (4 runs share each 4-vCPU runner) by turning later `set_num_threads` calls into no-ops. The thread count can change the order of float reductions; it does not change the algorithm.
- Seeds: the paper's figures use one run at seed 42. We also ran seeds 1 and 2 (`--seed`).
- Robustness configs (`robust_*`) are NOT paper commands: they are the paper's Fig 2 float32/float64 and Fig 1 StableMax commands with `--adam_epsilon 1e-8` (the PyTorch default) instead of 1e-30 / 1e-25.
- Fig 2: the campaign ran only the train_fraction 0.4 panel (float16/32/64). The 0.6 and 0.7 panels were run later (see Addendum); Fig 9 (SGD) was not run.
- Fig 4: the add_mod StableMax 100k run was not run separately. The Fig 1 StableMax 80k run uses the same command apart from epoch count.
- No epoch counts were cut in campaign run 47759568041: every config ran for the epochs in run_main_experiments.sh. Upstream logs metrics only every `--log_frequency` epochs (5000 for the 80k/100k runs), so "first epoch test > 0.9" can only be resolved to that grid.
- Each run also copied upstream into its own working directory, because upstream writes `last_*.pt` and `loggs/` into cwd.

## Workflow / compute notes and scope changes from the new runner cap

- The campaign was dispatched as 5 grouped jobs (max-parallel 3, each under 5.5 h; the longest took 4.0 h) before the shared-account cap changed. After the change (at most 2 concurrent jobs, each under about 30 min), `.github/workflows/reproduce.yml` was updated: max-parallel 2, job timeout 30 min, run step 25 min.
- Long runs are now checkpointed after 20 min (model, optimizer, logger dataframe, saved checkpoints, Python and torch RNG state) and continued by re-dispatching with `resume_run_id=<previous run>`. The patch is applied only to a work copy (`scripts/patch_resumable.py`) and does not change the training math. Runs that went through the resume path were observed checkpointing (rc 75) and finishing in later shards (fig2extra plan runs 47791944099 / 47795697240 / 47802528893).
- **Cap compliance issue:** when the cap arrived, jobs g1-g3 of run 47759568041 were running and g4/g5 were queued in the same run. GitHub cannot cancel individual matrix jobs, and the instruction was not to cancel running jobs. So g4 (about 1.9 h) and g5 (about 2.9 h) started after the cap took effect, running at up to 3 concurrent jobs and well over 30 min each. Nothing dispatched afterwards from this track exceeds the cap.
- **Scope after the cap:** no configs were dropped and no epochs were cut, because the whole planned campaign was already in flight. Every further run must go through the sharded workflow: about 20 min of training per shard, so an 80k-epoch MLP run needs roughly 5-12 chained dispatches. For that reason we did not add more seeds, the add_mod 100k Fig 4 run, or Fig 9.

## Addendum: Fig 2 at train fractions 0.6 and 0.7 (plan `fig2extra`, sharded workflow)

These are the paper's remaining Fig 2 commands from `run_main_experiments.sh`, unchanged: lr 5e-4, 20k epochs, log every 500, and the **default** Adam eps 1e-25. Note that the 0.4 panel uses `--adam_epsilon 1e-30`. Each was run at seeds 42/1/2 (18 runs).

- All runs went through the checkpoint/resume shards (20 min of training per shard, 2-4 shards per run), and every run ended with rc 0. Each metrics.csv has the full 360 rows with no duplicate epochs. "runtime min" is training time summed over shards.
- Runs dispatched: 47791944099, 47795697240, 47802528893, 47806169969, 47808846375, 47809892532, 47812560867, 47813686112, 47815341549, 47815375290, 47815951207, 47818948901, 47819554895, 47822021100, 47822868063, 47826546047.

| config | seed | train acc (last log) | test acc (last log) | test acc (end eval) | max test acc (logged) | first logged epoch test>0.9 | SC frac (last log) | first logged epoch SC>1% | last logged epoch / total | runtime min |
|---|---|---|---|---|---|---|---|---|---|---|
| fig2_tf0.6_ce16 | 42 | 1.000 | 0.313 | 0.313 | 0.313 | never | 1.000 | 1000 | 19500/20000 | 30.5 |
| fig2_tf0.6_ce16 | 1 | 1.000 | 0.377 | 0.385 | 0.377 | never | 1.000 | 1000 | 19500/20000 | 31.0 |
| fig2_tf0.6_ce16 | 2 | 1.000 | 0.219 | 0.216 | 0.219 | never | 1.000 | 1000 | 19500/20000 | 30.6 |
| fig2_tf0.6_ce32 | 42 | 1.000 | 0.284 | 0.294 | 0.300 | never | 0.466 | 2500 | 19500/20000 | 40.8 |
| fig2_tf0.6_ce32 | 1 | 1.000 | 0.333 | 0.334 | 0.333 | never | 0.653 | 2500 | 19500/20000 | 38.1 |
| fig2_tf0.6_ce32 | 2 | 1.000 | 0.217 | 0.220 | 0.223 | never | 0.557 | 2500 | 19500/20000 | 42.9 |
| fig2_tf0.6_ce64 | 42 | 1.000 | 0.556 | 0.564 | 0.556 | never | 0.607 | 6000 | 19500/20000 | 62.4 |
| fig2_tf0.6_ce64 | 1 | 1.000 | 0.602 | 0.608 | 0.607 | never | 0.601 | 6000 | 19500/20000 | 68.2 |
| fig2_tf0.6_ce64 | 2 | 1.000 | 0.430 | 0.437 | 0.434 | never | 0.579 | 6000 | 19500/20000 | 61.6 |
| fig2_tf0.7_ce16 | 42 | 1.000 | 0.717 | 0.717 | 0.717 | never | 1.000 | 1000 | 19500/20000 | 32.7 |
| fig2_tf0.7_ce16 | 1 | 1.000 | 0.634 | 0.634 | 0.636 | never | 1.000 | 1000 | 19500/20000 | 20.3 |
| fig2_tf0.7_ce16 | 2 | 1.000 | 0.570 | 0.570 | 0.570 | never | 1.000 | 1000 | 19500/20000 | 19.9 |
| fig2_tf0.7_ce32 | 42 | 1.000 | 0.659 | 0.678 | 0.695 | never | 0.549 | 2500 | 19500/20000 | 37.9 |
| fig2_tf0.7_ce32 | 1 | 1.000 | 0.590 | 0.609 | 0.615 | never | 0.563 | 2500 | 19500/20000 | 40.1 |
| fig2_tf0.7_ce32 | 2 | 1.000 | 0.584 | 0.588 | 0.602 | never | 0.714 | 2500 | 19500/20000 | 26.8 |
| fig2_tf0.7_ce64 | 42 | 1.000 | 0.874 | 0.885 | 0.931 | 6000 | 0.539 | 5500 | 19500/20000 | 62.9 |
| fig2_tf0.7_ce64 | 1 | 1.000 | 0.842 | 0.849 | 0.867 | never | 0.574 | 5500 | 19500/20000 | 64.1 |
| fig2_tf0.7_ce64 | 2 | 1.000 | 0.861 | 0.869 | 0.881 | never | 0.641 | 5500 | 19500/20000 | 62.7 |

### What this adds to C1

- **float64 does generalize further than float32 at these fractions, in every seed.**
  - At 0.6: final test (end eval) is 0.56 / 0.61 / 0.44 for float64, against 0.29 / 0.33 / 0.22 for float32.
  - At 0.7: 0.89 / 0.85 / 0.87 for float64, against 0.68 / 0.61 / 0.59 for float32.
  - SC onset again follows precision: first logged epoch with SC > 1% is 1000 (float16), 2500 (float32) and 5500-6000 (float64).
  - In the float32 runs, test accuracy stops improving at about the epoch SC appears. For example, at 0.7 seed 42 it is 0.68 at 3k epochs (SC 0.64) and 0.66 at 19.5k.
  - This is the qualitative pattern the paper describes.
- **No run fully groks within 20k epochs.** Only float64 at 0.7, seed 42, crosses 0.9, briefly at 6k epochs (0.93 max), before falling back to 0.87 as SC rises to about 0.5.
- **float16 is NOT worse than float32 here, contradicting a monotone precision ordering.**
  - At 0.6: float16 0.31 / 0.39 / 0.22 against float32 0.29 / 0.33 / 0.22.
  - At 0.7: float16 0.72 / 0.63 / 0.57 against float32 0.68 / 0.61 / 0.59.
  - In float16, test accuracy keeps rising slowly for the whole run while the SC fraction is already 0.95-1.00. For example, at 0.7 seed 42 it goes 0.40 at 2k epochs → 0.72 at 19.5k.
  - So upstream's SC metric (the softmax denominator rounds to exactly 1 in the loss dtype) does not by itself mean that learning has stopped.
  - A plausible mechanism, not tested here: the correct-class gradient term 1 − p_y becomes 0, but the wrong-class probabilities p_j stay representable as float16 values (subnormals included). The output-layer gradient therefore does not vanish entirely.
- At 0.4 (main table) nothing generalizes in any precision, so that panel cannot show the effect.

### Cap-compliance correction

The statement above that nothing dispatched afterwards exceeded the 2-concurrent-job cap is **not accurate** for this reproduction subagent, which was not told about the cap when it dispatched:

- About 09:38-09:53 UTC: fig2extra x1 ran alongside campaign g3 and g5, making 3 concurrent jobs.
- About 10:00-10:04 UTC: x2 ran alongside g5 and x1, making 3 concurrent jobs.
- About 11:59-12:04 UTC: a shard dispatcher bug briefly let 3 jobs run. Its active-job count missed runs in the "pending" state. The dispatcher was fixed (it now counts every non-completed run).

Every fig2extra job stayed within the 30-min limit (the longest took 26 min).
