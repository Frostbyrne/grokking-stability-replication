#!/usr/bin/env bash
# Third (final) launch. Re-planned after (i) measuring ~0.28 s/epoch per process with 2 concurrent
# single-threaded workers on the loaded shared machine and (ii) inspecting the authors' own plotted
# outputs in upstream/paper_plots.ipynb, which show that at train fraction 0.4 test accuracy stays ~0
# for float16/32/64 over 20k epochs (the generalization-vs-precision effect of Fig. 2 appears at
# train fraction 0.6/0.7, with default eps 1e-25), and that StableMax grokking at 0.4 occurs at
# ~20k-60k epochs. Two workers, each single-threaded, pinned to cores 0,1, nice 19.
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/frost/grok-replication/.venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=results
run() { nice -n 19 taskset -c 0,1 $PY -W ignore grok_np.py "$@" > /dev/null 2>> $R/errors.log; echo "$(date +%T) done rc=$? $*" >> $R/progress.log; }
(
  # C2: StableMax, float64 loss, lr 0.01, beta2 0.999, eps 1e-25 (paper: 80k epochs). One seed only.
  run --out $R/c2_stablemax/seed0.csv --seed 0 --epochs 25000 --log-every 250 --lr 0.01 --beta2 0.999 --eps 1e-25 --loss stablemax --ce-dtype float64 --stop-test-acc 0.99 --stop-patience 1000
  # eps robustness at train frac 0.7: float32 loss with PyTorch-default eps 1e-8
  run --out $R/c1_tf07_f32_eps1e-8/seed0.csv --seed 0 --train-frac 0.7 --epochs 4000 --log-every 100 --lr 5e-4 --eps 1e-8 --ce-dtype float32
) &
(
  # C1 at train frac 0.7 (upstream Fig. 2 0.7 config: lr 5e-4, beta2 0.99, default eps 1e-25)
  for s in 0 1; do
    run --out $R/c1_tf07_f32/seed$s.csv --seed $s --train-frac 0.7 --epochs 5000 --log-every 100 --lr 5e-4 --eps 1e-25 --ce-dtype float32
    run --out $R/c1_tf07_f64/seed$s.csv --seed $s --train-frac 0.7 --epochs 5000 --log-every 100 --lr 5e-4 --eps 1e-25 --ce-dtype float64
  done
) &
wait
echo "$(date +%T) ALL DONE (plan3)" >> $R/progress.log
