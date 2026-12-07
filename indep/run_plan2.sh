#!/usr/bin/env bash
# Second launch (re-sized after measuring ~0.23 s/epoch with 2 concurrent workers). Run plan for the independent NumPy replication (2 single-threaded workers pinned to cores 0,1).
# Sized from a benchmark of ~0.13 s/epoch (float32 loss) and ~0.18 s/epoch (float64 loss)
# per single-threaded process on a heavily loaded shared machine (nice 19).
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/frost/grok-replication/.venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=results
jobs=()
# C3 jobs were run by run_plan.sh (first launch); see RESULTS.md
for s in 0 1 2; do
  # C1: softmax CE in float32 vs float64, lr 5e-4, eps 1e-30
  jobs+=("--out $R/c1_f32/seed$s.csv --seed $s --epochs 7000 --log-every 50 --lr 5e-4 --eps 1e-30 --ce-dtype float32")
  jobs+=("--out $R/c1_f64/seed$s.csv --seed $s --epochs 7000 --log-every 50 --lr 5e-4 --eps 1e-30 --ce-dtype float64")
done
for s in 0 1 2; do
  # C2: StableMax, float64 loss, lr 0.01, beta2 0.999 (paper: 80k epochs; reduced here)
  jobs+=("--out $R/c2_stablemax/seed$s.csv --seed $s --epochs 8000 --log-every 100 --stop-test-acc 0.99 --stop-patience 1000 --lr 0.01 --beta2 0.999 --eps 1e-25 --loss stablemax --ce-dtype float64")
done
for s in 0 1 2; do
  # eps robustness: C1 float32 with PyTorch-default eps 1e-8
  jobs+=("--out $R/c1_f32_eps1e-8/seed$s.csv --seed $s --epochs 5000 --log-every 50 --lr 5e-4 --eps 1e-8 --ce-dtype float32")
done
printf '%s\n' "${jobs[@]}" | xargs -P 2 -I{} sh -c "nice -n 19 taskset -c 0,1 $PY -W ignore grok_np.py {} > /dev/null 2>> $R/errors.log; echo \"\$(date +%T) done rc=\$? {}\" >> $R/progress.log"
echo "$(date +%T) ALL DONE" >> $R/progress.log
