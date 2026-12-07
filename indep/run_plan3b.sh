#!/usr/bin/env bash
# Replacement for worker B of run_plan3.sh (killed after measuring ~0.66 s/epoch at train frac 0.7):
# waits for the already-running c1_tf07_f32 seed0 (5000 epochs) to finish, then runs the rest
# with seed 1 shortened to 3500 epochs so the whole plan ends within ~4 h wall-clock.
set -u
cd "$(dirname "$0")"
PY=${PY:-/home/frost/grok-replication/.venv/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=results
run() { nice -n 19 taskset -c 0,1 $PY -W ignore grok_np.py "$@" > /dev/null 2>> $R/errors.log; echo "$(date +%T) done rc=$? $*" >> $R/progress.log; }
while kill -0 946174 2>/dev/null; do sleep 20; done
echo "$(date +%T) c1_tf07_f32 seed0 (pid 946174) finished" >> $R/progress.log
run --out $R/c1_tf07_f64/seed0.csv --seed 0 --train-frac 0.7 --epochs 5000 --log-every 100 --lr 5e-4 --eps 1e-25 --ce-dtype float64
run --out $R/c1_tf07_f32/seed1.csv --seed 1 --train-frac 0.7 --epochs 3500 --log-every 100 --lr 5e-4 --eps 1e-25 --ce-dtype float32
run --out $R/c1_tf07_f64/seed1.csv --seed 1 --train-frac 0.7 --epochs 3500 --log-every 100 --lr 5e-4 --eps 1e-25 --ce-dtype float64
echo "$(date +%T) ALL DONE (plan3b)" >> $R/progress.log
