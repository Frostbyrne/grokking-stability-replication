"""Execute a group of runs (one GitHub Actions job) with limited concurrency.
Each run gets its own copy of the upstream checkout as cwd (upstream writes
last_*.pt and loggs/ into cwd). Results are copied to
out/<config>/<seed>/{metrics.csv,args.json,log.txt,runinfo.json}.
Usage: python run_group.py <plan.json> <job_id> <upstream_dir> <out_dir>
"""
import json, os, re, shutil, subprocess, sys, time, glob
from concurrent.futures import ThreadPoolExecutor

plan_path, job_id, updir, outdir = sys.argv[1:5]
# Optional resume mode (for the <30-min-job cap): prev dir holds the previous
# shard's out/ tree; runs with a ckpt.pt there continue, finished runs are skipped.
prevdir = sys.argv[5] if len(sys.argv) > 5 else None
resumable = os.environ.get("GROK_RESUMABLE") == "1"
plan = json.load(open(plan_path))
job = next(j for j in plan["jobs"] if j["id"] == job_id)
par = int(job.get("parallel", plan.get("parallel", 4)))
threads = int(job.get("threads", plan.get("threads", 1)))
here = os.path.dirname(os.path.abspath(__file__))
import torch
tv = torch.__version__

def run(r):
    cfg, seed = r["config"], int(r["seed"])
    wd = os.path.abspath(f"work/{cfg}__{seed}")
    shutil.rmtree(wd, ignore_errors=True)
    shutil.copytree(updir, wd, ignore=shutil.ignore_patterns(".git", "loggs"))
    args = r["args"].split() + ["--device", "cpu", "--seed", str(seed)]
    dest = os.path.join(outdir, cfg, str(seed))
    prev = os.path.join(prevdir, cfg, str(seed)) if prevdir else None
    prior = {}
    if prev and os.path.exists(os.path.join(prev, "runinfo.json")):
        prior = json.load(open(os.path.join(prev, "runinfo.json")))
        if prior.get("returncode") == 0:  # already finished in an earlier shard: carry forward
            shutil.copytree(prev, dest, dirs_exist_ok=True)
            print(f"skip {cfg} seed {seed}: finished earlier", flush=True)
            return 0
    os.makedirs(dest, exist_ok=True)
    if resumable:
        subprocess.run([sys.executable, os.path.join(here, "patch_resumable.py"),
                        os.path.join(wd, "grokking_experiments.py")], check=True)
        if prev and os.path.exists(os.path.join(prev, "ckpt.pt")):
            shutil.copy(os.path.join(prev, "ckpt.pt"), os.path.join(wd, "ckpt.pt"))
        if prev and os.path.exists(os.path.join(prev, "log.txt")):
            shutil.copy(os.path.join(prev, "log.txt"), os.path.join(dest, "log.txt"))
    env = dict(os.environ, GROK_CKPT=os.path.join(wd, "ckpt.pt"), GROK_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
    t0 = time.time()
    with open(os.path.join(dest, "log.txt"), "a" if resumable else "w") as log:
        p = subprocess.run([sys.executable, os.path.join(here, "launch.py"), wd] + args,
                           cwd=wd, env=env, stdout=log, stderr=subprocess.STDOUT)
    dt = time.time() - t0 + float(prior.get("runtime_s", 0))
    if p.returncode == 75:  # time budget hit: hand checkpoint to the next shard
        shutil.copy(os.path.join(wd, "ckpt.pt"), os.path.join(dest, "ckpt.pt"))
    logs = glob.glob(os.path.join(wd, "loggs", "*", "metrics.csv"))
    for f in logs:
        shutil.copy(f, os.path.join(dest, "metrics.csv"))
        shutil.copy(os.path.join(os.path.dirname(f), "args.json"), os.path.join(dest, "args.json"))
    txt = open(os.path.join(dest, "log.txt")).read()
    m = re.search(r"Test set: Average loss: (\S+), Accuracy: (\S+)", txt)
    info = dict(config=cfg, seed=seed, cmd_args=" ".join(args), returncode=p.returncode,
                runtime_s=round(dt, 1), threads=threads, parallel=par, torch=tv,
                final_eval_test_loss=float(m.group(1).rstrip(",")) if m else None,
                final_eval_test_acc_pct=float(m.group(2)) if m else None,
                job=job_id, github_run_id=os.environ.get("GITHUB_RUN_ID"),
                shards=int(prior.get("shards", 0)) + 1 if resumable else 1)
    json.dump(info, open(os.path.join(dest, "runinfo.json"), "w"), indent=2)
    shutil.rmtree(wd, ignore_errors=True)
    print(f"[{time.strftime('%H:%M:%S')}] done {cfg} seed {seed} rc={p.returncode} {dt:.0f}s acc={info['final_eval_test_acc_pct']}", flush=True)
    return p.returncode

with ThreadPoolExecutor(par) as ex:
    rcs = list(ex.map(run, job["runs"]))
print("return codes", rcs)
n_partial = sum(rc == 75 for rc in rcs)
print(f"partial (checkpointed, need another shard): {n_partial}")
sys.exit(1 if any(rc not in (0, 75) for rc in rcs) else 0)
