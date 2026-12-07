"""Run the authors' grokking_experiments.py unmodified, but with a controllable
torch thread count. Upstream hard-codes torch.set_num_threads(5); we pin the
thread count to $GROK_THREADS (so several runs can share a 4-vCPU runner) by
making later set_num_threads calls no-ops. Nothing else is changed.
Usage: python launch.py <upstream_dir> [grokking_experiments.py args...]
"""
import os, runpy, sys
import torch

n = int(os.environ.get("GROK_THREADS", "1"))
torch.set_num_threads(n)
torch.set_num_threads = lambda *_a, **_k: None  # neutralise upstream's set_num_threads(5)

updir = os.path.abspath(sys.argv[1])
sys.path.insert(0, updir)
sys.argv = [os.path.join(updir, "grokking_experiments.py")] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
