"""Make a COPY of upstream grokking_experiments.py resumable (only used by the
<30-min-job workflow). Changes: (1) if $GROK_CKPT exists, restore model,
optimizer, logger dataframe, saved checkpoints, python/torch RNG state and the
epoch counter before the loop; (2) after each epoch, if $GROK_TIME_BUDGET
seconds have elapsed and epochs remain, save all of that to $GROK_CKPT and exit
75. Training math is unchanged; RNG state is carried over, so a chained run
should continue the same trajectory as an unbroken run.
Usage: python patch_resumable.py <path/to/grokking_experiments.py>
"""
import sys
p = sys.argv[1]
s = open(p).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, f"patch anchor not found exactly once: {old!r}"
    s = s.replace(old, new)

rep("model.to(device).to(train_dtype)\nfor epoch in range(args.num_epochs):",
"""model.to(device).to(train_dtype)
import sys as _sys
_CKPT = os.environ.get("GROK_CKPT", "ckpt.pt")
_BUDGET = float(os.environ.get("GROK_TIME_BUDGET", "inf"))
_T0 = time.time()
_opt = getattr(optimizer, "base_optimizer", optimizer)
_start_epoch = 0
if os.path.exists(_CKPT):
    _c = torch.load(_CKPT, weights_only=False)
    model.load_state_dict(_c["model"]); _opt.load_state_dict(_c["opt"])
    logger.metrics_df = _c["metrics_df"]; saved_models.update(_c["saved_models"])
    torch.set_rng_state(_c["torch_rng"]); random.setstate(_c["py_rng"])
    _start_epoch = _c["next_epoch"]
    print(f"RESUMED from {_CKPT} at epoch {_start_epoch}", flush=True)
for epoch in range(_start_epoch, args.num_epochs):""")

rep("        start_time = time.time()\n\nmodel.eval().to('cpu')",
"""        start_time = time.time()

    if time.time() - _T0 > _BUDGET and epoch + 1 < args.num_epochs:
        torch.save(dict(model=model.state_dict(), opt=_opt.state_dict(), metrics_df=logger.metrics_df,
                        saved_models=saved_models, torch_rng=torch.get_rng_state(), py_rng=random.getstate(),
                        next_epoch=epoch + 1), _CKPT)
        print(f"CHECKPOINTED at next_epoch={epoch + 1}", flush=True)
        _sys.exit(75)

model.eval().to('cpu')""")
open(p, "w").write(s)
print("patched", p)
