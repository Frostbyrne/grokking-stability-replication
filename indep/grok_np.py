"""From-scratch NumPy replication of the MLP experiments in
"Grokking at the Edge of Numerical Stability" (Prieto et al., ICLR 2025).

No torch. Bias-free MLP 226-200-200-113 (ReLU), manual backprop, Adam with
configurable eps (PyTorch update rule), softmax / StableMax cross-entropy
evaluated in a configurable dtype, optional "perp-Grad" (gradient projected
orthogonal to the weights, per parameter tensor, rescaled to the original
gradient norm), full-batch training.

Usage: python grok_np.py --out results/c1_f32/seed0.csv --seed 0 --epochs 20000 \
           --lr 5e-4 --eps 1e-30 --ce-dtype float32 --loss softmax
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

P = 113
DTYPES = {"float16": np.float16, "float32": np.float32, "float64": np.float64}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def make_data(op, train_frac, seed, p=P):
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    a = a.ravel()
    b = b.ravel()
    if op == "add_mod":
        y = (a + b) % p
    elif op == "product_mod":
        y = (a * b) % p
    else:
        raise ValueError(op)
    rng = np.random.default_rng(10_000 + seed)
    perm = rng.permutation(p * p)
    n_tr = int(train_frac * p * p)
    tr, te = perm[:n_tr], perm[n_tr:]
    return (a[tr], b[tr], y[tr]), (a[te], b[te], y[te])


def one_hot_inputs(a, b, p=P, dtype=np.float32):
    X = np.zeros((len(a), 2 * p), dtype=dtype)
    X[np.arange(len(a)), a] = 1
    X[np.arange(len(a)), p + b] = 1
    return X


# ----------------------------------------------------------------------------
# model: bias-free MLP, weights stored PyTorch-style as (out, in)
# ----------------------------------------------------------------------------
def init_params(seed, sizes=(2 * P, 200, 200, P), dtype=np.float32):
    # PyTorch nn.Linear default: kaiming_uniform_(a=sqrt(5)) => U(-1/sqrt(fan_in), 1/sqrt(fan_in))
    rng = np.random.default_rng(seed)
    params = []
    for fin, fout in zip(sizes[:-1], sizes[1:]):
        bound = 1.0 / np.sqrt(fin)
        params.append(rng.uniform(-bound, bound, size=(fout, fin)).astype(dtype))
    return params


class OneHotPair:
    """Two-hot input (one-hot a ++ one-hot b) stored as indices.

    X @ W1.T is computed as W1[:, a] + W1[:, P+b] (bit-identical to the dense
    product: each output is a single rounded sum of two nonzero terms), and the
    weight gradient dZ1.T @ X as per-index segment sums (summation order differs
    from a dense GEMM only at the float-rounding level)."""

    def __init__(self, a, b, p=P):
        self.a, self.b, self.p, self.n = np.asarray(a), np.asarray(b), p, len(a)
        self._seg = []
        for idx in (self.a, self.b):
            order = np.argsort(idx, kind="stable")
            vals, starts = np.unique(idx[order], return_index=True)
            self._seg.append((order, vals, starts))

    def matmul_wT(self, W):  # X @ W.T
        WT = W.T
        return WT[self.a] + WT[self.p + self.b]

    def grad_w(self, dZ):  # dZ.T @ X, shape (out, 2p)
        G = np.zeros((dZ.shape[1], 2 * self.p), dtype=dZ.dtype)
        for k, (order, vals, starts) in enumerate(self._seg):
            G[:, k * self.p + vals] = np.add.reduceat(dZ[order], starts, axis=0).T
        return G


def forward(params, X):
    """Returns logits and cache. X: OneHotPair or dense (N, 226) array."""
    W1, W2, W3 = params
    Z1 = X.matmul_wT(W1) if isinstance(X, OneHotPair) else X @ W1.T
    H1 = np.maximum(Z1, 0)
    Z2 = H1 @ W2.T
    H2 = np.maximum(Z2, 0)
    Z3 = H2 @ W3.T
    return Z3, (X, Z1, H1, Z2, H2)


def backward(params, cache, dZ3):
    W1, W2, W3 = params
    X, Z1, H1, Z2, H2 = cache
    dZ3 = dZ3.astype(W3.dtype, copy=False)
    dW3 = dZ3.T @ H2
    dH2 = dZ3 @ W3
    dZ2 = dH2 * (Z2 > 0)
    dW2 = dZ2.T @ H1
    dH1 = dZ2 @ W2
    dZ1 = dH1 * (Z1 > 0)
    dW1 = X.grad_w(dZ1) if isinstance(X, OneHotPair) else dZ1.T @ X
    return [dW1, dW2, dW3]


# ----------------------------------------------------------------------------
# losses: return (mean loss, dlogits in model dtype, per-sample diagnostics)
# All arithmetic is done in `dt` (the "cross-entropy dtype"), mirroring
# logits.to(dt) -> loss -> backward -> grad cast back to the model dtype.
# ----------------------------------------------------------------------------
def softmax_ce(logits, y, dt):
    N = logits.shape[0]
    z = logits.astype(dt)
    m = z.max(axis=1, keepdims=True)
    zo = z - m
    e = np.exp(zo)
    sumexp = e.sum(axis=1, keepdims=True, dtype=dt)
    logp = zo - np.log(sumexp)
    lp_y = logp[np.arange(N), y]
    loss = -lp_y.mean(dtype=dt)
    # backward of -mean(gather(log_softmax)):  g = softmax*c - onehot*c,  c = 1/N
    c = dt(1.0) / dt(N)
    g = np.exp(logp) * c
    g[np.arange(N), y] -= c
    diag = {
        # Eq. 2 of the paper / upstream logger: sum of exponentials rounds to exactly 1
        # (after max-subtraction), i.e. it equals e^{z_max}.
        "sc_sum1": float(np.mean(sumexp[:, 0] == 1)),
        # correct-class gradient exactly zero in the loss dtype
        "sc_grad0": float(np.mean(g[np.arange(N), y] == 0)),
        # per-sample loss exactly zero
        "zero_loss": float(np.mean(lp_y == 0)),
    }
    return loss, g, diag


def stablemax_s(x, dt):
    # s(x) = x+1 (x>=0), 1/(1-x) (x<0). (Upstream adds 1e-30 in the denominator;
    # it is irrelevant in float64 since 1-x >= 1.)
    neg = x < 0
    s = np.where(neg, 1.0 / (1.0 - np.where(neg, x, 0)), x + 1).astype(dt)
    ds = np.where(neg, s * s, 1).astype(dt)  # s'(x)
    return s, ds


def stablemax_ce(logits, y, dt):
    N = logits.shape[0]
    z = logits.astype(dt)
    s, ds = stablemax_s(z, dt)
    S = s.sum(axis=1, keepdims=True, dtype=dt)
    s_y = s[np.arange(N), y]
    lp_y = np.log(s_y / S[:, 0])
    loss = -lp_y.mean(dtype=dt)
    c = dt(1.0) / dt(N)
    # d/dz_i [-log s_y + log S] = ds_i/S - [i==y] ds_y/s_y
    g = (ds / S) * c
    g[np.arange(N), y] -= (ds[np.arange(N), y] / s_y) * c
    diag = {"sc_sum1": float("nan"), "sc_grad0": float(np.mean(g[np.arange(N), y] == 0)),
            "zero_loss": float(np.mean(lp_y == 0))}
    return loss, g, diag


LOSSES = {"softmax": softmax_ce, "stablemax": stablemax_ce}


# ----------------------------------------------------------------------------
# optimizer
# ----------------------------------------------------------------------------
def orthogonalize(params, grads):
    """Per tensor: g_perp = g - (w.g / (w.w + 1e-30)) w, rescaled to ||g||."""
    out = []
    for w, g in zip(params, grads):
        wf, gf = w.ravel(), g.ravel()
        proj = np.dot(wf, gf) / (np.dot(wf, wf) + w.dtype.type(1e-30))
        go = gf - proj * wf
        go = go * (np.linalg.norm(gf) / (np.linalg.norm(go) + w.dtype.type(1e-30)))
        out.append(go.reshape(g.shape).astype(w.dtype, copy=False))
    return out


class Adam:
    """torch.optim.Adam/AdamW (weight_decay=0) update rule, computed in param dtype."""

    def __init__(self, params, lr, beta1=0.9, beta2=0.99, eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t
        bc2 = 1 - self.b2 ** self.t
        step_size = self.lr / bc1
        sqrt_bc2 = np.sqrt(bc2)
        for i, (p, g) in enumerate(zip(params, grads)):
            dt = p.dtype.type
            if self.wd:
                p *= dt(1 - self.lr * self.wd)
            self.m[i] *= dt(self.b1)
            self.m[i] += dt(1 - self.b1) * g
            self.v[i] *= dt(self.b2)
            self.v[i] += dt(1 - self.b2) * (g * g)
            denom = np.sqrt(self.v[i]) / dt(sqrt_bc2) + dt(self.eps)
            p -= dt(step_size) * (self.m[i] / denom)


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def flat(ts):
    return np.concatenate([t.ravel().astype(np.float64) for t in ts])


FIELDS = ["epoch", "train_loss", "test_loss", "train_acc", "test_acc", "sc_sum1", "sc_grad0",
          "zero_loss", "w_norm", "w3_norm", "grad_norm", "cos_neggrad_w", "cos_neggrad_w3",
          "cos_update_w", "cos_update_w3", "logit_absmax", "elapsed_s"]


def train(args):
    dt = DTYPES[args.ce_dtype]
    lossf = LOSSES[args.loss]
    (atr, btr, ytr), (ate, bte, yte) = make_data(args.op, args.train_frac, args.seed)
    Xtr, Xte = OneHotPair(atr, btr), OneHotPair(ate, bte)
    params = init_params(args.seed)
    opt = Adam(params, args.lr, 0.9, args.beta2, args.eps, args.weight_decay)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = vars(args).copy()
    meta.update(n_train=len(ytr), n_test=len(yte))
    with open(args.out.replace(".csv", ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    fh = open(args.out, "w", newline="")
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    wr.writeheader()
    t0 = time.time()
    hit_since = None
    for epoch in range(args.epochs + 1):
        logits, cache = forward(params, Xtr)
        loss, g, diag = lossf(logits, ytr, dt)
        grads = backward(params, cache, g)
        if args.orthograd:
            grads_used = orthogonalize(params, grads)
        else:
            grads_used = grads
        log = (epoch % args.log_every == 0) or epoch == args.epochs
        if log:
            old = [p.copy() for p in params]
        if epoch < args.epochs:
            opt.step(params, grads_used)
        if log:
            te_logits, _ = forward(old, Xte)
            te_loss, _, _ = lossf(te_logits, yte, dt)
            wf, gf = flat(old), flat(grads)
            upd = flat(params) - wf if epoch < args.epochs else np.zeros_like(wf)
            n3 = old[2].size
            row = dict(
                epoch=epoch, train_loss=float(loss), test_loss=float(te_loss),
                train_acc=float(np.mean(logits.argmax(1) == ytr)),
                test_acc=float(np.mean(te_logits.argmax(1) == yte)),
                sc_sum1=diag["sc_sum1"], sc_grad0=diag["sc_grad0"], zero_loss=diag["zero_loss"],
                w_norm=float(np.linalg.norm(wf)), w3_norm=float(np.linalg.norm(wf[-n3:])),
                grad_norm=float(np.linalg.norm(gf)),
                cos_neggrad_w=cos(-gf, wf), cos_neggrad_w3=cos(-gf[-n3:], wf[-n3:]),
                cos_update_w=cos(upd, wf), cos_update_w3=cos(upd[-n3:], wf[-n3:]),
                logit_absmax=float(np.abs(logits).max()), elapsed_s=round(time.time() - t0, 1))
            wr.writerow(row)
            fh.flush()
            if not np.all(np.isfinite(wf)):
                print("non-finite weights; stopping", file=sys.stderr)
                break
            # optional early stop (used only to save compute; reported in RESULTS.md):
            # stop once test acc has stayed >= stop_test_acc for stop_patience epochs
            if args.stop_test_acc is not None:
                if row["test_acc"] >= args.stop_test_acc:
                    if hit_since is None:
                        hit_since = epoch
                    elif epoch - hit_since >= args.stop_patience:
                        break
                else:
                    hit_since = None
    fh.close()


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--op", default="add_mod", choices=["add_mod", "product_mod"])
    ap.add_argument("--train-frac", type=float, default=0.4)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--eps", type=float, default=1e-25)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--loss", default="softmax", choices=list(LOSSES))
    ap.add_argument("--ce-dtype", default="float32", choices=list(DTYPES))
    ap.add_argument("--orthograd", action="store_true")
    ap.add_argument("--stop-test-acc", type=float, default=None)
    ap.add_argument("--stop-patience", type=int, default=1000)
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse())
