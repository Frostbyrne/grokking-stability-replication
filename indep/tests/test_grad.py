"""Finite-difference gradient checks (float64) for the manual backprop.

Run: python -m pytest indep/tests/test_grad.py   (or: python indep/tests/test_grad.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import grok_np as G  # noqa: E402


def _setup(seed=0, n=64, scale=1.0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, G.P, n)
    b = rng.integers(0, G.P, n)
    y = (a + b) % G.P
    X = G.one_hot_inputs(a, b, dtype=np.float64)
    params = [p * scale for p in G.init_params(seed, dtype=np.float64)]
    return X, y, params


def _check(lossname, scale, n_probe=40, h=1e-4, tol=1e-5):
    X, y, params = _setup(scale=scale)
    lossf = G.LOSSES[lossname]

    def L(ps):
        return float(lossf(G.forward(ps, X)[0], y, np.float64)[0])

    logits, cache = G.forward(params, X)
    _, g, _ = lossf(logits, y, np.float64)
    grads = G.backward(params, cache, g)
    rng = np.random.default_rng(1)
    worst = 0.0
    for li, (p, gr) in enumerate(zip(params, grads)):
        # probe entries with non-negligible gradient plus random ones
        idx_big = np.argsort(-np.abs(gr).ravel())[: n_probe // 2]
        idx_rand = rng.choice(p.size, n_probe // 2, replace=False)
        for k in np.concatenate([idx_big, idx_rand]):
            old = p.flat[k]
            p.flat[k] = old + h
            lp = L(params)
            p.flat[k] = old - h
            lm = L(params)
            p.flat[k] = old
            fd = (lp - lm) / (2 * h)
            an = gr.flat[k]
            # mixed abs/rel error: FD roundoff ~1e-12 absolute at h=1e-4; gradients here are O(1e-3)
            err = abs(fd - an) / (abs(fd) + abs(an) + 1e-6)
            worst = max(worst, err)
    assert worst < tol, (lossname, scale, worst)
    return worst


def test_softmax_grad():
    for scale in (1.0, 3.0):
        _check("softmax", scale)


def test_stablemax_grad():
    # scale 3 => logits with both signs and larger magnitude (exercises both branches of s)
    for scale in (1.0, 3.0):
        _check("stablemax", scale)


def test_onehotpair_matches_dense():
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, G.P, 500), rng.integers(0, G.P, 500)
    Xd = G.one_hot_inputs(a, b, dtype=np.float64)
    Xs = G.OneHotPair(a, b)
    W = rng.normal(size=(200, 2 * G.P))
    dZ = rng.normal(size=(500, 200))
    assert np.allclose(Xs.matmul_wT(W), Xd @ W.T, rtol=0, atol=1e-12)
    assert np.allclose(Xs.grad_w(dZ), dZ.T @ Xd, rtol=0, atol=1e-10)


def test_orthograd():
    rng = np.random.default_rng(0)
    w = [rng.normal(size=(5, 7))]
    g = [rng.normal(size=(5, 7))]
    go = G.orthogonalize(w, g)[0]
    assert abs(np.sum(go * w[0])) < 1e-10
    assert abs(np.linalg.norm(go) - np.linalg.norm(g[0])) < 1e-10


def test_adam_matches_reference_formula():
    # one hand-computed Adam step (torch semantics) on a scalar
    p = [np.array([1.0])]
    opt = G.Adam(p, lr=0.1, beta1=0.9, beta2=0.99, eps=1e-8)
    opt.step(p, [np.array([0.5])])
    m = 0.1 * 0.5 / (1 - 0.9)
    v = 0.01 * 0.25 / (1 - 0.99)
    assert abs(p[0][0] - (1.0 - 0.1 * m / (np.sqrt(v) + 1e-8))) < 1e-12


if __name__ == "__main__":
    for name in ("softmax", "stablemax"):
        for s in (1.0, 3.0):
            print(name, s, "worst rel err", _check(name, s))
    test_orthograd()
    test_onehotpair_matches_dense()
    test_adam_matches_reference_formula()
    print("all gradient checks passed")
