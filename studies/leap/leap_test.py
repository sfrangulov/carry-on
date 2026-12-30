"""leap_test.py: the leap against the step by step kernel: both against float64, and the time, 512 tokens."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import time, numpy as np, mlx.core as mx, leap
rng = np.random.default_rng(0); T = 512; norm = lambda a: a / np.sqrt((a * a).sum(-1, keepdims=True) + 1e-6)
walk = np.cumsum(rng.normal(size=(T, 16, 128)), 0) * .15 + rng.normal(size=(T, 16, 128)); k = norm(walk).astype(np.float16); q = (norm(walk + rng.normal(size=walk.shape)) / 128 ** .5).astype(np.float16); v = rng.normal(size=(T, 32, 128)).astype(np.float16)
g = np.exp(-np.exp(rng.normal(-3, 2, size=(T, 32)))).astype(np.float32); b = (1 / (1 + np.exp(-rng.normal(0, 2, size=(T, 32))))).astype(np.float32); S0 = (rng.normal(size=(32, 128, 128)) * .3).astype(np.float32)
S = S0.astype(np.float64); y = np.zeros((T, 32, 128)); K, Q = (np.repeat(a.astype(np.float64), 2, axis=1) for a in (k, q))
for t in range(T): S *= g[t][:, None, None]; e = (v[t] - np.einsum("hvk,hk->hv", S, K[t])) * b[t][:, None]; S += e[..., None] * K[t][:, None]; y[t] = np.einsum("hvk,hk->hv", S, Q[t])
a = [mx.array(x)[None] for x in (q, k, v, g, b, S0)]; mx.eval(a); err = lambda x, r: np.sqrt(((np.array(x[0].astype(mx.float32)).astype(np.float64) - r) ** 2).mean() / (r ** 2).mean())
for name, f in (("step by step", leap._old), ("leap", leap.kernel)):
    o = f(*a); mx.eval(o); t = time.perf_counter()
    for _ in range(10): mx.eval(f(*a))
    print(f"{name:12} {100 * (time.perf_counter() - t):6.2f} ms for {T} tokens | error of the outputs {err(o[0], y):.1e}, of the state {err(o[1], S):.1e}", flush=True)
