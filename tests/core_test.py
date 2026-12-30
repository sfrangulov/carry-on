"""The core against MLX: the same tokens, the same state; how far apart are the outputs?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import sys, time, copy, numpy as np, mlx.core as mx, json, os
import dream, core
from transformers import AutoTokenizer
e = dream.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path)
n0 = int(sys.argv[1]) if len(sys.argv) > 1 else 200; T = int(sys.argv[2]) if len(sys.argv) > 2 else 1; N = int(sys.argv[3]) if len(sys.argv) > 3 else 24
text = open("README.md").read() * 20; ids = tok.encode(text)[:n0 + N * T + 1]
st = e.fresh(); t = time.time(); e.read(ids[:n0], st); print(f"read {n0} in {time.time() - t:.1f} s")
c = core.Core(e); t = time.time(); c.begin(st, n0); print(f"state copied in {time.time() - t:.2f} s"); e.V.exact = True
for k in range(N):
    x = ids[n0 + k * T:n0 + (k + 1) * T]; t0 = time.perf_counter(); z = core.real(c.step(x)); t1 = time.perf_counter(); h, _ = e.step(x, st); y = np.array(e.logits(h)); t2 = time.perf_counter()
    p = lambda a: np.exp(a - a.max(-1, keepdims=True)) / np.exp(a - a.max(-1, keepdims=True)).sum(-1, keepdims=True)
    P, Q = p(y.astype(np.float64)), p(z.astype(np.float64)); kl = (P * (np.log(P + 1e-30) - np.log(Q + 1e-30))).sum(-1)
    if k < 6 or k == N - 1: print(k, f"core {1e3 * (t1 - t0):.0f} ms, mlx {1e3 * (t2 - t1):.0f} ms; top", z.argmax(-1).tolist(), y.argmax(-1).tolist(), "max diff", np.abs(z - y).max().round(3), "KL", np.round(kl, 5).tolist())
print(dict(zip(core.Core.STAT, c.stat.round(1).tolist())))
