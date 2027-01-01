"""one.py LAYERS: our products for reading (rows.py) against MLX's on a real text: time, with everything that belongs to it, and bits."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import time, numpy as np, mlx.core as mx, carry, rows
from transformers import AutoTokenizer
L = tuple(map(int, sys.argv[1].split(","))); e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("core/core.mm").read())[:2048]; seen = {}; call = carry.Switch.__call__
def spy(s, x, i, *a, **k):
    if s._layer in L: seen[s._layer] = mx.contiguous(x), mx.contiguous(i); mx.eval(seen[s._layer])
    return call(s, x, i, *a, **k)
carry.Switch.__call__ = spy; e.read(ids, e.fresh()); carry.Switch.__call__ = call
def best(*fs, k=10):   # in turns
    b = [[] for _ in fs]
    for f in fs: mx.eval(f())
    for _ in range(k):
        for f, r in zip(fs, b): t = time.perf_counter(); mx.eval(f()); r.append(1e3 * (time.perf_counter() - t))
    return [min(r) for r in b]
def show(name, work, a, b): t = best(a, b); print(f"{name:38} MLX {t[0]:5.2f} ms, {work / t[0] / 1e9:.2f} TFLOPS | ours {t[1]:5.2f} ms, {work / t[1] / 1e9:.2f} | {t[0] / t[1]:.2f} times | same bits {100 * (a() == b()).mean().item():.3f}%", flush=True)
for l in L:
    e.pool.load(l, 0); g = e.pool.belts[0]; X, I = seen[l]
    for w in (101, 300, 512, 1000, 2048): x, i = mx.contiguous(X[:, :w]), mx.contiguous(I[:, :w]); mx.eval(x, i); show(f"layer {l}, experts, {w} tokens", w * 8 * 6 * 2048 * 512, lambda: g(x, i), lambda: rows.experts(x, i, g))
