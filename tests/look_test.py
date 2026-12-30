"""look_test.py: our sparse attention against the one of mlx-vlm and against float64, and what each costs, after 4,000 to 61,000 tokens."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx
from look import best, look
from mlx_vlm.models.qwen4_exp.qsa_kernel import qsa_sparse_attention as theirs
rng = np.random.default_rng(0); T = 512; r = lambda *s: mx.array(rng.normal(size=s).astype(np.float16)); bad = 0
def ms(f, n=5):
    mx.eval(f()); b = 9e9
    for _ in range(n): t = time.perf_counter(); mx.eval(f()); b = min(b, time.perf_counter() - t)
    return 1000 * b
for before in (1000, 4096, 30720, 61440):
    n = before + T; room = n + 300; q, K, V = r(1, 16, T, 256), r(1, 2, room, 256), r(1, 2, room, 256); k, v = K[:, :, :n], V[:, :, :n]; ends = np.arange(before + 1, n + 1); pick = np.full((T, 512), -1)
    for t in range(T): c = ends[t] // 4; pick[t, :min(c, 512)] = rng.choice(c, min(c, 512), replace=False)
    b, e = mx.array(pick[None].astype(np.int32)), mx.array(ends[None].astype(np.int32)); mx.eval(q, K, V, b, e); old = lambda: theirs(q, k, v, b, e, scale=1 / 16, block_size=4)
    a, o = np.array(old()).astype(np.float64), {g: np.array(look(q, k, v, b, e, 1 / 16, g)).astype(np.float64) for g in (2, 4, 8)}; errs = []
    for t in (0, 1, 2, 3, 300):
        p = np.concatenate([(x * 4 + np.arange(4)) for x in pick[t] if x >= 0] + [np.arange(ends[t] // 4 * 4, ends[t])]).astype(int)
        for h in (0, 7, 8, 15): Q, kk, vv = (np.array(x).astype(np.float64) for x in (q[0, h, t], K[0, h // 8], V[0, h // 8])); s = kk[p] @ Q / 16; s = np.exp(s - s.max()); y = (s / s.sum()) @ vv[p]; errs.append([np.abs(z[0, h, t] - y).max() for z in (a, *o.values())])
    w = np.max(errs, 0); bad += w[1:].max() > 2e-3; print(f"after {before:6}: theirs {ms(old):6.1f} ms, ours", {g: round(ms(lambda: look(q, k, v, b, e, 1 / 16, g)), 1) for g in o}, "ms by simdgroups | worst error against float64: theirs, ours", w.round(5), flush=True)
def sets(a, s, ends):   # the same 512 values, no block twice, none from the future; which of two equal ones wins does not matter
    for t in range(0, T, 7): n = ends[t] // 4; p = a[t][a[t] >= 0]; yield len(set(p)) == len(p) == min(n, 512) and (p < n).all() and np.array_equal(np.sort(s[t][p]), np.sort(s[t][:n])[-512:])
for n, kind in ((300, "few"), (4000, "random"), (15000, "random"), (15000, "many equal")):
    s = np.maximum(rng.normal(size=(T, n)), 0).astype(np.float32); s = np.round(s * 4) / 4 if kind == "many equal" else s; ends = np.arange(4 * n - T + 1, 4 * n + 1); S, E = mx.array(s), mx.array(ends.astype(np.int32)); mx.eval(S, E); good = all(sets(np.array(best(S, E)), s, ends)); bad += not good
    print(f"best 512 of {n:5} blocks, {kind:10}: right {good}, ours {ms(lambda: best(S, E)):.1f} ms, by sorting {ms(lambda: mx.argpartition(S, kth=-min(n, 512), axis=-1)):.1f} ms", flush=True)
sys.exit(bool(bad))
