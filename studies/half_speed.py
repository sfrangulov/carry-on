"""Is float16 quicker than bfloat16 on this GPU? The M2 has no bfloat16 in hardware. The same products as in reading, 2,048 tokens."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, mlx.nn as nn, dream
e = dream.Engine(gb=1.4); T = 2048; p = e.pool; p.load(2, 0); rng = np.random.default_rng(0); x = mx.array(rng.normal(size=(1, T, 2048)).astype(np.float32)); idx = mx.array(np.stack([rng.permutation(256)[:8] for _ in range(T)])[None].astype(np.uint32))
def clock(f, n=5):
    mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return 1000 * (time.perf_counter() - t) / n
def cast(m, t): m.update(nn.utils.tree_map(lambda a: a.astype(t) if a.dtype in (mx.bfloat16, mx.float16) else a, m.parameters())); mx.eval(m.parameters())
q = e.layers[2].linear_attn; s = e.layers[3].self_attn
for t in (mx.bfloat16, mx.float16, mx.float32):
    y = x.astype(t); mx.eval(y); cast(p.belts[0], t); cast(q, t); cast(s, t)
    print(f"{str(t):20} experts {clock(lambda: p.belts[0](y, idx)):6.1f} ms | big product {clock(lambda: q.in_proj_qkv(y)):6.1f} ms | recurrent part {clock(lambda: q(y, None, e.fresh()[2])):6.1f} ms | attention {clock(lambda: s(y, 'causal', e.fresh()[3], None)):6.1f} ms", flush=True)
