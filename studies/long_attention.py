"""What costs time in the attention of a long talk: choosing the blocks or looking at them? 512 new tokens after many."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, carry
from talk import copied
e = carry.Engine(gb=1.4); s = e.layers[3].self_attn; rng = np.random.default_rng(0); new = lambda L: mx.array(rng.normal(size=(1, L, 2048)).astype(np.float16)); y = new(512); mx.eval(y); st = e.fresh()[3]; at = 0
def clock(f, n=5):
    mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return 1000 * (time.perf_counter() - t) / n
for before in (4096, 12288, 30720, 61440):
    while at < before: mx.eval(s(new(2048), "causal", st, None), st.state); at += 2048
    c = lambda: copied([st])[0]; pick = lambda: [v for v in vars(s.indexer.select(y, c(), None)).values() if isinstance(v, mx.array)]
    print(f"after {before:6}: whole {clock(lambda: s(y, 'causal', c(), None)):6.1f} ms, choosing the blocks {clock(pick):6.1f} ms, growing the memory by a copy {clock(lambda: [mx.concatenate([a, a[..., :512, :]], axis=-2) for a in st.state[:3]]):5.1f} ms", flush=True)
