"""Which part of the attention is slow in half? 2,048 tokens."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, carry
rng = np.random.default_rng(0)
def clock(f, n=5):
    mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return 1000 * (time.perf_counter() - t) / n
for t in (mx.float16, mx.float32):
    a = [mx.array(rng.normal(size=s).astype(np.float32)).astype(t) for s in ((1, 16, 2048, 256), (1, 2, 2048, 256), (1, 2, 2048, 256))]; mx.eval(a); x = mx.array(rng.normal(size=(1, 2048, 640)).astype(np.float32)).astype(t); mx.eval(x)
    print(t, f"attention itself {clock(lambda: mx.fast.scaled_dot_product_attention(*a, scale=1/16, mask='causal')):.1f} ms, rope {clock(lambda: mx.fast.rope(a[0], 256, traditional=False, base=1e7, scale=1.0, offset=0)):.1f} ms")
    e = carry.Engine(gb=1.4); s = e.layers[3].self_attn; y = mx.array(rng.normal(size=(1, 2048, 2048)).astype(np.float32)).astype(t); mx.eval(y)
    print("   whole", f"{clock(lambda: s(y, 'causal', e.fresh()[3], None)):.1f}", "indexer", f"{clock(lambda: [v for v in [getattr(s.indexer.select(y, e.fresh()[3], None), 'selected_blocks', None)] if v is not None] or [mx.zeros(1)]):.1f}", "q,k,v", f"{clock(lambda: (s.q_proj(y), s.k_proj(y), s.v_proj(y))):.1f}"); e.close()
