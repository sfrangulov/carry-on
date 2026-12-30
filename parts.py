"""parts.py: where the time of a pass goes, by part of a layer and size of the block. Everything is in memory."""
import time, numpy as np, mlx.core as mx, dream
e = dream.Engine(gb=2.5, draft=None); V = e.V; st = e.fresh(); e.read(np.arange(5000, 5050), st)
def ms(f, n=24):
    mx.eval([f() for _ in range(2)]); r = []
    for _ in range(5): t = time.perf_counter(); mx.eval([f() for _ in range(n)]); r.append((time.perf_counter() - t) / n * 1000)
    return np.median(r)
def fork(i): c = e.fresh()[i]; c.state = list(st[i].state); return c
slots = np.arange(EX := 8)
print("ms for one layer     " + "".join(f"{T:>8}" for T in (1, 2, 3, 4, 5, 6, 8)))
rows = {}
for T in (1, 2, 3, 4, 5, 6, 8):
    h = mx.random.normal((1, T, 8192)).astype(mx.bfloat16); x = mx.random.normal((1, T, 2048)).astype(mx.bfloat16); mx.eval(h, x); l, f = e.layers[4], e.layers[3]; m = "causal" if T > 1 else None
    idx = mx.array(np.random.default_rng(0).integers(0, 700, (1, T, 8))); z = mx.random.normal((1, T, 8, 2048)).astype(mx.bfloat16); mx.eval(idx, z)
    P = {"hyper-connection": lambda: V._hyper_connection(l.attn_hyper_connection, h)[0], "recurrent layer": lambda: V._gated_delta(l.linear_attn, x, None, fork(4)), "attention": lambda: V._qsa_attention(f.self_attn, x, fork(3), None, m),
         "router (8 bits)": lambda: V._linear(l.mlp.gate, x), "shared expert": lambda: V._feed_forward(l.mlp.shared_expert, x), "8 experts, mlx-vlm": lambda: e.pool.all(x, idx),
         "8 experts, plain": lambda: V._switch_glu(e.pool.all, x, idx), "output head": lambda: V._linear(e.lm.lm_head, x)}
    for k, g in P.items(): rows.setdefault(k, []).append(ms(g))
for k, r in rows.items(): print(f"{k:20} " + "".join(f"{v:8.2f}" for v in r))
