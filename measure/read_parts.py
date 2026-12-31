"""Where reading spends its time: the parts of one recurrent and one attention layer, 2,048 tokens at once, by MLX."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, carry
e = carry.Engine(gb=1.4); V = e.V; T = 2048; rng = np.random.default_rng(0); ids = rng.integers(1000, 200000, T); h0 = mx.tile(e.embed(ids[None]), (1, 1, 4)); mx.eval(h0); p = e.pool
def clock(name, f, n=4):
    mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    ms = 1000 * (time.perf_counter() - t) / n; print(f"{ms:7.1f} ms  {name}", flush=True); return ms
for i in (2, 3):
    l = e.layers[i]; p.load(i, 0); st = e.fresh(); warm = l.linear_attn if l.is_linear else l.self_attn; hc = l.attn_hyper_connection; print("layer", i, "recurrent" if l.is_linear else "attention")
    x, hh, w = hc(h0); mx.eval(x, hh, w); l.mlp.switch_mlp._belt = 0; l.mlp.switch_mlp._seen = []
    a = clock("hyper-connection (twice a layer)", lambda: hc(h0)); b = clock("recurrent part" if l.is_linear else "attention", (lambda: warm(x, None, e.fresh()[i])) if l.is_linear else (lambda: l.self_attn(x, "causal", e.fresh()[i], None))); m = l.mlp
    c = clock("experts and router", lambda: m(x)); g = mx.softmax(m.gate(x), axis=-1); idx = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]; mx.eval(idx); clock("  of it 8 experts", lambda: p.belts[0](x, idx)); clock("  of it the shared expert", lambda: m.shared_expert(x))
    if l.is_linear: q = l.linear_attn; clock("  of the recurrent: 4 products in", lambda: (q.in_proj_qkv(x), q.in_proj_z(x), q.in_proj_a(x), q.in_proj_b(x)))
    clock("whole layer", lambda: l(h0, mx.array(ids[None]), None if l.is_linear else "causal", e.fresh()[i], None)); print(f"{2 * a + b + c:7.1f} ms  sum")
