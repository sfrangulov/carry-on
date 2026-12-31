"""read_ops.py [TOKENS]: every operation of a recurrent layer and of an attention layer while reading, by itself, in ms for a chunk."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, mlx.nn as nn, carry
from mlx_vlm.models.qwen4_exp import language as L
from mlx_vlm.models.qwen3_5 import gated_delta
T = int(sys.argv[1]) if len(sys.argv) > 1 else 512; e = carry.Engine(gb=1.4); rng = np.random.default_rng(0); r = lambda *s: mx.array(rng.normal(size=s).astype(np.float16)); l, a = e.layers[2], e.layers[3]; h, x = r(1, T, 8192), r(1, T, 2048); mx.eval(h, x); inv = L._row_invariant_quantized_projection
def ms(f, n=12):
    mx.eval(f()); mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return 1000 * (time.perf_counter() - t) / n
c = l.attn_hyper_connection; act, mixs, injg = L._qwen4_hyper_pointwise(4, 2048); normed = c.hc_norm(h); d = c.input_mix_weight_down(normed); up = c.input_mix_weight_up(d); g = l.linear_attn; qkv = g.in_proj_qkv(x); z = g.in_proj_z(x); b, al = g._project_gates(x); ci = mx.concatenate([mx.zeros((1, 3, 8192), mx.float16), qkv], axis=1); co = nn.silu(g.conv1d(ci)); q, k, v = [t.reshape(1, T, n, 128) for t, n in zip(mx.split(co, [2048, 4096], -1), (16, 16, 32))]; q, k = g._normalize_qk(q, k); o = gated_delta.gated_delta_update(q, k, v, al, b, g.A_log, g.dt_bias)[0]; w = injg(inv(c.block_inject_weight, normed)); mx.eval(normed, d, up, qkv, z, b, al, co, q, k, v, o, w); m = l.mlp; m.switch_mlp._belt = 0; e.pool.load(2, 0)
rows = {"hyper: norm": lambda: c.hc_norm(h), "hyper: down": lambda: c.input_mix_weight_down(normed), "hyper: up": lambda: c.input_mix_weight_up(act(d)), "hyper: mix": lambda: mixs(up, normed), "hyper: injection gate (invariant)": lambda: inv(c.block_inject_weight, normed), "same, the plain product": lambda: c.block_inject_weight(normed), "hyper: add the branch": lambda: h + (x[..., None, :] * w[..., None]).reshape(*h.shape),
        "rec: qkv": lambda: g.in_proj_qkv(x), "rec: z": lambda: g.in_proj_z(x), "rec: gates a, b (invariant)": lambda: g._project_gates(x), "same, the plain product ": lambda: (g.in_proj_b(x), g.in_proj_a(x)), "rec: convolution": lambda: nn.silu(g.conv1d(ci)), "rec: unit length": lambda: g._normalize_qk(q, k), "rec: scan": lambda: gated_delta.gated_delta_update(q, k, v, al, b, g.A_log, g.dt_bias), "rec: norm and gate": lambda: g.norm(o, z.reshape(1, T, 32, 128)), "rec: out": lambda: g.out_proj(z),
        "experts: router": lambda: m.gate(x), "experts: shared": lambda: m.shared_expert(x), "experts: gate of the shared (invariant)": lambda: inv(m.shared_expert_gate, x), "experts: all": lambda: m(x), "whole hyper-connection": lambda: c(h), "whole recurrent": lambda: g(x), "whole layer": lambda: l(h, None, None, None, None), "whole attention": lambda: a.self_attn(x, mask="causal", cache=None, position_ids=None)}
for n, f in rows.items(): print(f"{n:42} {ms(f):6.2f}", flush=True)
