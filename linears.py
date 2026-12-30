"""linears.py: 4-bit products for blocks of T tokens: mlx-vlm's exact kernel, the same cut into pieces of 3 and 2, MLX's own product. Same bits or not?"""
import time, numpy as np, mlx.core as mx, mlx.nn as nn, dream
e = dream.Engine(gb=2, draft=None); V = e.V; l = e.layers[4]
def ms(f, n=30):
    mx.eval([f() for _ in range(2)]); r = []
    for _ in range(5): t = time.perf_counter(); mx.eval([f() for _ in range(n)]); r.append((time.perf_counter() - t) / n * 1000)
    return np.median(r)
CUT = {1: [1], 2: [2], 3: [3], 4: [2, 2], 5: [3, 2], 6: [3, 3], 7: [3, 2, 2], 8: [3, 3, 2]}
def cut(q, x):
    a, out = 0, []
    for k in CUT[x.shape[1]]: out.append(V._linear(q, x[:, a:a + k])); a += k
    return mx.concatenate(out, axis=1)
def rows(q, x): return mx.quantized_matmul(x[:, :, None], q.weight, q.scales, q.biases, transpose=True, group_size=q.group_size, bits=q.bits)[:, :, 0]
for name, q in (("in_proj_qkv 2048>8192", l.linear_attn.in_proj_qkv), ("hc down 8192>256", l.mlp_hyper_connection.input_mix_weight_down), ("hc up 256>8192", l.mlp_hyper_connection.input_mix_weight_up), ("gate 8 bits", l.mlp.gate), ("head", e.lm.lm_head)):
    k = q.weight.shape[1] * 32 // q.bits; X = mx.random.normal((1, 8, k)).astype(mx.bfloat16); mx.eval(X); one = mx.concatenate([V._linear(q, X[:, j:j + 1]) for j in range(8)], axis=1); mx.eval(one); n = 4 if name == "head" else 30
    for way, f in (("exact", lambda x: V._linear(q, x)), ("pieces", lambda x: cut(q, x)), ("row by row", lambda x: rows(q, x)), ("MLX", lambda x: q(x))):
        same = all(mx.array_equal(f(X[:, :T]), one[:, :T]).item() for T in (2, 3, 4, 5, 8)); print(f"{name:22} {way:10} " + "".join(f"{ms(lambda: f(X[:, :T]), n):8.3f}" for T in (1, 2, 3, 4, 5, 6, 8)), "same bits" if same else "other bits", flush=True)
