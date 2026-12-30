"""Unpack the weights of a layer once and multiply plainly, or multiply by the packed ones every time? Shapes of the model, 512 and 2,048 tokens."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, dream
e = dream.Engine(gb=1.4); e.pool.load(2, 0); rng = np.random.default_rng(0); l, a = e.layers[2], e.layers[3]
def clock(f, n=8):
    mx.eval(f()); t = time.perf_counter()
    for _ in range(n): mx.eval(f())
    return 1000 * (time.perf_counter() - t) / n
un = lambda q: mx.dequantize(q.weight, q.scales, q.biases, group_size=64, bits=q.bits).astype(mx.float16)
for T in (512, 2048):
    packed = plain = opened = 0
    for name, q in (("recurrent in qkv", l.linear_attn.in_proj_qkv), ("recurrent in z", l.linear_attn.in_proj_z), ("recurrent out", l.linear_attn.out_proj), ("hyper down", l.attn_hyper_connection.input_mix_weight_down), ("hyper up", l.attn_hyper_connection.input_mix_weight_up), ("attention q", a.self_attn.q_proj)):
        w = un(q); mx.eval(w); x = mx.array(rng.normal(size=(1, T, w.shape[1])).astype(np.float16)); mx.eval(x); wt = w.T; p, d, o = clock(lambda: q(x)), clock(lambda: x @ wt), clock(lambda: un(q)); print(f"{T} tokens, {name:18} {w.shape}: packed {p:6.2f} ms, unpacked {d:6.2f}, unpacking {o:5.2f}", flush=True)
    b = e.pool.belts[0]; idx = mx.array(np.stack([rng.permutation(64)[:8] for _ in range(T)])[None].astype(np.uint32)); x = mx.array(rng.normal(size=(1, T, 2048)).astype(np.float16)); mx.eval(x, idx)
    g = b.gate_proj; w = mx.dequantize(g.weight[:64], g.scales[:64], g.biases[:64], group_size=64, bits=4).astype(mx.float16).swapaxes(-1, -2); mx.eval(w); i = mx.sort(idx.reshape(-1)); y = mx.broadcast_to(x[:, :, None], (1, T, 8, 2048)).reshape(-1, 1, 2048); mx.eval(y, i)
    print(f"{T} tokens, one matrix of 64 experts, 8 a token: packed {clock(lambda: mx.gather_qmm(y, g.weight, g.scales, g.biases, rhs_indices=i, transpose=True, group_size=64, bits=4, sorted_indices=True)):.2f} ms, unpacked {clock(lambda: mx.gather_mm(y, w, rhs_indices=i, sorted_indices=True)):.2f} ms", flush=True)
