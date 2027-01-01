"""streams.py: what the four streams of a layer cost while reading (norm, mixing into one, adding the branch to all four), in a chain as in the model, and the same in kernels of our own."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import time, numpy as np, mlx.core as mx, mlx.nn as nn, carry
from mlx_vlm.models.qwen4_exp import language as L
e = carry.Engine(gb=1.4); T = 512; rng = np.random.default_rng(0); c = e.layers[2].attn_hyper_connection; act, mixs, injg = L._qwen4_hyper_pointwise(4, 2048); inv = L._row_invariant_quantized_projection
h = mx.array(rng.normal(size=(1, T, 8192)).astype(np.float16)); mx.eval(h)
MIX = mx.fast.metal_kernel(name="mix", input_names=["up", "x"], output_names=["y"], source="""
  uint t = thread_position_in_grid.y, i = thread_position_in_grid.x; auto u = (device const half4*)(up + t * 8192) + i, a = (device const half4*)(x + t * 8192) + i; half4 s = 0;
  for (int k = 0; k < 4; k++) { half4 p = u[k * 512]; float4 f = 1 / (1 + precise::exp(float4(abs(p)))); s += half4(select(1 - f, f, p < 0)) * a[k * 512]; }
  ((device half4*)(y + t * 2048))[i] = s * 0.25h;""")
ADD = mx.fast.metal_kernel(name="add", input_names=["h", "y", "w"], output_names=["out"], source="""
  uint t = thread_position_in_grid.y, i = thread_position_in_grid.x; half4 a = ((device const half4*)(y + t * 2048))[i % 512]; half g = w[t * 4 + i / 512]; half4 b = a * g; ((device half4*)(out + t * 8192))[i] = ((device const half4*)(h + t * 8192))[i] + b;""")
mix = lambda up, n: MIX(inputs=[up, n], grid=(512, up.shape[1], 1), threadgroup=(512, 1, 1), output_shapes=[(1, up.shape[1], 2048)], output_dtypes=[mx.float16])[0]
add = lambda h, y, w: ADD(inputs=[h, y, w], grid=(2048, h.shape[1], 1), threadgroup=(256, 1, 1), output_shapes=[h.shape], output_dtypes=[mx.float16])[0]
plain = lambda h, y, w: h + (y[..., None, :] * w[..., None]).reshape(*h.shape)
n = c.hc_norm(h); up = c.input_mix_weight_up(act(c.input_mix_weight_down(n))); y = mixs(up, n); w = injg(inv(c.block_inject_weight, n)); mx.eval(n, up, y, w); same = lambda a, b: f"{100 * (a == b).mean().item():.3f}%"
SRC = lambda acc, prod, last: f"""
  uint t = thread_position_in_grid.y, i = thread_position_in_grid.x; auto u = (device const half4*)(up + t * 8192) + i, a = (device const half4*)(x + t * 8192) + i; {acc}4 s = 0;
  for (int k = 0; k < 4; k++) {{ half4 p = u[k * 512]; float4 f = 1 / (1 + precise::exp(float4(abs(p)))); s += {acc}4({prod}4(half4(select(1 - f, f, p < 0))) * {prod}4(a[k * 512])); }}
  ((device half4*)(y + t * 2048))[i] = {last};"""
for j, (acc, prod, last) in enumerate((("half", "half", "s * 0.25h"), ("float", "half", "half4(s * 0.25f)"), ("float", "half", "half4(s) * 0.25h"), ("float", "float", "half4(s * 0.25f)"))):
    K = mx.fast.metal_kernel(name=f"mix{j}", input_names=["up", "x"], output_names=["y"], source=SRC(acc, prod, last)); print("   mixing, sum in", acc, "product in", prod, last, same(mixs(up, n), K(inputs=[up, n], grid=(512, T, 1), threadgroup=(512, 1, 1), output_shapes=[(1, T, 2048)], output_dtypes=[mx.float16])[0]))
s4 = (mx.sigmoid(up) * n).reshape(1, T, 4, 2048); print("   the model's own mean against:", same(mixs(up, n), s4.mean(-2)), "halves in order", same(mixs(up, n), (((s4[:, :, 0] + s4[:, :, 1]) + s4[:, :, 2]) + s4[:, :, 3]) * .25), "pairs", same(mixs(up, n), ((s4[:, :, 0] + s4[:, :, 1]) + (s4[:, :, 2] + s4[:, :, 3])) * .25), "float", same(mixs(up, n), (s4.astype(mx.float32).sum(-2) * .25).astype(mx.float16)))
print("same bits: mixing", same(mixs(up, n), mix(up, n)), "| adding", same(plain(h, y, w), add(h, y, w)), "| adding, the model's compiled", same(plain(h, y, w), L._qwen4_inject(y, h, w)))
def chain(mixer, adder, k=10):
    x = h
    for _ in range(k): n = c.hc_norm(x); u = c.input_mix_weight_up(act(c.input_mix_weight_down(n))); x = adder(x, mixer(u, n), injg(inv(c.block_inject_weight, n))) * 1
    return x
ways = {"as now": (mixs, plain), "adding in the model's compiled form": (mixs, lambda h, y, w: L._qwen4_inject(y, h, w)), "adding in our kernel": (mixs, add), "mixing and adding in our kernels": (mix, add)}; b = {k: [] for k in ways}
for k in ways: mx.eval(chain(*ways[k]))
for _ in range(8):
    for k in ways: t = time.perf_counter(); mx.eval(chain(*ways[k])); b[k].append(1e2 * (time.perf_counter() - t))
for k in ways: print(f"{k:38} {min(b[k]):5.2f} ms for {T} tokens, twice a layer")
def many(f, k=20): r = [f(i) for i in range(k)]; mx.eval(r)
for name, f in {"norm": lambda i: c.hc_norm(h + i), "+ nothing (the sum itself)": lambda i: h + i, "down": lambda i: c.input_mix_weight_down(n + i), "up": lambda i: c.input_mix_weight_up(c.input_mix_weight_down(n) + i), "gate": lambda i: injg(inv(c.block_inject_weight, n + i))}.items():
    many(f); t = []
    for _ in range(4): s = time.perf_counter(); many(f); t.append(50 * (time.perf_counter() - s))
    print(f"   {name:30} {min(t):.2f} ms")
