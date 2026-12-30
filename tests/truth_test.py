"""Who is nearer to the truth? The same token through the core, through MLX (bfloat16) and through MLX in float32."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import sys, time, numpy as np, mlx.core as mx, dream, core
from mlx.utils import tree_map
from transformers import AutoTokenizer
n, K = (int(sys.argv[1]) if len(sys.argv) > 1 else 200), (int(sys.argv[2]) if len(sys.argv) > 2 else 1)
t = time.time(); e = dream.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("README.md").read() * 20)
st = e.fresh(); e.read(ids[:n], st); c = core.Core(e); c.begin(st, n); f32 = lambda x: x.astype(mx.float32) if isinstance(x, mx.array) and x.dtype == mx.bfloat16 else x
def copy(s):
    o = e.fresh()
    for a, b in zip(o, s): a.state = [f32(x) for x in b.state] if isinstance(b.state, list) else tuple(f32(x) for x in b.state)
    return o
class True_(dream.Maths):
    def _linear(self, q, x): return mx.quantized_matmul(x, q.weight, f32(q.scales), f32(q.biases), group_size=64, bits=q.bits)
    def _linears(self, qs, x): return tuple(self._linear(q, x) for q in qs)
    def _switch_glu(self, g, x, slots):
        s = slots.reshape(-1); v = mx.broadcast_to(x[..., None, None, :], (*slots.shape, 1, x.shape[-1])).reshape(-1, 1, x.shape[-1]); q = lambda l, v: mx.quantized_matmul(v, l.weight[s], f32(l.scales[s]), f32(l.biases[s]), group_size=64, bits=4)
        a = q(g.gate_proj, v); return q(g.down_proj, a * mx.sigmoid(a) * q(g.up_proj, v)).reshape(*slots.shape, -1)
st32 = copy(st); V = e.V; T_ = True_(); embed = e.embed; r = lambda a, b: float(np.linalg.norm(a.astype(np.float64) - b) / (np.linalg.norm(b.astype(np.float64)) + 1e-9)); f = lambda v: np.array(v.astype(mx.float32))
p = lambda a: np.exp(a.astype(float) - a.max()) / np.exp(a.astype(float) - a.max()).sum(); kl = lambda P, Q: float((P * np.log((P + 1e-30) / (Q + 1e-30))).sum())
picks = {}; orig = {k: getattr(k, 'front') for k in (V, T_)}
def spy(m):
    def front(l, h, ids, cache): o = orig[m](l, h, ids, cache); picks.setdefault(m, []).append((np.array(o[3])[0, -1], f(o[4])[0, -1])); return o
    return front
V.front, T_.front = spy(V), spy(T_); rows = []
dense16 = e.lm.parameters(); dense32 = tree_map(f32, dense16)
for j in range(K):
    picks.clear()
    x = ids[n + j:n + j + 1]; z = core.real(c.step(x)).copy(); hid = core.real(c.view("hidden", (2048,))).copy(); h, _ = e.step(x, st); y = f(e.logits(h))
    e.V = T_; e.lm.update(dense32); g, e.guess = e.guess, (0, 0); e.embed = lambda i: embed(i).astype(mx.float32); h3, _ = e.step(x, st32); w = f(T_._linear(e.lm.lm_head, h3))[0]; e.V, e.embed, e.guess = V, embed, g; e.lm.update(dense16)
    P = p(w[0]); own = c.view("slots", (40, 64), np.uint32)[:, :8]; ow = e.pool.owner[own] % 256; sh = c.view("share", (40, 64), np.float32)[:, :8]; flips = [sum(len(set(a.tolist()) - set(picks[T_][i][0].tolist())) for i, a in enumerate(q)) for q in (ow, [q[0] for q in picks[V]])]
    rows.append((kl(P, p(z[0])), kl(P, p(y[0])), z[0].argmax() == w[0].argmax(), y[0].argmax() == w[0].argmax(), *flips, P.max()))
    if j < 3: print(f"KL from float32: core {kl(P, p(z[0])):.5f}, mlx {kl(P, p(y[0])):.5f} | hidden: core {r(hid, f(h3)[0, 0]):.4f}, mlx {r(f(h)[0, 0], f(h3)[0, 0]):.4f}, dtype {h3.dtype}")
    if j == 0:
        for i in range(40):
            if i % 4 != 3: a, b, t3 = core.real(c.view("conv", (4, 8192), i=i)[3]), f(st[i][0])[0, 2], f(st32[i][0])[0, 2]
            else: a, b, t3 = core.real(c.view("K", (2, c.cap, 256), i=i)[:, n]), f(st[i].state[0])[0][:, n], f(st32[i].state[0])[0][:, n]
            if i > 9 and i < 22: d = set(ow[i].tolist()) - set(picks[T_][i][0].tolist()); print(f"  layer {i}: core {r(a, t3):.4f}, mlx {r(b, t3):.4f} | not the same experts: {len(d)}, their shares {[round(float(sh[i][k]), 3) for k in range(8) if ow[i][k] in d]}")
R = np.array(rows, float); print("tokens", len(R), "| KL mean core %.5f mlx %.5f | median core %.5f mlx %.5f | same first choice core %.3f mlx %.3f | other experts of 320: core %.1f mlx %.1f" % (*R[:, :2].mean(0), *np.median(R[:, :2], 0), *R[:, 2:4].mean(0), *R[:, 4:6].mean(0)), f"{time.time() - t:.0f} s")
