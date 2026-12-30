"""Where do the core and MLX part? After one token: relative error of what each layer left in its state."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, mlx.core as mx, dream, core
from transformers import AutoTokenizer
e = dream.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("README.md").read() * 20); n = 200
st = e.fresh(); e.read(ids[:n], st); c = core.Core(e); c.begin(st, n); e.V.exact = True
st2 = e.fresh(); e.read(ids[:n], st2)          # the same reading once more: MLX against itself with its fast maths
r = lambda a, b: float(np.linalg.norm(a.astype(np.float64) - b) / (np.linalg.norm(b.astype(np.float64)) + 1e-9))
x = ids[n:n + 1]; z = core.real(c.step(x)).copy(); h, _ = e.step(x, st)
V = e.V; old = V._linear, V._linears; V._linear = lambda q, x: q(x); V._linears = lambda qs, x: tuple(q(x) for q in qs); h2, _ = e.step(x, st2); y2 = np.array(e.logits(h2)); V._linear, V._linears = old; y = np.array(e.logits(h))
rows = []
for i, (s, s2) in enumerate(zip(st, st2)):
    if i % 4 != 3: a = core.real(c.view("conv", (4, 8192), i=i)[3]); b = np.array(s[0].astype(mx.float32))[0, 2]; b2 = np.array(s2[0].astype(mx.float32))[0, 2]; rows.append((i, "q", r(a[:2048], b[:2048]), "k", r(a[2048:4096], b[2048:4096]), "v", r(a[4096:], b[4096:]), "| mlx fast", r(b2, b)))
    else:
        f = lambda v: np.array(v.astype(mx.float32))[0]; k, v, ik, _, bk, _ = s.state; k2 = f(s2.state[0])[:, n]; rows.append((i, "k", r(core.real(c.view("K", (2, c.cap, 256), i=i)[:, n]), f(k)[:, n]), "v", r(core.real(c.view("V", (2, c.cap, 256), i=i)[:, n]), f(v)[:, n]), "ik", r(core.real(c.view("IK", (c.cap, 128), i=i)[n]), f(ik)[n]), "| mlx fast", r(k2, f(k)[:, n]), f(bk).shape))
for q in rows: print(*[f"{v:.4f}" if isinstance(v, float) else v for v in q])
p = lambda a: np.exp(a - a.max()) / np.exp(a - a.max()).sum(); kl = lambda P, Q: float((P * np.log((P + 1e-30) / (Q + 1e-30))).sum()); P = p(y[0].astype(float)); print("KL core", kl(P, p(z[0].astype(float))), "KL mlx fast", kl(P, p(y2[0].astype(float))), "hidden", r(core.real(c.view("hidden", (2048,))), np.array(h.astype(mx.float32))[0, 0]))
