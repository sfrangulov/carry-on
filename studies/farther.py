"""farther.py FILE: can the router of layer l + k, asked with what enters the router of layer l, name the experts of l + k? Share of the true eight among the best 8, 12, 16 named, and the same for those not used in the last 60 tokens (likely misses)."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); X = {}; ids = tok.encode(open(os.path.expanduser(sys.argv[1]), encoding="utf-8").read())[:1500]; G = []
class Spy(carry.nn.Module):
    def __init__(s, g, i): super().__init__(); s.g, s.i = g, i
    def __call__(s, x): mx.eval(x); X.setdefault(s.i, []).append(x.reshape(-1, 2048)); return s.g(x)
for i, l in enumerate(e.layers): G.append(l.mlp.gate); l.mlp.gate = Spy(l.mlp.gate, i)
e.read(ids, e.fresh()); X = {i: mx.concatenate(v) for i, v in X.items()}; Z = [np.array(G[i](X[i]).astype(mx.float32)) for i in range(40)]; true = [np.argsort(-z, axis=1)[:, :8] for z in Z]
rare = []
for i in range(40):
    u = np.zeros((len(ids), 256), bool); np.put_along_axis(u, true[i], True, 1); c = np.cumsum(u, 0); old = np.zeros_like(c); old[60:] = c[:-60]; before = np.vstack([np.zeros((1, 256), int), c[:-1]]); rare.append(np.take_along_axis(before - np.vstack([np.zeros((1, 256), int), old[:-1]]), true[i], 1) == 0)
for k in (1, 2, 3, 4, 6, 8):
    r = {n: [] for n in (8, 12, 16)}; q = {n: [] for n in (8, 12, 16)}
    for i in range(0, 40 - k, 3):
        o = np.argsort(-np.array(G[i + k](X[i]).astype(mx.float32)), axis=1)
        for n in r: hit = (true[i + k][:, :, None] == o[:, None, :n]).any(-1)[60:]; r[n].append(hit.mean()); q[n].append(hit[rare[i + k][60:]].mean())
    print(f"{k} layers ahead: named among 8, 12, 16: {' '.join(f'{np.mean(v):.2f}' for v in r.values())} | of those not used lately: {' '.join(f'{np.mean(v):.2f}' for v in q.values())}", flush=True)
print("not used in the last 60 tokens:", np.mean([x[60:].mean() for x in rare]).round(3))
