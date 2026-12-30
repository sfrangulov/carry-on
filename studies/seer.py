"""seer.py OUT TOKENS JUDGE FILE...: a linear map from what enters the router of layer l to the router's scores of layer l + k (ridge regression over texts read by the model). How many experts does it name, above all those not used lately?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time, numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
KS = (2, 4, 6, 8); e = dream.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); G = [l.mlp.gate for l in e.layers]; X = {}; hook = [None]
class Spy(dream.nn.Module):
    def __init__(s, g, i): super().__init__(); s.g, s.i = g, i
    def __call__(s, x): z = s.g(x); mx.eval(x, z); X.setdefault(s.i, []).append((x.reshape(-1, 2048), z.reshape(-1, 256))); return z
for i, l in enumerate(e.layers): l.mlp.gate = Spy(l.mlp.gate, i)
load = lambda f: tok.encode(open(os.path.expanduser(f), encoding="utf-8").read())
def run(ids, each):
    X.clear(); done = {}
    def tick(i, h):
        x, z = (mx.concatenate(v).astype(mx.float32) for v in zip(*X.pop(i))); done[i] = x, z - z.mean(-1, keepdims=True); done.pop(i - 9, None); each(i, done)
    e.read(ids, e.fresh(), tick)
A = {i: mx.zeros((2049, 2049)) for i in range(40)}; B = {(i, k): mx.zeros((2049, 256)) for i in range(40) for k in KS if i + k < 40}; n = 0; one = lambda x: mx.concatenate([x, mx.ones((len(x), 1))], axis=1)
def learn(i, d):
    x = one(d[i][0]); A[i] = A[i] + x.T @ x; out = [A[i]]
    for k in KS:
        if i - k in d: B[i - k, k] = B[i - k, k] + one(d[i - k][0]).T @ d[i][1]; out.append(B[i - k, k])
    mx.eval(out)
t = time.time(); want = int(sys.argv[2]); texts = [load(f) for f in sys.argv[4:]]; pieces = [p[a:a + 2048] for p in texts for a in range(0, len(p), 2048) if len(p[a:a + 2048]) > 300]; np.random.default_rng(0).shuffle(pieces)
for p in pieces:
    if n >= want: break
    run(p, learn); n += len(p)
print(f"learned from {n} tokens in {time.time() - t:.0f} s", flush=True); W = {}
for i in range(38):
    a = np.array(A[i]).astype(np.float64); a[np.diag_indices(2049)] += 1e-3 * np.trace(a) / 2049; ks = [k for k in KS if (i, k) in B]; s = np.linalg.solve(a, np.concatenate([np.array(B[i, k]).astype(np.float64) for k in ks], axis=1)); W.update({(i, k): s[:, j * 256:(j + 1) * 256].astype(np.float32) for j, k in enumerate(ks)})
np.savez(sys.argv[1], **{f"{i}.{k}": w for (i, k), w in W.items()}); D = {}
def keep(i, d): D[i] = np.array(d[i][0]), np.array(d[i][1])
judge = load(sys.argv[3])[:1800]; run(judge, keep); true = [np.argsort(-D[i][1], axis=1)[:, :8] for i in range(40)]
for k in KS:
    r = {m: [] for m in (6, 8, 12, 16)}; q, w = {m: [] for m in r}, {m: [] for m in r}
    for i in range(1, 40 - k, 2):
        used = np.zeros((len(judge), 256), bool); np.put_along_axis(used, true[i + k], True, 1); c = np.vstack([np.zeros((1, 256), int), np.cumsum(used, 0)]); a = np.maximum(np.arange(len(judge)) - 60, 0); lately = c[np.arange(len(judge))] - c[a] > 0; o = np.argsort(-(D[i][0] @ W[i, k][:-1] + W[i, k][-1]), axis=1)
        for m in r: named = np.zeros_like(used); np.put_along_axis(named, o[:, :m], True, 1); r[m].append((named & used)[60:].sum() / used[60:].sum()); q[m].append((named & used & ~lately)[60:].sum() / (used & ~lately)[60:].sum()); w[m].append((named & ~used & ~lately)[60:].sum() / (used & ~lately)[60:].sum())
    print(f"{k} layers ahead, named 6, 8, 12, 16: of all {' '.join(f'{np.mean(v):.2f}' for v in r.values())} | of those not used lately {' '.join(f'{np.mean(v):.2f}' for v in q.values())}, for nothing per one needed {' '.join(f'{np.mean(v):.2f}' for v in w.values())}", flush=True)
