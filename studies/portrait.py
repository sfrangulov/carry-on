"""portrait.py FILE_TO_LEARN FILE_TO_JUDGE: an expert is not in memory. What comes nearest to its answer: nothing, the next best expert, its average answer ("portrait"), or mixtures? Ranks 5 to 8 of the router, squared error over squared answer."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); text = [tok.encode(open(os.path.expanduser(f), encoding="utf-8").read())[:2048] for f in sys.argv[1:3]]; LAY = (1, 6, 12, 18, 24, 30, 36, 39); seen = {}
def look(i, sw, x, idx):   # answers of the 16 best experts for every token
    seen.setdefault(i, []).append((x, idx))
old = carry.Switch.__call__
for t, ids in enumerate(text):
    for i in LAY:
        m = e.layers[i].mlp; g = m.gate
        class Spy(carry.nn.Module):
            def __init__(s, g, i): super().__init__(); s.g, s.i = g, i
            def __call__(s, x): z = s.g(x); mx.eval(x, z); seen.setdefault((t, s.i), []).append((x, z)); return z
        m.gate = Spy(g if not hasattr(g, "g") else g.g, i)
    e.read(ids, e.fresh())
pool = e.pool; print("layer | nothing | next best | best share of the next best | portrait | portrait + next best less its own portrait | mean cosine with the next best")
tot = []
for i in LAY:
    e.pool.load(i, 0); b = e.pool.belts[0]; P, C = np.zeros((256, 2048), np.float64), np.zeros(256); res = []
    for t in (0, 1):
        x = mx.concatenate([a[0].reshape(-1, 2048) for a in seen[t, i]]); z = mx.concatenate([a[1].reshape(-1, 256) for a in seen[t, i]]).astype(mx.float32); o = mx.argsort(-z, axis=-1)[:, :12]; Y = []
        for a in range(0, len(x), 256):
            q = o[a:a + 256]; k = mx.argsort(q.reshape(-1)); f = q.reshape(-1)[k]; xx = mx.repeat(x[a:a + 256], 12, axis=0)[k][:, None]; mul = lambda p, v: mx.gather_qmm(v, p.weight, p.scales, p.biases, rhs_indices=f, transpose=True, group_size=64, bits=4, sorted_indices=True)
            y = mul(b.down_proj, carry.nn.silu(mul(b.gate_proj, xx)) * mul(b.up_proj, xx))[:, 0]; y = y[mx.argsort(k)].reshape(-1, 12, 2048).astype(mx.float32); mx.eval(y); Y.append(np.array(y))
        Y = np.concatenate(Y); o = np.array(o)
        if t == 0:
            for r in range(12): np.add.at(P, o[:, r], Y[:, r]); np.add.at(C, o[:, r], 1)
            P /= np.maximum(C, 1)[:, None]; continue
        A, B = Y[:, 4:8].reshape(-1, 2048), Y[:, 8:12].reshape(-1, 2048); pa, pb = P[o[:, 4:8].reshape(-1)], P[o[:, 8:12].reshape(-1)]; n = (A ** 2).sum(); err = lambda d: ((A - d) ** 2).sum() / n
        al = [err(k * B) for k in (0, .25, .5, .75, 1)]; w = (pa * A).sum() / (pa * pa).sum(); mix = [err(pa + k * (B - pb)) for k in (.25, .5)]; r = [1, al[4], min(al), err(pa), min(mix), ((A * B).sum(1) / np.sqrt((A ** 2).sum(1) * (B ** 2).sum(1))).mean()]; tot.append(r); print(f"{i:5} |", " | ".join(f"{v:.2f}" for v in r), "| shares of the next best 0 .25 .5 .75 1:", " ".join(f"{v:.2f}" for v in al), flush=True)
print("mean  |", " | ".join(f"{v:.2f}" for v in np.mean(tot, 0)))
