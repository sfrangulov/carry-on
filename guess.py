"""guess.py: can the experts of the next layers be named early? Read real texts, apply later routers to earlier hidden states."""
import sys, os, numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
e = dream.Engine(gb=2, draft=None); tok = AutoTokenizer.from_pretrained(e.model_path); L = e.layers; real, guess = {}, {}; old = dream.Switch.__call__
def spy(self, x, i, *a, **k):
    real[self._layer] = i
    mix[0] = x; return old(self, x, i, *a, **k)
mix = [None]; dream.Switch.__call__ = spy
def order(g): return np.array(mx.argsort(-g, axis=-1)[..., :24].astype(mx.uint8))[0]
def look(i, h):
    for d in (1, 2, 3):
        if i + d < 40: guess["whole router", d, i + d] = order(L[i + d].mlp.gate(L[i + d].mlp_hyper_connection(h)[0]))
    if i + 1 < 40: guess["router only", 1, i + 1] = order(L[i + 1].mlp.gate(mix[0]))
R = {}
for name, path in (("Russian", "~/projects/claude-code-handbook-ru/README.md"), ("code", "/private/tmp/claude-501/s/149759860640/scratchpad/recon/modeling.py")):
    ids = tok.encode(open(os.path.expanduser(path), encoding="utf-8").read(), add_special_tokens=False)[1000:3000]; real.clear(); guess.clear(); e.read(ids, e.fresh(), look)
    a = np.stack([np.array(real[i]).reshape(-1, 8) for i in range(40)], 1).astype(np.int64)   # tokens x layers x 8
    for S in (2260,):   # which of them would be misses in a pool of 4 GB
        last = np.full((40, 256), -1); t = 0; miss = np.zeros(a.shape, bool); st = {}
        from collections import OrderedDict
        q = OrderedDict()
        for k in range(len(a)):
            for l in range(40):
                for j, x in enumerate(a[k, l]):
                    key = (l, int(x)); miss[k, l, j] = key not in q; q[key] = 1; q.move_to_end(key)
                while len(q) > S: q.popitem(last=False)
    for (kind, d, l), g in sorted(guess.items(), key=lambda z: z[0][2]):
        for n in (8, 12, 16, 24):
            hit = (a[:, l, :, None] == g[:, None, :n]).any(-1); m = miss[600:, l]; R.setdefault((name, kind, d, n), []).append((hit[600:].mean(), hit[600:][m].sum(), m.sum()))
for k, v in R.items():
    v = np.array(v); print(f"{k[0]:8} {k[1]:13} {k[2]} ahead, first {k[3]:2} guesses: names {100 * v[:, 0].mean():.0f}% of all, {100 * v[:, 1].sum() / v[:, 2].sum():.0f}% of the misses")
