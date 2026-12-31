"""train3.py DATA SECONDS OUT VARIANT...: the oracle as it will live in the engine: the last words and the experts of the words before name the experts of the next word.
VARIANT: words:slow:width[:share], e.g. 4:64:1024: embeddings of the last 4 tokens, experts of the last 64 tokens fading with a half-life of 20 beside those of the very last, 1,024 wide."""
import sys; sys.path[:0] = [__file__.rsplit("/", 3)[0], __file__.rsplit("/", 1)[0]]
import glob, time, numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt, carry
from concurrent.futures import ProcessPoolExecutor
from mlx.utils import tree_flatten
from train2 import E, P, WARM, ready
BASE = (mx.arange(40) * 256)[None, :, None]
class Oracle(nn.Module):
    def __init__(s, words, slow, W):
        super().__init__(); s.words, s.slow = words, slow; s.ne = nn.RMSNorm(2048); s.e = nn.Linear(2048 * words, W, bias=False); s.r = nn.Linear(E, W, bias=False); s.n, s.m = nn.RMSNorm(W), nn.RMSNorm(W); s.a, s.b = nn.Linear(W, W), nn.Linear(W, W); s.o = nn.Linear(W, E); s.o.bias = mx.full((E,), -4.0)
        if slow: s.f = nn.Linear(E, W, bias=False)
    def __call__(s, e, r, f): z = s.e(s.ne(e).reshape(e.shape[0], -1)) + .3 * s.r(r) + (.1 * s.f(f) if s.slow else 0); z = z + s.b(nn.silu(s.a(s.n(z)))); return s.o(s.m(z))
def hot(r): b = r.shape[0]; return mx.put_along_axis(mx.zeros((b, E)), (r.astype(mx.int32) + BASE).reshape(b, -1), mx.array(1.0), axis=1)
class Data:
    def __init__(s, folder):
        fs = [f for f in sorted(glob.glob(f"{folder}/*.npz")) if ".part" not in f]
        with ProcessPoolExecutor(8) as ex: list(ex.map(ready, fs))
        kind = lambda f: f[:-4].rsplit("-", 1)[1]; s.kinds = [kind(f) for f in fs]; z = [np.load(f) for f in fs]; s.ids, s.routes = [x["ids"] for x in z], [x["routes"] for x in z]; s.held = [np.load(f[:-4] + ".pool.npy", mmap_mode="r") for f in fs]; s.rows = carry.Rows(f"{carry.HOME}/embed.safetensors")
        s.test = [i for k in sorted(set(s.kinds)) for i in [j for j, x in enumerate(s.kinds) if x == k][:2]]; s.train = [i for i in range(len(fs)) if i not in s.test]   # the first two of a kind: the same judges however much is collected
    def batch(s, i, t, words, slow):
        t = np.sort(t); e = s.rows(np.stack([s.ids[i][t - k] for k in range(words)], 1)).astype(mx.float32); f = None
        if slow:
            back = np.arange(1, slow + 1); b = len(t); r = mx.array(s.routes[i][t[:, None] - back].reshape(b, slow, 40, 8)).astype(mx.int32) + BASE[None]; w = mx.array(2.0 ** (-(back - 1) / 20).astype(np.float32)); at = (r + (mx.arange(b) * E)[:, None, None, None]).reshape(-1); f = mx.zeros((b * E,)).at[at].add(mx.broadcast_to(w[None, :, None, None], (b, slow, 40, 8)).reshape(-1)).reshape(b, E)
        return e, hot(mx.array(s.routes[i][t - 1])), f, hot(mx.array(s.routes[i][t])), mx.array(np.unpackbits(np.asarray(s.held[i][t]), axis=1))
def loss(net, e, r, f, y, held): z = net(e, r, f); return ((mx.logaddexp(0, z) - z * y) * (1 - held)).sum() / y.shape[0]
def judge(net, d):
    res = {}
    for i in d.test:
        for a in range(WARM, P, 480):
            e, r, f, y, held = d.batch(i, np.arange(a, min(a + 64, P)), net.words, net.slow); z = mx.where(held > 0, -mx.inf, net(e, r, f)); o = mx.argsort(-z, axis=1)[:, :150]; res.setdefault(d.kinds[i], []).append(np.c_[np.array((y * (1 - held)).sum(1)), np.array(mx.take_along_axis(y, o, axis=1)).cumsum(1)[:, [19, 39, 79, 149]]])
    return {k: np.concatenate(v).mean(0) for k, v in res.items()}
def line(res): return " | ".join(f"{k} {v[0]:.0f}: " + "/".join(f"{x / v[0]:.2f}" for x in v[1:]) for k, v in res.items()) + f" | mean at 40: {np.mean([v[2] / v[0] for v in res.values()]):.3f}, at 80: {np.mean([v[3] / v[0] for v in res.values()]):.3f}"
def fit(d, words, slow, W, sec, share=1.0, lr=5e-4, say=0, B=256):
    mx.random.seed(0); rng = np.random.default_rng(0); net = Oracle(words, slow, W); mx.eval(net.parameters()); o = opt.AdamW(learning_rate=lr, weight_decay=.02); vg = nn.value_and_grad(net, loss); t0 = time.time(); n = 0; train = d.train[:max(4, round(len(d.train) * share))] if share < 1 else d.train
    while (gone := (time.time() - t0) / sec) < 1:
        o.learning_rate = lr * min(1, (n + 1) / 100) * max(.03, .5 + .5 * np.cos(np.pi * gone)); ps = [d.batch(int(i), rng.choice(np.arange(WARM, P), B // 8, replace=False), words, slow) for i in rng.choice(train, 8)]
        x = [mx.concatenate([p[k] for p in ps]) if ps[0][k] is not None else None for k in range(5)]; l, g = vg(net, *x); o.update(net, g); mx.eval(net.parameters(), o.state, l); n += 1
        if say and n % say == 0: print(f"  {n} steps, {time.time() - t0:.0f} s, loss {l.item():.1f} | {line(judge(net, d))}", flush=True)
    return net, n
if __name__ == "__main__":
    d = Data(sys.argv[1]); sec, out = float(sys.argv[2]), sys.argv[3]; print(len(d.train), "pieces to learn from,", len(d.test), "to judge by | named in 20/40/80/150", flush=True)
    for v in sys.argv[4:]:
        w, s, W, *sh = v.split(":"); net, n = fit(d, int(w), int(s), int(W), sec, float(sh[0]) if sh else 1.0, say=int(1e9) if sec < 200 else 1000); print(f"{v:14} {n} steps | {line(judge(net, d))}", flush=True)
        if out != "-": mx.save_safetensors(out, dict(tree_flatten(net.parameters())), {"words": w, "slow": s, "width": W})
