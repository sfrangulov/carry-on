"""train2.py DATA WIDTH SECONDS OUT INPUTS...: as train.py, for the pieces of collect2.py; INPUTS: sets of features by commas, trained one after another, e.g. hidden streams hidden,4,14,24,34. The last two pieces of every kind are for judging."""
import sys; sys.path[:0] = [__file__.rsplit("/", 3)[0], __file__.rsplit("/", 1)[0]]
import glob, os, time, numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt, dream
from concurrent.futures import ProcessPoolExecutor
E, SLOTS, WARM, P = 40 * 256, 2260, 256, 4096
def pool(routes):
    """The engine's own rule over a text: for every token what the pool holds before it, a bit for every expert."""
    n = len(routes); ids = (routes.astype(np.int32) + (np.arange(40) * 256)[None, :, None]).reshape(n, -1); use = np.zeros((3, E), np.float32); q = 2.0 ** (-1 / np.array([2, 20, 200], np.float32))[:, None]; held = np.zeros(E, bool); out = np.zeros((n, E // 8), np.uint8); w0 = np.array([1, .4, .05], np.float32)
    for t in range(n):
        out[t] = np.packbits(held); use *= q; use[:, ids[t]] += 1; held[ids[t]] = True; over = int(held.sum()) - SLOTS
        if over > 0: at = np.flatnonzero(held); w = w0 @ use[:, at]; w[np.isin(at, ids[t])] = np.inf; held[at[np.argpartition(w, over - 1)[:over]]] = False
    return out
def ready(f):
    p = f[:-4] + ".pool.npy"
    if not os.path.exists(p): np.save(p[:-4] + ".part.npy", pool(np.load(f)["routes"])); os.rename(p[:-4] + ".part.npy", p)
    return f
class Piece:
    def __init__(s, f, feats): d = np.load(f); s.kind = f[:-4].rsplit("-", 1)[1]; s.ids, s.routes = d["ids"], d["routes"]; s.held = np.load(f[:-4] + ".pool.npy"); s.x = {k: np.load(f"{f[:-4]}.{k}.npy", mmap_mode="r") for k in feats}
def hot(r): b = r.shape[0]; return mx.put_along_axis(mx.zeros((b, E)), (r.astype(mx.int32) + (mx.arange(40) * 256)[None, :, None]).reshape(b, -1), mx.array(1.0), axis=1)
class Oracle(nn.Module):
    def __init__(s, sizes, W): super().__init__(); s.norms = [nn.RMSNorm(n) for n in sizes]; s.ins = [nn.Linear(n, W, bias=False) for n in sizes]; s.r = nn.Linear(E, W, bias=False); s.n, s.m = nn.RMSNorm(W), nn.RMSNorm(W); s.a, s.b = nn.Linear(W, W), nn.Linear(W, W); s.o = nn.Linear(W, E); s.o.bias = mx.full((E,), -4.0)
    def __call__(s, xs, r): z = sum(f(n(x)) for f, n, x in zip(s.ins, s.norms, xs)) + .3 * s.r(r); z = z + s.b(nn.gelu(s.a(s.n(z)))); return s.o(s.m(z))
class Data:
    def __init__(s, folder, feats):
        fs = [f for f in sorted(glob.glob(f"{folder}/*.npz")) if ".part" not in f]
        with ProcessPoolExecutor(6) as ex: list(ex.map(ready, fs))
        s.all = [Piece(f, feats) for f in fs]; s.rows = dream.Rows(f"{dream.HOME}/embed.safetensors"); s.feats = feats; kinds = sorted({p.kind for p in s.all}); s.test = [i for k in kinds for i in [j for j, p in enumerate(s.all) if p.kind == k][-2:]]; s.train = [i for i in range(len(s.all)) if i not in s.test]
    def batch(s, i, t): p = s.all[i]; t = np.sort(t); return [mx.array(p.x[k][t - 1]).view(mx.float16).astype(mx.float32) for k in s.feats] + [s.rows(p.ids[t]).astype(mx.float32)], hot(mx.array(p.routes[t - 1])), hot(mx.array(p.routes[t])), mx.array(np.unpackbits(p.held[t], axis=1))
    def sizes(s): return [s.all[0].x[k].shape[1] for k in s.feats] + [2048]
def loss(net, xs, r, y, held): z = net(xs, r); free = 1 - held; return ((mx.logaddexp(0, z) - z * y) * free).sum() / free.shape[0]
def judge(net, d, layers=False):
    res, by = {}, np.zeros((2, 40))
    for i in d.test:
        for a in range(WARM, P, 480):
            xs, r, y, held = d.batch(i, np.arange(a, min(a + 64, P))); free = 1 - held; z = mx.where(free > 0, net(xs, r), -mx.inf); o = mx.argsort(-z, axis=1)[:, :150]; h = mx.take_along_axis(y, o, axis=1); hit = np.array(h).cumsum(1); miss = np.array(y * free); res.setdefault(d.all[i].kind, []).append(np.c_[miss.sum(1), hit[:, [19, 39, 79, 149]]])
            by[0] += miss.reshape(-1, 40, 256).sum((0, 2)); by[1] += np.bincount(np.array(o[:, :80])[np.array(h[:, :80]) > 0] // 256, minlength=40)
    res = {k: np.concatenate(v).mean(0) for k, v in res.items()}; return res, by[1] / by[0]
def line(res): return " | ".join(f"{k} {v[0]:.0f}: " + "/".join(f"{x / v[0]:.2f}" for x in v[1:]) for k, v in res.items()) + f" | mean at 80: {np.mean([v[3] / v[0] for v in res.values()]):.3f}"
def fit(d, W, sec, lr=4e-4, B=256, net=None, say=0):
    mx.random.seed(0); rng = np.random.default_rng(0); net = net or Oracle(d.sizes(), W); mx.eval(net.parameters()); o = opt.AdamW(learning_rate=lr, weight_decay=.01); vg = nn.value_and_grad(net, loss); t0 = time.time(); n = 0
    while (gone := (time.time() - t0) / sec) < 1:
        o.learning_rate = lr * min(1, (n + 1) / 100) * max(.03, .5 + .5 * np.cos(np.pi * gone)); ps = [d.batch(int(i), rng.choice(np.arange(WARM, P), B // 8, replace=False)) for i in rng.choice(d.train, 8)]
        xs = [mx.concatenate([p[0][k] for p in ps]) for k in range(len(ps[0][0]))]; r, y, held = (mx.concatenate([p[k] for p in ps]) for k in (1, 2, 3)); l, g = vg(net, xs, r, y, held); o.update(net, g); mx.eval(net.parameters(), o.state, l); n += 1
        if say and n % say == 0: print(f"  {n} steps, {time.time() - t0:.0f} s, loss {l.item():.1f}, {line(judge(net, d)[0])}", flush=True)
    return net, n
if __name__ == "__main__":
    W, sec, out = int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    for f in sys.argv[5:]:
        feats = [] if f == "none" else f.split(","); d = Data(sys.argv[1], feats); net, n = fit(d, W, sec); res, by = judge(net, d); print(f"{f:22} {len(d.train)} pieces, {n} steps | missing a token, named in 20/40/80/150 | {line(res)}\n    at 80 by layers 0-39, fours: {[round(float(x), 2) for x in by.reshape(10, 4).mean(1)]}", flush=True)
        if out != "-": from mlx.utils import tree_flatten; mx.save_safetensors(out, dict(tree_flatten(net.parameters())), {"feats": f, "width": str(W)})
