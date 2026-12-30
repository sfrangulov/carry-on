"""porter.py DATA SECONDS SHARE:RANK...: a doorkeeper for the pool, learned: which experts will be needed soonest, so that the others leave. It never causes a read, it only chooses who goes; the text cannot change.
Score of an expert = weights of its layer x (uses in the last 2, 20, 200, 1000 tokens, how long ago) + its own constant + RANK numbers of its own x a small network's view of who has been used lately. RANK 0: without that view.
Judged in a pool of 2,260 slots on pieces that it has not seen: reads a token, beside the engine's rule and the rule that knows the future."""
import sys; sys.path[:0] = [__file__.rsplit("/", 3)[0], __file__.rsplit("/", 1)[0]]
import glob, os, time, numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt
from concurrent.futures import ProcessPoolExecutor
from leave import E, WARM, BASE, run
from train2 import pool
HL = np.array([2, 20, 200, 1000], np.float32); Q = 2.0 ** (-1 / HL)[:, None]; TAU, EVERY, SLOTS = 40.0, 32, 2260
def feats(use, ago): return np.concatenate([np.log1p(use), 1 / (1 + ago[None] / 8)])   # 5 x E
def prepare(f):
    p = f[:-4] + ".porter.npz"
    if not os.path.exists(p):
        r = np.load(f)["routes"].astype(np.int32); n = len(r); ids = (r + BASE).reshape(n, -1); held = pool(r.astype(np.uint8)); ts = np.arange(WARM + (hash(f) % EVERY), n - 300, EVERY); at = {t: i for i, t in enumerate(ts)}
        x = np.zeros((len(ts), 5, E), np.float16); y = np.zeros((len(ts), E), np.float16); m = np.zeros((len(ts), E // 8), np.uint8); use = np.zeros((4, E), np.float32); last = np.full(E, -9999)
        for t in range(n):   # after token t: features; y: how soon after t
            use *= Q; use[:, ids[t]] += 1; last[ids[t]] = t
            if t in at: x[at[t]] = feats(use, t - last); m[at[t]] = held[t + 1]
        nxt = np.full(E, 99999)
        for t in range(n - 1, -1, -1):
            if t in at: y[at[t]] = np.exp(-(nxt - t - 1) / TAU)
            nxt[ids[t]] = t
        np.savez(p[:-4] + ".part.npz", x=x, y=y, m=m); os.rename(p[:-4] + ".part.npz", p)
    return p
class Porter(nn.Module):
    def __init__(s, rank): super().__init__(); s.w = mx.broadcast_to(mx.array([.5, 1, 1, .5, 1.]), (40, 5)) * 1.0; s.b = mx.full((E,), -3.0); s.rank = rank; s.a = (nn.Linear(2 * E, rank, bias=False), nn.RMSNorm(rank), nn.Linear(rank, E, bias=False)) if rank else None
    def __call__(s, x):
        z = (x * mx.repeat(s.w.T, 256, axis=1)[None]).sum(1) + s.b
        if s.rank: f, n, g = s.a; z = z + g(nn.silu(n(f(mx.concatenate([x[:, 1], x[:, 2]], axis=1)))))
        return z
def weights(net): return dict(w=np.array(mx.repeat(net.w.T, 256, axis=1)), b=np.array(net.b), **(dict(f=np.array(net.a[0].weight), n=np.array(net.a[1].weight), g=np.array(net.a[2].weight)) if net.rank else {}))
def score(k, use, ago):
    x = feats(use, ago); z = (x * k["w"]).sum(0) + k["b"]
    if "f" in k: h = k["f"] @ np.concatenate([x[1], x[2]]); h = h / np.sqrt((h * h).mean() + 1e-5) * k["n"]; h = h / (1 + np.exp(-h)); z = z + k["g"] @ h
    return z
def live(a):
    f, k = a; r = np.load(f)["routes"].astype(np.int32); n = len(r); ids = (r + BASE).reshape(n, -1); held = np.zeros(E, bool); miss = 0; use = np.zeros((4, E), np.float32); last = np.full(E, -9999)
    for t in range(n):
        if t >= WARM: miss += int((~held[ids[t]]).sum())
        held[ids[t]] = True; use *= Q; use[:, ids[t]] += 1; last[ids[t]] = t; over = int(held.sum()) - SLOTS
        if over > 0: v = score(k, use, t - last); v[ids[t]] = np.inf; at = np.flatnonzero(held); held[at[np.argpartition(v[at], over - 1)[:over]]] = False
    return miss / (n - WARM)
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"; fs = [f for f in sorted(glob.glob(f"{sys.argv[1]}/*.npz")) if ".part" not in f and ".porter" not in f]; kind = lambda f: f[:-4].rsplit("-", 1)[1]; kinds = sorted({kind(f) for f in fs}); test = [f for k in kinds for f in [x for x in fs if kind(x) == k][:2]]; train = [f for f in fs if f not in test]
    with ProcessPoolExecutor(6) as ex:
        ps = list(ex.map(prepare, train)); d = [np.load(p) for p in ps]; X, Y, M = (np.concatenate([x[k] for x in d]) for k in "xym"); each = len(X) // len(ps); print(len(train), "pieces,", len(X), "moments to learn from", flush=True)
        say = lambda name, m: print(f"{name:26} {np.mean(m):5.1f} reads a token | " + ", ".join(f"{k} {np.mean([x for x, f in zip(m, test) if kind(f) == k]):.0f}" for k in kinds), flush=True)
        say("engine's rule", list(ex.map(run, [(f, SLOTS, ((2, 20, 200), (1, .4, .05))) for f in test])))
        for v in sys.argv[3:]:
            share, rank = v.split(":"); mx.random.seed(0); rng = np.random.default_rng(0); n = int(len(X) * float(share)); net = Porter(int(rank)); mx.eval(net.parameters()); o = opt.AdamW(learning_rate=1e-3, weight_decay=.05)
            def loss(net, x, y, m): z = net(x); return ((mx.logaddexp(0, z) - z * y) * m).sum() / m.sum()
            vg = nn.value_and_grad(net, loss); t0, k = time.time(), 0
            while (gone := (time.time() - t0) / float(sys.argv[2])) < 1: i = rng.integers(0, n, 64); o.learning_rate = 2e-3 * (.03 + .97 * (1 - gone)); l, g = vg(net, mx.array(X[i]).astype(mx.float32), mx.array(Y[i]).astype(mx.float32), mx.array(np.unpackbits(M[i], axis=1)).astype(mx.float32)); o.update(net, g); mx.eval(net.parameters(), o.state, l); k += 1
            w = weights(net); say(f"{v}, {k} steps, loss {l.item():.3f}", list(ex.map(live, [(f, w) for f in test]))); np.savez(f"{sys.argv[1]}/../porter-{rank}.npz", **w)
