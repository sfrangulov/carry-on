"""train.py DATA SECONDS VARIANT[:RANK:DROP]...: a forecast of who will be needed, learned from the traces. VARIANT: plain (weights of the layer and a constant of the expert, no network), history, hidden, turn (hidden and how far it has moved from its own averages: a change of topic).
Score of an expert = weights of its layer x (its uses at five half-lives, how long ago) + its own constant + a small network's word from the history of all + the same from the model's hidden row. What it learns: how soon after this token the expert is asked for, exp(-tokens / TAU), for those in the pool and those near it.
The last 24 pieces are never seen in training: they judge. The 12 before them tell when to stop: the net that forecasts them best is kept. Writes forecast-VARIANT.npz."""
import sys, os, time, numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt
from concurrent.futures import ProcessPoolExecutor
from ceiling import pieces, kind_of, run, table, ENGINE, KIND, SLOTS, ThreadPoolExecutor
L, X, E = 40, 256, 10240; HL = np.array([1, 5, 20, 80, 400], np.float32); Q = 2.0 ** (-1 / HL); TAU, EVERY, WARM, RANK = 40.0, 24, 256, 192; BASE = (np.arange(L) * X)[None, :, None]; TEST = int(os.environ.get("JUDGE", 24))
def squeeze(use, ago): return np.concatenate([np.log1p(use) / 4, 1 / (1 + ago[None] / 8)])   # 6 x E, 0 to about 1.2
def history(ids, ts):
    """Features after the tokens ts."""
    out = np.zeros((len(ts), 6, E), np.uint8); at = {int(t): i for i, t in enumerate(ts)}; use = np.zeros((5, E), np.float32); last = np.full(E, -9999)
    for t in range(len(ids)):
        use *= Q[:, None]; use[:, ids[t]] += 1; last[ids[t]] = t
        if t in at: out[at[t]] = np.clip(squeeze(use, t - last) * 170, 0, 255)
    return out
def calm(h):
    """The hidden row, and its averages over 8 and 64 tokens."""
    out = [h]
    for hl in (8, 64):
        g, a, m = 2 ** (-1 / hl), np.zeros(h.shape[1], np.float32), np.zeros_like(h)
        for t in range(len(h)): a = a * g + h[t] * (1 - g); m[t] = a / (1 - g ** (t + 1))
        out.append(m)
    return np.stack(out, 1)
def prepare(f):
    p = f"{os.path.dirname(f)}/ready/{os.path.basename(f)}"; os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p):
        r = np.load(f)["routes"].astype(np.int32); n = len(r); ids = (r + BASE).reshape(n, -1); ts = np.arange(WARM + int(os.path.basename(f)[:4]) % EVERY, n - 300, EVERY); y = np.zeros((len(ts), E), np.float16); nxt = np.full(E, 99999); at = {int(t): i for i, t in enumerate(ts)}
        for t in range(n - 1, -1, -1):
            if t in at: y[at[t]] = np.exp(-(nxt - t - 1) / TAU)
            nxt[ids[t]] = t
        h = calm(np.load(f[:-4] + ".hidden.npy").view(np.float16).astype(np.float32))[ts].astype(np.float16); np.savez(p[:-4] + ".part.npz", x=history(ids, ts), y=y, h=h); os.rename(p[:-4] + ".part.npz", p)
    return p
class Small(nn.Module):
    def __init__(s, n, rank, drop): super().__init__(); s.a, s.n, s.b = nn.Linear(n, rank, bias=False), nn.RMSNorm(rank), nn.Linear(rank, E, bias=False); s.b.weight = s.b.weight * .1; s.drop = nn.Dropout(drop)
    def __call__(s, x): return s.b(s.drop(nn.silu(s.n(s.a(x)))))
class Forecast(nn.Module):
    def __init__(s, v, rank=RANK, drop=.1): super().__init__(); s.v = v; s.w = mx.broadcast_to(mx.array([1., 1, 1, 1, 1, 1]), (L, 6)) * 1.0; s.b = mx.full((E,), -3.0); s.past = Small(2 * E, rank, drop) if v != "plain" else None; s.norm = nn.RMSNorm(2048); s.now = Small(2048 * 2, rank, drop) if v in ("hidden", "turn") else None; s.turn = nn.Linear(4, 6) if v == "turn" else None
    def __call__(s, x, h):
        w = mx.repeat(s.w.T, X, axis=1)[None]
        if s.turn is not None: c = lambda a, b: (a * b).sum(-1) / mx.sqrt((a * a).sum(-1) * (b * b).sum(-1) + 1e-6); w = w * (1 + mx.tanh(s.turn(mx.stack([c(h[:, 0], h[:, 1]), c(h[:, 0], h[:, 2]), c(h[:, 1], h[:, 2]), mx.ones(len(h))], 1))))[..., None]
        z = (x * w).sum(1) + s.b
        if s.past is not None: z = z + s.past(mx.concatenate([x[:, 1], x[:, 3]], 1))
        return z + s.now(mx.concatenate([s.norm(h[:, 0]), s.norm(h[:, 1])], 1)) if s.now is not None else z
def judge(net, f, every=1, **how):
    r = np.load(f)["routes"].astype(np.int32); n = len(r); ids = (r + BASE).reshape(n, -1); h = calm(np.load(f[:-4] + ".hidden.npy").view(np.float16).astype(np.float32)); s = np.zeros((n // every + 1, E), np.float32)
    for a in range(0, n, 512):
        ts = np.arange(a, min(n, a + 512), every); use = judge.use if a else np.zeros((5, E), np.float32); last = judge.last if a else np.full(E, -9999); x = np.zeros((len(ts), 6, E), np.float32)
        for t in range(a, min(n, a + 512)):
            use *= Q[:, None]; use[:, ids[t]] += 1; last[ids[t]] = t
            if t % every == 0: x[(t - a) // every] = squeeze(use, t - last)
        judge.use, judge.last = use, last; s[a // every:a // every + len(ts)] = np.array(net(mx.array(x), mx.array(h[ts])))
    return s
if __name__ == "__main__":
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"; D = os.path.expanduser(sys.argv[1]); fs = pieces(D); learn, test = fs[:-TEST], fs[-TEST:]; own = pieces(D.rstrip('/') + '-own')
    with ProcessPoolExecutor(7) as ex: ps = list(ex.map(prepare, learn))
    d = [np.load(p) for p in ps]; A, Y, H = (np.concatenate([x[k] for x in d]) for k in "xyh"); N = len(A) - sum(len(x["y"]) for x in d[-12:]); print(len(learn), "pieces to learn from,", len(A), "moments,", len(test), "to judge", flush=True)
    get = lambda i: (mx.array(A[i]).astype(mx.float32) / 170, mx.array(H[i]).astype(mx.float32), mx.array(Y[i]).astype(mx.float32))
    def loss(net, x, h, y): z = net(x, h); m = (x.max(1) > .1) | (y > .05); return ((mx.logaddexp(0, z) - z * y) * m).sum() / m.sum()
    for name in sys.argv[3:]:
        v, rank, drop = (name.split(":") + [RANK, .1])[:3] if ":" in name else (name, RANK, .1); mx.random.seed(0); rng = np.random.default_rng(0); net = Forecast(v, int(rank), float(drop)); mx.eval(net.parameters()); o = opt.AdamW(learning_rate=1e-3, weight_decay=.05); t0, k, best, seen = time.time(), 0, 9, 0; vg = nn.value_and_grad(net, loss); file = f"{D}/forecast-{name.replace(':', '-')}.npz"
        while (gone := (time.time() - t0) / float(sys.argv[2])) < 1:
            o.learning_rate = 2e-3 * (.03 + .97 * (1 - gone)); l, g = vg(net, *get(rng.integers(0, N, 64))); o.update(net, g); mx.eval(net.parameters(), o.state, l); k += 1
            if k % 250 == 0:
                net.eval(); c = np.mean([loss(net, *get(np.arange(a, min(len(A), a + 64)))).item() for a in range(N, len(A), 64)]); net.train()
                if c < best: best, seen = c, k; net.save_weights(file)
        net.load_weights(file); net.eval(); mx.eval(net.parameters()); res = {}
        with ThreadPoolExecutor(6) as ex:
            jobs = []
            for f in test[:: 1 if k else 1] + own: jobs.append((f, ex.submit(lambda f, s: run(f, score=s)[0], f, judge(net, f))))
            for f, j in jobs: res.setdefault(kind_of(f), []).append(j.result())
        say = lambda ks: f"{np.mean([x for q in ks for x in res[q]]):.2f} (" + ", ".join(f"{q.removeprefix('own')} {np.mean(res[q]):.1f}" for q in ks) + ")"; ks = sorted(res); print(f"{name:16} {k} steps, best at {seen}, loss there {best:.4f} | waits {say([q for q in ks if not q.startswith('own')]) if any(not q.startswith('own') for q in ks) else '-'} | own texts {say([q for q in ks if q.startswith('own')]) if any(q.startswith('own') for q in ks) else '-'}", flush=True)
