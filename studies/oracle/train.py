"""train.py DATA WIDTH SECONDS SHARE...: a small network that names the experts of the next token before it is computed, from the last hidden row, the token itself and the experts of the token before. Judged on texts it has not seen, only by what the pool of 4 GB does NOT hold.
SHARE: how much of the training data is used, to see whether more data would help."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import glob, os, time, numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt, carry
D, W, SEC = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); E = 40 * 256; SLOTS = 2260; WARM = 256; HOME = carry.HOME
def pool(routes):
    """The engine's own rule over a text: for every token what the pool holds before it."""
    n = len(routes); ids = routes.astype(np.int32) + (np.arange(40) * 256)[None, :, None]; ids = ids.reshape(n, -1); use = np.zeros((3, E), np.float32); q = 2.0 ** (-1 / np.array([2, 20, 200], np.float32))[:, None]; held = np.zeros(E, bool); out = np.zeros((n, E // 8), np.uint8); w0 = np.array([1, .4, .05], np.float32)
    for t in range(n):
        out[t] = np.packbits(held); use *= q; use[:, ids[t]] += 1; held[ids[t]] = True; over = int(held.sum()) - SLOTS
        if over > 0: at = np.flatnonzero(held); w = w0 @ use[:, at]; w[np.isin(at, ids[t])] = np.inf; held[at[np.argpartition(w, over - 1)[:over]]] = False
    return out
data = []
for f in sorted(glob.glob(f"{D}/[0-9]*[0-9].npz")):
    p = f.replace(".npz", ".pool.npy"); d = np.load(f)
    if not os.path.exists(p): np.save(p, pool(d["routes"]))
    data.append((int(d["kind"]), d["ids"], d["hidden"], d["routes"], np.load(p)))
last = {k: [i for i, x in enumerate(data) if x[0] == k][-2:] for k in (0, 1, 2)}; test = sum(last.values(), []); train = [i for i in range(len(data)) if i not in test]; rows = carry.Rows(f"{HOME}/embed.safetensors"); print(len(train), "pieces to learn from,", len(test), "to judge by", flush=True)
def hot(r): b = r.shape[0]; return mx.put_along_axis(mx.zeros((b, E)), (r.astype(mx.int32) + (mx.arange(40) * 256)[None, :, None]).reshape(b, -1), mx.array(1.0), axis=1)
def batch(i, t):   # t: places in piece i
    _, ids, h, r, held = data[i]; return (mx.array(h[t - 1]).view(mx.float16).astype(mx.float32), rows(ids[t]).astype(mx.float32), hot(mx.array(r[t - 1]))), hot(mx.array(r[t])), mx.array(np.unpackbits(held[t], axis=1))
class Oracle(nn.Module):
    def __init__(s): super().__init__(); s.nh, s.ne = nn.RMSNorm(2048), nn.RMSNorm(2048); s.h, s.e, s.r = nn.Linear(2048, W), nn.Linear(2048, W, bias=False), nn.Linear(E, W, bias=False); s.n = nn.RMSNorm(W); s.a, s.b = nn.Linear(W, W), nn.Linear(W, W); s.m = nn.RMSNorm(W); s.o = nn.Linear(W, E); s.o.bias = mx.full((E,), -4.0)
    def __call__(s, h, e, r): z = s.h(s.nh(h)) + s.e(s.ne(e)) + s.r(r) * .3; z = z + s.b(nn.gelu(s.a(s.n(z)))); return s.o(s.m(z))
def loss(net, x, y, held): z = net(*x); free = 1 - held; return ((mx.logaddexp(0, z) - z * y) * free).sum() / free.shape[0]
def judge(net):
    res = {}
    for i in test:
        for a in range(WARM, 4096, 640):
            t = np.arange(a, min(a + 64, 4096)); x, y, held = batch(i, t); free = 1 - held; miss = np.array((y * free).sum(1)); z = mx.where(free > 0, net(*x), -mx.inf) if net else None
            if not net:   # the plain rival: the experts most used in the learning texts
                z = mx.where(free > 0, popular[None], -mx.inf)
            o = mx.argsort(-z, axis=1)[:, :150]; hit = np.array(mx.take_along_axis(y, o, axis=1)).cumsum(1); res.setdefault(data[i][0], []).append(np.c_[miss, hit[:, 19], hit[:, 39], hit[:, 79], hit[:, 149]])
    return {k: np.concatenate(v).mean(0) for k, v in res.items()}
def show(name, res): print(f"{name:22}", " | ".join(f"{('answers', 'book', 'code')[k]}: {v[0]:.0f} missing a token, named in 20/40/80/150: " + "/".join(f"{x / v[0]:.2f}" for x in v[1:]) for k, v in res.items()), flush=True)
if __name__ == "__main__":
    count = np.zeros(E)
    for i in train: count += np.bincount((data[i][3].astype(np.int64) + (np.arange(40) * 256)[None, :, None]).reshape(-1), minlength=E)
    popular = mx.array(count.astype(np.float32)); show("the most used", judge(None)); rng = np.random.default_rng(0)
    for share in map(float, sys.argv[4:]):
        mx.random.seed(0); part = train[:max(1, round(len(train) * share))]; net = Oracle(); mx.eval(net.parameters()); o = opt.AdamW(learning_rate=4e-4, weight_decay=.01); vg = nn.value_and_grad(net, loss); t0 = time.time(); n, B = 0, 256
        while time.time() - t0 < SEC:
            o.learning_rate = 4e-4 * min(1, (n + 1) / 50) * max(.05, 1 - (time.time() - t0) / SEC); parts = [batch(int(i), rng.integers(WARM, 4096, B // 4)) for i in rng.choice(part, 4)]
            x = tuple(mx.concatenate([p[0][k] for p in parts]) for k in range(3)); y, held = (mx.concatenate([p[k] for p in parts]) for k in (1, 2)); l, g = vg(net, x, y, held); o.update(net, g); mx.eval(net.parameters(), o.state, l); n += 1
        show(f"share {share:g}, {n} steps, {len(part) * 3840 // 1000}k tokens", judge(net)); net.save_weights(f"{D}/oracle-{W}-{share:g}.safetensors")
