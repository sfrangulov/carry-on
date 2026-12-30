"""learn_pool.py DIR OUT: teach the pool which experts come back. Logistic regression and a small network on the history of each expert; writes scores for pool_sim."""
import sys, glob, os, numpy as np, mlx.core as mx, mlx.nn as nn, mlx.optimizers as opt
D, OUT = sys.argv[1:3]; TEST = ("ru", "code", "edit", "math"); H = 40; HL = (2, 6, 20, 60, 200); rng = np.random.default_rng(0); os.makedirs(OUT, exist_ok=True)
def features(z):
    """After every pass of two tokens: tokens' history for each expert. z: tokens x 40 x 256."""
    T = len(z) // 2 * 2; z = z[:T].astype(np.float32); s = np.sort(z, axis=-1); eighth, best = s[..., -8:-7], s[..., -1:]; use = (z >= eighth).astype(np.float32); near = np.exp(np.minimum(z - eighth, 0) * 1.0); share = np.exp(z - best); share /= np.sort(share, axis=-1)[..., -8:].sum(-1, keepdims=True)
    F = np.zeros((T // 2, 40, 256, 2 * len(HL) + 4), np.float32); a = np.zeros((40, 256, len(HL)), np.float32); b = a.copy()
    for q in range(T // 2):
        for t in (2 * q, 2 * q + 1):
            for k, h in enumerate(HL): g = 2 ** (-1 / h); a[..., k] = a[..., k] * g + use[t]; b[..., k] = b[..., k] * g + near[t]
        F[q, ..., :5] = a; F[q, ..., 5:10] = b; F[q, ..., 10] = np.maximum(z[2 * q], z[2 * q + 1]) - np.maximum(eighth[2 * q], eighth[2 * q + 1]); F[q, ..., 11] = near[2 * q + 1]; F[q, ..., 12] = share[2 * q:2 * q + 2].max(0); F[q, ..., 13] = 1
    nxt = np.full((T // 2, 40, 256), 1e6, np.float32); d = np.full((40, 256), 1e6, np.float32); u2 = np.maximum(use[::2], use[1::2])
    for q in range(T // 2 - 1, -1, -1): nxt[q] = d; d = np.where(u2[q] > 0, 1, d + 1)
    return F, nxt * 2, use
files = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(D + "/*.npy"))}; X, Y, keep = [], [], {}
for k, z in files.items():
    F, n, use = features(z); q = np.arange(10, len(F) - H // 2); f, y = F[q].reshape(-1, F.shape[-1]), (n[q] <= H).reshape(-1)
    if k in TEST: keep[k] = F
    else: i = rng.choice(len(y), min(len(y), 400000), replace=False); X.append(f[i]); Y.append(y[i])
X, Y = np.concatenate(X), np.concatenate(Y).astype(np.float32)
def shape(F): L = np.log(F[..., :10] + .02); return np.concatenate([L, np.clip(F[..., 10:11], -8, 4), F[..., 11:13], F[..., :5] * .2], axis=-1)
mu, sd = shape(X).mean(0), shape(X).std(0) + 1e-6
def fit(model, steps=1500):
    o = opt.Adam(3e-3); loss = lambda m, x, y: nn.losses.binary_cross_entropy(m(x)[:, 0], y, with_logits=True).mean(); g = nn.value_and_grad(model, loss); x, y = mx.array((shape(X) - mu) / sd), mx.array(Y)
    for s in range(steps): i = mx.random.randint(0, len(Y), (16384,)); l, gr = g(model, x[i], y[i]); o.update(model, gr); mx.eval(model.parameters(), o.state, l)
    return float(l)
line, net = nn.Linear(len(mu), 1), nn.Sequential(nn.Linear(len(mu), 24), nn.ReLU(), nn.Linear(24, 1)); print("reused within", H, f"tokens: {Y.mean():.3f} | loss of the line {fit(line):.4f}, of the network {fit(net):.4f}", flush=True)
print("line:", " ".join(f"{v:.3f}" for v in (np.array(line.weight)[0] / sd)))
for k, F in keep.items():
    x = mx.array((shape(F) - mu) / sd); old = F[..., 0] + .4 * F[..., 2] + .05 * F[..., 4]
    for name, v in (("old", old), ("near", F[..., 5] + .4 * F[..., 7] + .05 * F[..., 9]), ("line", np.array(line(x))[..., 0]), ("net", np.array(net(x))[..., 0])): v.reshape(len(F), -1).astype(np.float32).tofile(f"{OUT}/{k}.{name}.f32")
    z = files[k][:2 * len(F)]; o = np.argsort(-z.astype(np.float32), axis=-1, kind="stable")[..., :8].astype(np.int32); o.tofile(f"{OUT}/{k}.top.i32")
