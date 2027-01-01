"""repack.py: the experts of a layer packed again to the same 4 bits in groups of 64, so size, format and speed stay. What changes is how the codes are chosen.
ends      each group gets the scale that loses least, instead of its smallest and largest number
gauge     the 512 neurons of an expert may be reordered and scaled against each other without changing its answer: a form is chosen that loses least in packing
shaped    each column is rounded knowing the errors of the columns before it, on the inputs that really come to this expert (the same minimum as GPTQ, by one Cholesky factor)
choir     `down` of one expert after another is fitted to what is still missing in the sum of the eight, so each corrects its own faults and those of the others
x: inputs of the layer's experts (N, 2048), i: the router's choice (N, 8), s: its weights (N, 8)."""
import numpy as np, mlx.core as mx, time
F = mx.float32; CPU = mx.cpu
def q4(t, a, c): return mx.clip(mx.round((t - a) / c), 0, 15)
def fit(t, h=None, tries=(1, .95, .9, .85, .8, .75, .7), rounds=2):
    """t: ..., 64. Start and step of 16 levels with the least (weighted) squared loss. h: weight of each of the 64, broadcastable."""
    lo, hi = t.min(-1, keepdims=True), t.max(-1, keepdims=True); m = (lo + hi) / 2; h = mx.ones_like(t) if h is None else mx.broadcast_to(h, t.shape); H = h.sum(-1, keepdims=True); mt = (h * t).sum(-1, keepdims=True) / H; best = None
    for k in tries:
        c = mx.maximum((hi - lo) * k / 15, 1e-9); a = m - 7.5 * c
        for r in range(rounds + 1):
            q = q4(t, a, c); loss = (h * (q * c + a - t) ** 2).sum(-1, keepdims=True)
            if best is None: best = (loss, a, c)
            else: w = loss < best[0]; best = tuple(mx.where(w, n, o) for n, o in zip((loss, a, c), best))
            mx.eval(best)
            if r < rounds: mq = (h * q).sum(-1, keepdims=True) / H; c2 = (h * (q - mq) * (t - mt)).sum(-1, keepdims=True) / mx.maximum((h * (q - mq) ** 2).sum(-1, keepdims=True), 1e-12); c = mx.where(c2 > 1e-9, c2, c); a = mt - c * mq
    return half(best[1]), half(best[2])
def half(x): return x.astype(mx.float16).astype(F)   # scales are stored in 16 bits
def plain(W, batch=16):
    """W: B, rows, cols. Every group by itself."""
    if len(W) > batch:
        out = [plain(W[b:b + batch]) for b in range(0, len(W), batch)]; return mx.concatenate([o[0] for o in out]), [mx.concatenate([o[1][k] for o in out]) for k in range(3)]
    B, R, C = W.shape; t = W.astype(F).reshape(B, R, C // 64, 64); a, c = fit(t); q = q4(t, a, c); out = (q * c + a).reshape(B, R, C).astype(mx.float16), [q.astype(mx.uint8).reshape(B, R, C), c[..., 0], a[..., 0]]; mx.eval(out); return out
def factor(H):
    """H = M^T M with M lower triangular: the loss of column j is then its own error plus known shares of the earlier ones. Returns the shares C (B, n, n), strictly lower, and the weight of each column."""
    n = H.shape[-1]; L = mx.linalg.cholesky(H[:, ::-1, ::-1], stream=CPU); M = L[:, ::-1, ::-1].swapaxes(-1, -2); d = mx.diagonal(M, axis1=-2, axis2=-1); return mx.tril(M / d[..., None], -1), d * d
def shaped(W, H, target=None):
    """W: B, rows, cols (what to approach), H: B, cols, cols."""
    B, R, n = W.shape; W = W.astype(F); C, d = factor(H); mx.eval(C, d); E = []; Q = []; S = []; A = []; V = []
    for g in range(0, n, 64):
        t = W[:, :, g:g + 64]; t = t + mx.concatenate(E, -1) @ C[:, g:g + 64, :g].swapaxes(-1, -2) if g else t
        a, c = fit(t, d[:, None, g:g + 64]); w = W[:, :, g:g + 64]; c_in = C[:, g:g + 64, g:g + 64]; err = mx.zeros_like(t); qs = []
        for j in range(64):
            u = t[..., j:j + 1] + (err[..., :j] @ c_in[:, j:j + 1, :j].swapaxes(-1, -2) if j else 0); q = q4(u, a, c); e = w[..., j:j + 1] - (q * c + a); err = mx.concatenate([err[..., :j], e, err[..., j + 1:]], -1); qs.append(q)
        q = mx.concatenate(qs, -1); E.append(err); Q.append(q.astype(mx.uint8)); S.append(c); A.append(a); V.append(q * c + a); mx.eval(E[-1], Q[-1], c, a, V[-1])
    return mx.concatenate(V, -1), (mx.concatenate(Q, -1), mx.concatenate(S, -1), mx.concatenate(A, -1))
def act(g): return mx.sigmoid(g) * g
class Layer:
    """What every expert hears: its rows of x, their weights."""
    def __init__(self, W, x, i, s, rng=0):
        self.G, self.U, self.D = W; self.x = x; i, s = np.array(i), np.array(s.astype(F)); o = np.argsort(i.reshape(-1), kind="stable"); n = np.bincount(i.reshape(-1), minlength=256); at = np.concatenate([[0], np.cumsum(n)]); self.n = n
        self.at = [(o // 8)[at[e]:at[e + 1]] for e in range(256)]; self.rows = [mx.array(a) for a in self.at]; self.s = [mx.array(s.reshape(-1)[o[at[e]:at[e + 1]]])[:, None] for e in range(256)]; r = np.random.default_rng(rng).choice(len(x), min(4096, len(x)), replace=False); self.any = x[mx.array(r)].astype(F); self.s2 = float((s ** 2).mean())
    def heard(self, e): return self.x[self.rows[e]].astype(F)
    def say(self, e, G, U, D, x=None): x = self.heard(e) if x is None else x; return act(x @ G.T.astype(F)) * (x @ U.T.astype(F)), D
    def total(self, W):
        """The weighted sum of the eight for all tokens, in numpy's memory: MLX would copy the whole sum for each expert."""
        y = np.zeros((len(self.x), 2048), np.float32)
        for e in range(256):
            if self.n[e]: a, D = self.say(e, *[w[e] for w in W]); y[self.at[e]] += np.array(self.s[e] * (a @ D.T.astype(F)))
        return y
    def hessian_x(self, e, prior=.1):
        x = self.heard(e) * self.s[e] if self.n[e] else None; A = self.cov; H = (x.T @ x if x is not None else 0) + A * (prior * self.n.mean() * self.s2); return H + mx.eye(2048) * (mx.diagonal(H).mean() * .01)
    @property
    def cov(self):
        if not hasattr(self, "_cov"): self._cov = self.any.T @ self.any / len(self.any); mx.eval(self._cov)
        return self._cov
def error(y, ref): d = (y - ref).ravel(); r = ref.ravel(); return float(np.dot(d, d) / np.dot(r, r))
def gauge(G, U, D, order=None):
    """Columns of `down` to one length (the rows of `up` take the rest), neurons in the given order."""
    c = mx.linalg.norm(D.astype(F), axis=1) + 1e-9; U = U.astype(F) * c[..., None]; D = D.astype(F) / c[:, None]
    if order is not None: G, U, D = mx.take_along_axis(G, order[..., None], 1), mx.take_along_axis(U, order[..., None], 1), mx.take_along_axis(D, order[:, None], 2)
    return G.astype(F), U, D
def repack_gu(L, G, U, how="shaped", batch=16, prior=.1):
    """gate and up hear the same input, so they share the factor."""
    out = [[], []]; codes = [[], []]
    for b in range(0, 256, batch):
        W = mx.concatenate([G[b:b + batch], U[b:b + batch]], 1).astype(F); V, c = shaped(W, mx.stack([L.hessian_x(e, prior) for e in range(b, b + batch)])) if how == "shaped" else plain(W); V = V.astype(mx.float16)
        for j, sl in enumerate((slice(0, 512), slice(512, 1024))): out[j].append(V[:, sl]); codes[j].append([k[:, sl] for k in c]); mx.eval(out[j][-1], codes[j][-1])
    return [mx.concatenate(o) for o in out], [[mx.concatenate([c[k] for c in cs]) for k in range(3)] for cs in codes]
def hessian_a(L, e, Gq, Uq, prior=.1):
    a = act(L.any @ Gq.T) * (L.any @ Uq.T); P = a.T @ a / len(a) * (prior * L.n.mean() * L.s2); return P
def repack_d(L, Gq, Uq, D, batch=32, prior=.1):
    """`down` by itself: loses least on what its own neurons say."""
    V, C = [], []
    for b in range(0, 256, batch):
        H = []
        for e in range(b, b + batch): a = L.say(e, Gq[e], Uq[e], None)[0] * L.s[e] if L.n[e] else mx.zeros((1, 512)); h = a.T @ a + hessian_a(L, e, Gq[e], Uq[e], prior); H.append(h + mx.eye(512) * (mx.diagonal(h).mean() * .01))
        v, c = shaped(D[b:b + batch], mx.stack(H)); v = v.astype(mx.float16); V.append(v); C.append(c); mx.eval(v, c)
    return mx.concatenate(V), [mx.concatenate([c[k] for c in C]) for k in range(3)]
def choir(L, Gq, Uq, D, want, start=None, sweeps=1, prior=.1, pull=1.0, order=None):
    """want: N, 2048, what the eight together must say. One expert after another, the busiest first."""
    Dq = [None] * 256; C = [None] * 256; cur = [None] * 256; start = D if start is None else start
    left = want - L.total((Gq, Uq, start)); A = {}; busy = np.argsort(-L.n) if order is None else order; log = []
    for sw in range(sweeps):
        for k, e in enumerate(map(int, busy)):
            now = (Dq[e] if Dq[e] is not None else start[e]).astype(F)
            if not L.n[e]: P = hessian_a(L, e, Gq[e], Uq[e], prior); v, c = shaped(D[e:e + 1], (P + mx.eye(512) * (mx.diagonal(P).mean() * .01))[None]); Dq[e] = v[0]; C[e] = [x[0] for x in c]; mx.eval(v, c); continue
            a = L.say(e, Gq[e], Uq[e], None)[0] * L.s[e]; P = hessian_a(L, e, Gq[e], Uq[e], prior); h = a.T @ a; H = h + P + mx.eye(512) * (mx.diagonal(h + P).mean() * .01); r = mx.array(left[L.at[e]]) + a @ now.T   # what this expert would have to say
            d0 = D[e].astype(F); step = mx.linalg.solve(H, a.T @ (r - a @ d0.T), stream=CPU); goal = d0 + pull * step.T; v, c = shaped(goal[None], H[None]); new = v[0]; left[L.at[e]] += np.array(a @ (now - new).T); Dq[e] = new; C[e] = [x[0] for x in c]; mx.eval(new, C[e])
        log.append(float(np.dot(left.ravel(), left.ravel())))
    return mx.stack(Dq), [mx.stack([c[k] for c in C]) for k in range(3)], log
