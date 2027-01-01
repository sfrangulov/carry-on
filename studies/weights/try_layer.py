"""try_layer.py LAYER [MAX_LEARN]: every way of repacking on one layer, judged on texts that were not used for the choice: what share of the experts' answer is error (squares)."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *; import repack as R
l = int(sys.argv[1]); z = mx.load(os.path.expanduser(f"~/.cache/carry-on/heard/{l:02d}.npz")); n = int(z["learn"].item()); m = min(n, int(sys.argv[2]) if len(sys.argv) > 2 else n); x, i, s = z["x"], z["i"].astype(mx.int32), z["s"]; mx.set_cache_limit(2_000_000_000)
W = original_experts(l); A = R.Layer(W, x[:m], i[:m], s[:m]); B = R.Layer(W, x[n:], i[n:], s[n:]); ya, yb = A.total(W), B.total(W); print(f"layer {l}: {m} tokens to learn from, {len(B.x)} for the exam; tokens an expert heard: {np.percentile(A.n, [0, 10, 50, 90, 100]).astype(int)}", flush=True); t0 = time.time(); base = [None]
def show(name, V):
    global t0
    mx.eval(V); d = time.time() - t0; a, b = R.error(A.total(V), ya), R.error(B.total(V), yb); base[0] = base[0] or b; print(f"{name:44} error {100 * b:.3f}% on the exam ({100 * a:.3f}% on the texts heard), {b / base[0]:.2f} of ours | {d:.1f} s, {mx.get_peak_memory() / 1e9:.1f} GB", flush=True); mx.set_memory_limit(7_000_000_000); t0 = time.time()
show("ours now", pack_experts(l)); G, U, D = W
pg, pu = (R.plain(w)[0] for w in (G, U)); pd = R.plain(D)[0]; show("ends", (pg, pu, pd))
_, gU, gD = R.gauge(G, U, D); gpu, gpd = R.plain(gU)[0], R.plain(gD)[0]; show("ends, neurons of one length", (pg, gpu, gpd))
(sg, su), _ = R.repack_gu(A, G, gU); show("gate and up shaped, down by ends", (sg, su, gpd))
sd, _ = R.repack_d(A, sg, su, gD); show("all shaped", (sg, su, sd))
h = mx.stack([mx.diagonal((lambda a: a.T @ a)(R.act(A.any @ G[e].T.astype(R.F)) * (A.any @ gU[e].T))) for e in range(256)]); o = mx.argsort(-h, -1); G2, U2, D2 = R.gauge(G, U, D, o); mx.eval(G2, U2, D2); t0 = time.time()
(og, ou), _ = R.repack_gu(A, G2, U2); od, _ = R.repack_d(A, og, ou, D2); show("all shaped, loud neurons first", (og, ou, od))
o = mx.argsort(h, -1); G3, U3, D3 = R.gauge(G, U, D, o); mx.eval(G3, U3, D3); t0 = time.time(); (qg, qu), _ = R.repack_gu(A, G3, U3); qd, _ = R.repack_d(A, qg, qu, D3); show("all shaped, loud neurons last", (qg, qu, qd)); del qg, qu, qd, G3, U3, D3
for prior in (.1, 1.):
    for pull in (1.,):
        cd, _, log = R.choir(A, og, ou, D2, ya, start=od, sweeps=1, prior=prior, pull=pull); show(f"choir, prior {prior}, pull {pull}", (og, ou, cd))
