"""One talk of 2026-12-31 from its saved states (they are gone some day): the places of the Chinese words again, from the state the server had and from a fresh reading."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import glob, os, time, numpy as np
import carry, core, talk
f = {os.path.getsize(p) // 4: p for p in glob.glob(talk.STATES + "/*.ids")}
ids = np.fromfile(f[27036], np.int32).tolist(); n0 = 13294; assert np.fromfile(f[n0], np.int32).tolist() == ids[:n0]
t = talk.Talk(gb=4.0, save=False); e = t.e; far = t.held_back(-1.0) < 0; e.fit(True, n0); had, st = t.recall(ids[:n0 + 1]); print("state of the server:", len(had), flush=True); c = core.Core(e)
def odds(z):
    k = np.argpartition(-z, 19)[:20]; k = k[np.argsort(-z[k])]; p = np.exp((z[k] - z[k[0]]).astype(np.float64)); p /= p.sum(); n = max(1, int((np.cumsum(p) - p < .95).sum())); p = p[:n] / p[:n].sum(); return p[far[k[:n]]].sum(), z[far].max() - z[~far].max()
def go(st, a, b, keep):
    c.begin(st, a); out = []; Z = {}
    for i in range(a, b, 8):
        z = core.real(c.step(ids[i:min(b, i + 8)]))
        for j in range(len(z)): out.append(odds(z[j])); (i + j) in keep and Z.__setitem__(i + j, z[j].copy())
    return np.array(out), Z
def show(name, o, Z, a):
    print(name, f"{len(o)} tokens, expected far {o[:, 0].sum():.2f}, largest chances {np.sort(o[:, 0])[-4:].round(3)}", flush=True)
    for i, z in Z.items(): x = ids[i + 1]; r = int((z > z[x]).sum()); k = np.argsort(-z)[:4]; print(f"   {i + 1}: {t.tok.decode(ids[i - 3:i + 2])!r}: the written one is number {r + 1}, {z[x] - z.max():+.1f} from the best; before it: {[t.tok.decode([int(q)]) for q in k]}", flush=True)
b = 14600; keep = {14433, 14531}
o, Z1 = go(st, n0, b, keep); show("state of the server:", o, Z1, n0)
s = e.fresh(); t0 = time.time(); e.read(ids[:6700], s); s2 = talk.copied(s); e.read(ids[6700:n0], s); print(f"read afresh in {time.time() - t0:.0f} s", flush=True)
o, Z2 = go(s, n0, b, keep); show("read afresh:", o, Z2, n0); print("apart in logits:", {i + 1: float(np.abs(Z1[i] - Z2[i]).max().round(2)) for i in keep})
o, Z = go(s2, 6700, 7000, {6886}); show("the first one, afresh:", o, Z, 6700)
