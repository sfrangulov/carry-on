"""leave.py DATA [SLOTS...]: who should leave the pool? Reads per token under the engine's rule, under other half-lives and under the rule that knows the future (the one needed last leaves: nothing can be better). Pieces of real texts, the first 256 tokens do not count."""
import sys, glob, numpy as np
from concurrent.futures import ProcessPoolExecutor
E, WARM = 10240, 256; BASE = (np.arange(40) * 256)[None, :, None]
def run(a):
    f, slots, rule = a; r = np.load(f)["routes"].astype(np.int32); n = len(r); ids = (r + BASE).reshape(n, -1); held = np.zeros(E, bool); miss = 0
    if rule == "future":
        nxt = np.full((n + 1, E), n + 9999, np.int32)
        for t in range(n - 1, -1, -1): nxt[t] = nxt[t + 1]; nxt[t][ids[t]] = t
    else: hl, w = (np.array(x, np.float32) for x in rule); q = 2.0 ** (-1 / hl)[:, None]; use = np.zeros((len(hl), E), np.float32)
    for t in range(n):
        if t >= WARM: miss += int((~held[ids[t]]).sum())
        held[ids[t]] = True
        if rule != "future": use *= q; use[:, ids[t]] += 1
        over = int(held.sum()) - slots
        if over > 0: at = np.flatnonzero(held); v = -nxt[t + 1][at].astype(np.float32) if rule == "future" else w @ use[:, at]; v[np.isin(at, ids[t])] = np.inf if rule != "future" else v[np.isin(at, ids[t])]; held[at[np.argpartition(v, over - 1)[:over]]] = False
    return miss / (n - WARM)
RULES = {"engine 2/20/200": ((2, 20, 200), (1, .4, .05)), "future": "future", "1.5/10/60/500": ((1.5, 10, 60, 500), (1, .5, .15, .04)), "20/200": ((20, 200), (1, .15)), "2/20/200 heavier tail": ((2, 20, 200), (1, .5, .1)), "2/20/1000": ((2, 20, 1000), (1, .4, .03))}
if __name__ == "__main__":
    fs = [f for f in sorted(glob.glob(f"{sys.argv[1]}/*.npz")) if ".part" not in f]; kinds = sorted({f[:-4].rsplit("-", 1)[1] for f in fs}); fs = [f for k in kinds for f in [x for x in fs if x.endswith(k + ".npz")][:2]]
    with ProcessPoolExecutor(5) as ex:
        for slots in map(int, sys.argv[2:] or ["2260"]):
            for name, rule in RULES.items(): m = list(ex.map(run, [(f, slots, rule) for f in fs])); print(f"{slots} slots, {name:22} {np.mean(m):5.1f} reads a token | " + ", ".join(f"{k} {np.mean([x for x, f in zip(m, fs) if f.endswith(k + '.npz')]):.0f}" for k in kinds), flush=True)
