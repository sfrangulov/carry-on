"""ceiling.py [PIECES A KIND]: how much is there to win in the pool of the pack gsq? Experts waited for per token under the engine's rule, under other half-lives and under rules that know the future; with unasked reads too."""
import sys, glob, ctypes, os, numpy as np
from concurrent.futures import ThreadPoolExecutor
D = os.path.expanduser(os.environ.get("TRACES", "~/.cache/carry-on/lab/forecast"))
lib = ctypes.CDLL(f"{D}/sim.dylib"); P = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
SLOTS = {2: (714, 752, 96), 3: (1104, 1163, 96), 4: (1495, 1573, 96), 6: (2260, 2379, 118)}; KIND = np.load(f"{D}/kinds.npz")["kind"]; WARM = 512
ENGINE = ((2, 20, 200), (1, .4, .05)); kind_of = lambda f: f[:-4].rsplit("-", 1)[1]
def run(f, gb=4, rule=ENGINE, score=None, every=1, add=0.0, future=0, ahead=0, margin=0.0, horizon=99999, warm=WARM):
    """waited for, brought unasked, asked for, brought in vain: per token"""
    r = np.ascontiguousarray(np.load(f)["routes"]) if isinstance(f, str) else f; hl, w = (np.array(x, np.float32) for x in rule); out = np.zeros(4); s = np.array(SLOTS[gb], np.int32)
    lib.run(P(r, ctypes.c_uint8), len(r), P(KIND, ctypes.c_uint8), P(s, ctypes.c_int), 3, P(hl, ctypes.c_float), P(w, ctypes.c_float), len(hl), None if score is None else P(score, ctypes.c_float), every, ctypes.c_float(add), future, ahead, ctypes.c_float(margin), horizon, warm, P(out, ctypes.c_double)); return out
def pieces(D=D): return [f for f in sorted(glob.glob(f"{D}/[0-9]*.npz")) if ".part" not in f]
def table(name, fs, **how):
    with ThreadPoolExecutor(8) as ex: m = np.array(list(ex.map(lambda f: run(f, **how), fs)))
    kinds = sorted({kind_of(f) for f in fs}); print(f"{name:44} waits {m[:, 0].mean():5.1f} unasked {m[:, 1].mean():5.1f} in vain {m[:, 3].mean():4.1f} | " + ", ".join(f"{k} {np.mean([x[0] for x, f in zip(m, fs) if kind_of(f) == k]):.1f}" for k in kinds), flush=True); return m
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2; fs = pieces(); fs = [f for k in sorted({kind_of(f) for f in fs}) for f in [x for x in fs if kind_of(x) == k][:n]]; print(len(fs), "pieces,", np.mean([run(f)[2] for f in fs[:1]]), "experts a token")
    for gb in (3, 4, 6): table(f"{gb} GB, the engine's rule", fs, gb=gb); table(f"{gb} GB, leaves: the future known", fs, gb=gb, future=1)
    for name, rule in {"2/20/1000": ((2, 20, 1000), (1, .4, .03)), "2/20/200/1000": ((2, 20, 200, 1000), (1, .4, .05, .02)), "20/200": ((20, 200), (1, .15)), "4/40/400": ((4, 40, 400), (1, .4, .05)), "2/20/200 heavier tail": ((2, 20, 200), (1, .5, .1)), "2/30/300 heavier": ((2, 30, 300), (1, .6, .15)), "the last one used (LRU)": ((1,), (1,))}.items(): table("4 GB, " + name, fs, rule=rule)
    for a in (4, 8, 16, 32): table(f"4 GB, future, {a} unasked a token at most", fs, future=1, ahead=a)
    for h in (100,): table(f"4 GB, future, 16 unasked within {h} tokens", fs, future=1, ahead=16, horizon=h)
