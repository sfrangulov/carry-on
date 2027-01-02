"""room_test.py: slots come in three sizes, and a layer whose size is rare has only 96 of them. Is there always room for the experts of a text, however different its tokens are, and does everybody asked for lie in a slot of his own size? Only the books of the pool: no model in memory, no GPU, some seconds. Needs the pack gsq for its list of sizes."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, types
import numpy as np, carry
from carry import EXPERTS, LAYERS, SMALL, mx
HOME = os.path.expanduser("~/.cache/carry-on/qwen4-35b-a3b-gsq"); kinds = json.load(open(HOME + "/index.json"))["experts"]; bad = 0
class Books(carry.Pages):
    def take(self, pages):
        real = mx.zeros; mx.zeros = lambda shape, kind: real((1, 1), kind)
        try: super().take(pages)
        finally: mx.zeros = real
    def whole(self, job): pass
def check(name, ok, more=""): global bad; bad += not ok; print("right" if ok else "WRONG", "|", name, more, flush=True)
def apart(rng, n): return np.concatenate([rng.permutation(EXPERTS) for _ in range(-(-n * 8 // EXPERTS))])[:n * 8].reshape(n, 8)   # tokens that share as few experts as can be
def short(p, l, r):   # as carry.Switch takes a text of up to SMALL tokens
    n = max(1, int(p.many[p.kind[l]]) // 12)
    for a in range(0, len(r), n):
        u = np.unique(r[a:a + n]); p.need(l, r[a:a + n].reshape(1, -1, 8)); s = p.where[l, u]
        if (s < 0).any() or (p.owner[s] != l * EXPERTS + u).any() or (p.sort[s] != p.kind[l]).any(): raise LookupError(f"layer {l}: an expert is missing")
def long(p, R):   # as Engine.ride does with more tokens: the belt is there, the best of each layer stay
    p.drop(np.arange(p.BELT)); lay = lambda n: types.SimpleNamespace(layer=n, had=p.where[n].copy(), here=np.ones(EXPERTS, bool), page=np.zeros(EXPERTS, np.int64)); p.copies = types.SimpleNamespace(map=lambda *a: []); p.belt = [lay(0), None]
    for l in range(LAYERS):
        if l + 1 < LAYERS: p.belt[(l + 1) % 2] = lay(l + 1)
        p.now += 1; p.keep(l, R[l])
for gb in (2, 3, 4):
    p = Books(HOME, kinds, gb); rng = np.random.default_rng(1)
    for name, way in (("short", lambda: [short(p, l, apart(rng, int(n))) for n in rng.integers(1, SMALL + 1, 20) for l in range(LAYERS)]), ("long", lambda: [long(p, [apart(rng, int(n)) for _ in range(LAYERS)]) for n in rng.integers(SMALL + 1, 2000, 20)])):
        try: way(); e = ""
        except (AssertionError, LookupError) as x: e = f"{type(x).__name__} {x}"
        check(f"{gb} GB, slots {p.many.tolist()}, 20 {name} texts", not e, e)
print("all right" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
