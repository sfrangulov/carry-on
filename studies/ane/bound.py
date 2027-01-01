"""bound.py [TOKENS [TIMES]]: how much quicker would reading be if the GPU were rid of the products at the door of the recurrent layers?
Their results are kept from one reading (24 KB a token and layer) and handed over ready in the next, as the Neural Engine would do at best: the same numbers, so the same experts and the same bits. In turns with the ordinary reading."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import hashlib, time, numpy as np, mlx.core as mx, mlx.nn as nn, carry
from transformers import AutoTokenizer
n, times = (int(sys.argv[k]) if len(sys.argv) > k else v for k, v in ((1, 4096), (2, 3)))
e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("core/core.mm").read())[:n]; mode, kept = "plain", {}
class Door(nn.Module):
    def __init__(self, inner, key): super().__init__(); self._inner, self._key, self._at = inner, key, 0
    def __call__(self, x):
        if mode == "plain" or x.shape[1] == 1: return self._inner(x)
        k = (self._key, self._at); self._at += 1
        if mode == "keep": kept[k] = y = self._inner(x); mx.eval(y); return y
        return kept[k]
doors = []
for i, l in enumerate(e.layers):
    if l.is_linear:
        for name in ("in_proj_qkv", "in_proj_z"): d = Door(getattr(l.linear_attn, name), (i, name)); setattr(l.linear_attn, name, d); doors.append(d)
def go(m):
    global mode
    mode = m
    for d in doors: d._at = 0
    e.pool.zero(); t = time.perf_counter(); h = e.read(ids, e.fresh()); t = time.perf_counter() - t; return t, e.pool.wait, hashlib.sha256(np.array(h.astype(mx.float16).view(mx.uint16)).tobytes()).hexdigest()[:8]
go("keep"); got = {"plain": [], "ready": []}
for k in range(times):
    for m in (("plain", "ready") if k % 2 else ("ready", "plain")): got[m].append(go(m))
for m, r in got.items(): b = min(r); print(f"{len(ids)} tokens, {m}: best {b[0]:.2f} s, {len(ids) / b[0]:.0f} tok/s, of it waiting for the SSD {b[1]:.2f} | all {' '.join(f'{x[0]:.2f}' for x in r)} | {set(x[2] for x in r)}")
print(f"at most {min(got['plain'])[0] / min(got['ready'])[0]:.2f} times quicker; kept {sum(a.nbytes for a in kept.values()) / 1e9:.1f} GB, peak {mx.get_peak_memory() / 1e9:.1f} GB")
