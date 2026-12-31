"""broken_test.py: a reading that is broken off in the middle must not spoil the next one; the same text gives the same bits before and after, whatever the pool holds."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=2.0); tok = AutoTokenizer.from_pretrained(e.model_path); a = tok.encode(open("README.md").read())[:900]; b = tok.encode(open("core/core.mm").read())[:700]; bits = lambda h: np.array(h.astype(mx.float16).view(mx.uint16)); first = bits(e.read(a, e.fresh())); ok = True
class Stop(Exception): pass
for at in (0, 1, 2, 17, 38, 39):
    def tick(i, h):
        if i == at: raise Stop
    try: e.read(b, e.fresh(), tick)
    except Stop: pass
    same = np.array_equal(bits(e.read(a, e.fresh())), first); ok &= same; print(f"broken off after layer {at}: the next reading has the same bits: {same}", flush=True)
out = [list(e.write(a[-4:], (lambda s: (e.read(a[:-4], s), s)[1])(e.fresh()), len(a) - 4, 40, (), a[:-4])) for _ in range(2)]; ok &= out[0] == out[1]; print("written twice the same:", out[0] == out[1]); sys.exit(not ok)
