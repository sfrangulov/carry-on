"""read_long.py TOKENS SETTING=VALUE[,...]...: a fresh long text with other constants of carry.py, in turn, twice, e.g. WIDE=512 STEP=1024,WIDE=2048."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import hashlib, time, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); a = tok.encode(open("README.md").read() + open("core/core.mm").read() + open("talk.py").read())[:int(sys.argv[1])]; res = {}
for k in range(2):
    for w in sys.argv[2:]: [setattr(carry, x.split('=')[0], int(x.split('=')[1])) for x in w.split(',')]; st = e.fresh(); mx.reset_peak_memory(); t = time.time(); h = e.read(a, st); res.setdefault(w, []).append((round(time.time() - t, 2), hashlib.sha256(np.array(h.astype(mx.float16).view(mx.uint16)).tobytes()).hexdigest()[:8], round(mx.get_peak_memory() / 1e9, 2)))
for w, v in res.items(): print(f"{w}: {len(a) / min(x[0] for x in v):.0f} tok/s {v}", flush=True)
