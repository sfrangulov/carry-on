"""empty.py [ROUNDS]: what do the steps of a pass cost that do nothing? The same tokens again and again, every expert in the pool, the run ahead encoded 0, 1 or 2 layers deep and never used. Median GPU time of a pass."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, carry, core
from transformers import AutoTokenizer
from talk import copied
e = carry.Engine(gb=3.0); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("README.md").read()); n = 300; st = e.fresh(); e.read(ids[:n], st); c = core.Core(e); res = {}
for r in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    for T in (1, 2, 4):
        for deep in (0, 1, 2):
            c.l.core_ahead(c.c, deep); c.begin(copied(st), n)
            for k in range(30):
                g, w, m = c.stat[7], c.stat[4], c.stat[1]; c.step(ids[n:n + T], 0)   # keep 0: the same place in the text every time
                if k > 4 and c.stat[1] == m: res.setdefault((T, deep), []).append(c.stat[7] - g)
for T in (1, 2, 4): print(f"T {T}: " + ", ".join(f"depth {d}: {np.median(res[T, d]):.2f} ms (fastest {min(res[T, d]):.2f}, {len(res[T, d])} passes)" for d in (0, 1, 2)))
