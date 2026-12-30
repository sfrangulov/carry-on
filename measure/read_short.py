"""read_short.py LENGTHS SMALL...: seconds for a short new piece after 3,000 tokens, with another border between the two ways of reading, in turn, best of three."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, dream
from talk import copied
from transformers import AutoTokenizer
e = dream.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); a = tok.encode(open("README.md").read())[:3000]; b = tok.encode(open("core/core.mm").read()); st = e.fresh(); e.read(a, st); res = {}
for k in range(3):
    for n in map(int, sys.argv[1].split(",")):
        for s in map(int, sys.argv[2:]): dream.SMALL = s; e.read(a[-400:], copied(st)); c = copied(st); t = time.time(); e.read(b[k * 900:k * 900 + n], c); res.setdefault((n, s), []).append(round(time.time() - t, 2))
for (n, s), v in res.items(): print(f"{n:4} tokens, belt from {s}: {min(v):.2f} s {v}", flush=True)
