"""read_mid.py LENGTHS [TIMES]: seconds to read a new piece of a text of 3,000 tokens already read, as an agent does; env OTHER: a folder with another carry.py to compare with."""
import os, sys; sys.path.insert(0, os.environ.get("OTHER", __file__.rsplit("/", 2)[0])); sys.path.append(__file__.rsplit("/", 2)[0])
import hashlib, time, numpy as np, mlx.core as mx, carry
from talk import copied
from transformers import AutoTokenizer
e = carry.Engine(gb=float(os.environ.get("GB", 4))); tok = AutoTokenizer.from_pretrained(e.model_path); a = tok.encode(open("README.md").read())[:3000]; b = tok.encode(open("core/core.mm").read() + open("talk.py").read()); st = e.fresh(); e.read(a, st)
for n in map(int, sys.argv[1].split(",")):
    took = []
    for k in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
        new = b[k * 700:k * 700 + n]; c = copied(st); e.pool.zero(); t = time.time(); h = e.read(new, c); w = time.time() - t; took.append((round(w, 2), round(e.pool.wait, 2), getattr(e.pool, "carried", 0), hashlib.sha256(np.array(h.astype(mx.float16).view(mx.uint16)).tobytes()).hexdigest()[:8]))
    print(f"{n:5} tokens: {min(t[0] for t in took):6.2f} s, {n / min(t[0] for t in took):5.0f} tok/s | (seconds, waiting for the SSD, experts brought, hash) {took}", flush=True)
