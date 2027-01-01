"""once_test.py [LONG]: reading and writing in turns, a branch from the middle, a talk loaded again: a fingerprint of every state and text on the way, and the memory each step takes.
Run before and after a change of how the state is kept: the fingerprints must be the same to the bit. LONG: tokens of the long text, 20,000 by default."""
import ctypes, glob, hashlib, os, sys, time; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import mlx.core as mx, numpy as np, carry
from talk import copied
from transformers import AutoTokenizer
LONG = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; LIB = ctypes.CDLL(None)
def used(): a = (ctypes.c_uint64 * 40)(); LIB.proc_pid_rusage(os.getpid(), 4, a); return a[9] / 1e9, a[35] / 1e9   # what the process holds now, and the most since clear()
def clear(): LIB.proc_reset_footprint_interval(os.getpid())
def tail(raw, n): return raw[:, raw.shape[1] - n:] if n and raw is not None else None   # of the raw index keys only those of the unfinished block of 4 tokens count
def mark(state):
    h = hashlib.sha256()
    for c in state:
        s = c.cache if isinstance(c, carry.ArraysCache) else (*c.state[:2], tail(c.state[2], c.offset % 4), c.state[4])
        for x in s:
            if isinstance(x, mx.array): h.update(np.array(mx.contiguous(x.view(mx.uint16) if x.dtype == mx.float16 else x)).tobytes()); mx.clear_cache()
    return h.hexdigest()[:12]
e = carry.Engine(gb=2.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode("\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(".venv/lib/python3*/site-packages/mlx_vlm/models/qwen*/language.py"))))
def show(what, state, t, out=None): d = time.time() - t; now, top = used(); print(f"{what:34} {mark(state)}{' ' + hashlib.sha256(str(out).encode()).hexdigest()[:8] if out else ' ' * 9} | {d:6.2f} s, holds {now:5.2f} GB, at most {top:5.2f}", flush=True); clear()
def read(what, part, state): t = time.time(); e.read(part, state); show(what, state, t)
def write(what, last, state, past, n): t = time.time(); out = list(e.write(last, state, len(past), n, (), past)); show(what, state, t, out); return [*past, *last, *out][:e.length]
clear(); s = e.fresh(); read("1,500 tokens", ids[:1500], s); mid = copied(s); read("700 more, over 2,048", ids[1500:2200], s); read("5 more", ids[2200:2205], s)
past = write("writes 60", ids[2205:2208], s, ids[:2205], 60); read("600 more", ids[3000:3600], s); past = write("writes 30", ids[3600:3601], s, past + ids[3000:3600], 30)
read("another way from 1,500", ids[5000:5900], mid); write("writes 40 there", ids[5900:5902], mid, ids[:1500] + ids[5000:5900], 40); write("and 20 more here", ids[3700:3701], s, past, 20); del mid
s = e.fresh(); read(f"{LONG:,} tokens", ids[:LONG], s); past = write("writes 100", ids[LONG:LONG + 1], s, ids[:LONG], 100); read("3,000 more", ids[LONG + 1:LONG + 3001], s); write("writes 100", ids[LONG + 3001:LONG + 3002], s, past + ids[LONG + 1:LONG + 3001], 100)
