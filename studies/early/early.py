"""early.py LENGTHS [PIECES [TIMES]]: does it pay to bring the first two layers for reading while the agent's command still runs?
One turn of an agent: 80 tokens written, a pause, LENGTHS new tokens read, 50 tokens written. The same turn with the early load and without, in turns; the written tokens are given, so both do the same work.
Times: the best of TIMES for each piece, then the mean over the pieces; the experts brought after the text has come do not depend on what else the Mac does."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import hashlib, time, numpy as np, mlx.core as mx, carry, core
from talk import copied
from transformers import AutoTokenizer
P = carry.Pool; begin = P.start; P.primed = False
def early(p):
    begin(p); p.reached = 0; p.primed = True; p.go_on()   # layer 1 may come as soon as layer 0 is here
def start(p):
    if p.primed: p.primed = False
    else: begin(p)
def release(p):   # no long text came: what was brought stays in the pool as ordinary experts
    if p.primed: p.primed = False; p.stop()
P.start = start
e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); pool = e.pool
a = tok.encode(open("README.md").read())[:3000]; b = tok.encode(open("core/core.mm").read() + open("talk.py").read()); st = e.fresh(); e.read(a, st); c = core.Core(e)
def feed(s, ids, n):
    c.begin(s, n); m, t = c.stat[1], time.perf_counter()
    for x in ids: c.step([x])
    t = time.perf_counter() - t; m = c.stat[1] - m; c.end(s); return t, m
pieces, times = (int(sys.argv[k]) if len(sys.argv) > k else v for k, v in ((2, 2), (3, 3)))
for n in map(int, sys.argv[1].split(",")):
    got = np.zeros((2, pieces, times, 4)); bits = [set() for _ in range(pieces)]
    for j in range(times):
        for k in range(pieces):
            x = b[k * 1500:k * 1500 + n + 130]
            for on in ((0, 1) if (j + k) % 2 else (1, 0)):
                s = copied(st); feed(s, x[:80], 3000)
                if on: early(pool)
                time.sleep(.6); had, asked, t = pool.carried, pool.missed, time.perf_counter()
                if n <= carry.SMALL: release(pool)
                h = e.read(x[80:80 + n], s); r = time.perf_counter() - t; ssd = pool.carried - had + pool.missed - asked; w, m = feed(s, x[80 + n:], 3080 + n); got[on, k, j] = r, w, ssd, m
                bits[k].add(hashlib.sha256(np.array(h.astype(mx.float16).view(mx.uint16)).tobytes()).hexdigest()[:8])
    best = got[..., :2].min(2).mean(1); num = got[..., 2:].mean((1, 2))
    for on in (0, 1): print(f"{n:5} tokens, {'early' if on else 'as now':6}: reading {best[on, 0]:.2f} s, 50 tokens after it {best[on, 1]:.2f} s | experts from the SSD: reading {num[on, 0]:.0f}, writing {num[on, 1]:.0f} | all readings {' '.join(f'{v:.2f}' for v in got[on, ..., 0].reshape(-1))}", flush=True)
    print(f"      early against now: reading {1e3 * (best[1, 0] - best[0, 0]):+.0f} ms, writing {1e3 * (best[1, 1] - best[0, 1]):+.0f} ms | same bits: {all(len(q) == 1 for q in bits)}", flush=True)
