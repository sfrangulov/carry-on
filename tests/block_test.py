"""Blocks with wrong guesses rolled back must give what one token at a time gives; and the speed of a pass by its size."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import sys, time, numpy as np, mlx.core as mx, carry, core
from transformers import AutoTokenizer
n = int(sys.argv[1]) if len(sys.argv) > 1 else 200; e = carry.Engine(gb=3.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("README.md").read() * 40); N = int(sys.argv[2]) if len(sys.argv) > 2 else 40; rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
st = e.fresh(); e.read(ids[:n], st); c = core.Core(e); c.l.core_ahead(c.c, 0); c.begin(st, n); one = [core.real(c.step(ids[n + j:n + j + 1])).copy()[0] for j in range(N)]
p = lambda a: np.exp(a.astype(float) - a.max()) / np.exp(a.astype(float) - a.max()).sum(); kl = lambda P, Q: float((P * np.log((P + 1e-30) / (Q + 1e-30))).sum()); rng = np.random.default_rng(1)
for deep, T in [(d, T) for d in (1, 2, 0) for T in (1, 2, 3, 4, 6, 8)] * rounds:   # deep: how far the GPU runs ahead while it waits; one token at a time without that is the measure
    c = core.Core(e); c.l.core_ahead(c.c, deep); c.begin(st, n); j = 0; K = []; same = 0; keep = 0; c.stat[:] = 0; passes = 0
    while j + T < N:
        good = int(rng.integers(1, T + 1)); block = ids[n + j:n + j + good] + [1000 + k for k in range(T - good)]   # the tail is a wrong guess
        z = core.real(c.step(block, keep)); keep = good; passes += 1
        for k in range(good): K.append(kl(p(one[j + k]), p(z[k]))); same += bool(np.array_equal(one[j + k], z[k]))
        j += good
    print(f"ahead {deep}, T {T}: {len(K)} tokens in {passes} passes, KL mean {np.mean(K):.5f} max {np.max(K):.5f}, bit for bit {same}; GPU without the SSD {(c.stat[7] - c.stat[4]) / passes:.1f} ms a pass, SSD {c.stat[4] / passes:.1f}")
