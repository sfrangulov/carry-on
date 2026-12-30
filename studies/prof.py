"""prof.py WIRED_GB: one pass repeated with every expert already in memory, so only the GPU and our own overhead are left."""
import sys, time, numpy as np, mlx.core as mx, dream
w = float(sys.argv[1]); mx.set_wired_limit(int(w * 1e9)) if w else None
e = dream.Engine(gb=3); ids = np.arange(5000, 5050); st = e.fresh(); e.read(ids, st); z = [c.state for c in st]
def fork():
    n = e.fresh()
    for a, b in zip(n, st): a.state = list(b.state)
    return n
for T in (1, 1, 2, 4, 8):
    toks = [100 + 7 * k for k in range(T)]
    for _ in range(2): h, s = e.step(toks, fork()); mx.eval(h)
    r = []; p = e.pool; p.missed = 0; need = [0.0]; f = p.need
    for _ in range(12):
        q = fork(); t = time.perf_counter(); h, s = e.step(toks, q); mx.eval(e.logits(h), s); r.append(time.perf_counter() - t)
    # the same graph with the slots known beforehand: no waiting for the router, one submission
    slots = []; sw = dream.Switch.__call__
    def rec(self, x, i, *a, **k): s_ = mx.array(self._pool.need(self._layer, np.array(i))); slots.append(s_); return self._pool.all(x, s_, *a, **k)
    dream.Switch.__call__ = rec; h, s = e.step(toks, fork()); mx.eval(h); it = [None]
    def play(self, x, i, *a, **k): return self._pool.all(x, next(it[0]), *a, **k)
    dream.Switch.__call__ = play; g = []
    for _ in range(12):
        q = fork(); it[0] = iter(slots); t = time.perf_counter(); h, s = e.step(toks, q); b = time.perf_counter(); mx.eval(e.logits(h), s); g.append((time.perf_counter() - t, b - t))
    dream.Switch.__call__ = sw
    print(f"wired {w} | {T} tokens: {1000 * np.median(r):.1f} ms a pass, without the 40 stops {1000 * np.median([x for x, _ in g]):.1f} (building the graph {1000 * np.median([x for _, x in g]):.1f}), misses {p.missed}", flush=True)
