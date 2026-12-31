"""The choice of a token against the plain way of writing it: sort everything, take the first k. Same tokens, same chances, same draws, for the whole vocabulary and for the look-ahead head's part of it. No model needed, 20 s."""
import os, sys, time, statistics as s, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import carry
def plain(z, temperature, top_p=1.0, top_k=0, min_p=0.0):
    c = np.argsort(-z, kind="stable"); c = c[z[c] > z.max() - np.float32(20 * temperature)][:top_k or None]; p = np.exp((z[c] - z.max()).astype(np.float64) / temperature); p /= p.sum()
    keep = (np.cumsum(p) - p < top_p) & (p >= min_p * p[0]); keep[0] = True; return c[keep], p[keep] / p[keep].sum()
rng, d, bad, n, tk = np.random.default_rng(3), carry.Dice(1), 0, 0, {"plain": [], "ours": []}; words = np.sort(rng.permutation(248320)[:65536])
for how in (dict(temperature=1.0, top_k=20, top_p=.95), dict(temperature=.6, top_k=20, top_p=.95), dict(temperature=1.0, top_k=1), dict(temperature=1.3, top_k=200, min_p=.05), dict(temperature=.6, top_p=.95), dict(temperature=.05, top_k=20)):
    for i in range(60):
        size = (248320, 65536, 900)[i % 3]; x = rng.normal(0, rng.uniform(.5, 3), size); x[rng.integers(0, size, 40)] += rng.exponential(5, 40); x = x.astype(np.float16).astype(np.float32)   # float16 brings many equals
        t = time.perf_counter(); a = plain(x, **how); u = time.perf_counter(); b = carry.allowed(x, **how); v = time.perf_counter(); n += 1; bad += not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
        if size == 248320 and how.get("top_k") == 20: tk["plain"].append(u - t); tk["ours"].append(v - u)
        if size == 65536:   # the head's part spread over the whole vocabulary draws the same token
            f = np.full(248320, -np.inf, np.float32); f[words] = x; bad += carry.pick(f, d, i, **how) != carry.pick(x, d, i, words=words, **how)
print(f"{n} cases, wrong: {bad}; {1e3 * s.median(tk['ours']):.2f} ms in place of {1e3 * s.median(tk['plain']):.2f}"); sys.exit(bool(bad))
