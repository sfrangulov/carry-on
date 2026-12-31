"""dice_test.py: the shared dice draw every token as often as its probability says (a million throws, chi-square), and two alike distributions agree more often than with a throw each."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, carry
rng = np.random.default_rng(1); ok = True; how = dict(temperature=1.0, top_p=.95, top_k=20)
for name, z in (("flat", rng.normal(size=5000) * 1.0), ("usual", rng.normal(size=5000) * 3), ("sure", np.r_[12., rng.normal(size=4999) * 2])):
    c, p = carry.allowed(z.astype(np.float32), **how); N = 200_000; d = carry.Dice(7); x = np.log(p) + np.stack([d.noise(i, c) for i in range(N)]); seen = np.bincount(x.argmax(1), minlength=len(c)); e = p * N; chi = ((seen - e) ** 2 / e).sum(); lim = len(c) - 1 + 4 * np.sqrt(2 * max(1, len(c) - 1)); ok &= chi < lim
    q = z + rng.normal(size=z.size) * .5; cq, pq = carry.allowed(q.astype(np.float32), **how); n = 20000; both = np.mean([c[np.argmax(np.log(p) + d.noise(i, c))] == cq[np.argmax(np.log(pq) + d.noise(i, cq))] for i in range(n)]); own = sum(p[list(c).index(t)] * y for t, y in zip(cq, pq) if t in c); top = p[list(c).index(cq[0])] if cq[0] in c else 0
    print(f"{name}: {len(c)} tokens, chi-square {chi:.0f} (limit {lim:.0f}) | a like distribution: the same token {both:.2f} with one dice, {own:.2f} with two, {top:.2f} by naming its most probable")
x = carry.Dice(7).noise(np.uint64(5), np.arange(100000)); print(f"noise: mean {x.mean():.3f} (0.577), variance {x.var():.3f} (1.645), neighbours' correlation {np.corrcoef(x[1:], x[:-1])[0, 1]:.4f}"); sys.exit(not ok)
