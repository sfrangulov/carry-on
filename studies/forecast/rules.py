"""rules.py TRIES PIECES: the best simple rule, so that the network has a fair rival: half-lives and weights drawn at random around the engine's, judged on pieces to learn from, the best ones checked on others."""
import sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from ceiling import run, pieces, ENGINE, table
fs = pieces()[:int(sys.argv[2])]; a, b = fs[::2], fs[1::2]; rng = np.random.default_rng(0); R = [ENGINE, ((1, 3, 20, 200), (1, 1, .4, .05))]
for _ in range(int(sys.argv[1])):
    k = int(rng.integers(2, 5)); hl = np.sort(np.exp(rng.uniform(np.log(.7), np.log(600), k))); w = hl ** -rng.uniform(.4, 1.4) * np.exp(rng.normal(0, .4, k)); R.append((tuple(hl.round(2)), tuple((w / w[0]).round(4))))
with ThreadPoolExecutor(9) as ex: m = np.array(list(ex.map(lambda j: run(a[j[1]], rule=R[j[0]])[0], [(i, j) for i in range(len(R)) for j in range(len(a))]))).reshape(len(R), -1).mean(1)
for i in [0, *np.argsort(m)[:4]]: print(f"{m[i]:.2f} on the pieces it was chosen on, {np.mean([run(f, rule=R[i])[0] for f in b]):.2f} on others", *(tuple(float(x) for x in y) for y in R[i]), flush=True)
