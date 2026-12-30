"""head_test.py TEXTS.npz: the look-ahead head in the core, fed with the streams saved by studies/head_collect.py: how often is it right?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, dream, core
d = np.load(sys.argv[1]); e = dream.Engine(gb=1.4); c = core.Core(e); st = e.fresh(); e.read([1, 2, 3, 4, 5], st); c.begin(st, 5, 16); row = c.view("h", (8, 8192)); allhit = []
for name in [k[:-4] for k in d if k.endswith(".ids")]:
    ids, h, n = d[name + ".ids"].tolist(), d[name + ".h"].view(np.uint16), int(d[name + ".n"]); a = max(0, n - 1 - 256); c.past_of_head(np.ascontiguousarray(h[a:n - 1]), ids[a + 1:n]); hit = np.zeros((3, len(ids) - n - 4)); sure = []; t = time.time()
    for p in range(hit.shape[1]):
        row[0] = h[n - 1 + p]; g, q = c.guess([ids[n + p]], 3, 0); sure.append(q); r = [x == y for x, y in zip(g, ids[n + p + 1:])]; hit[:, p] = np.cumprod(r)
    allhit.append(hit); print(f"{name:6} right 1, 2, 3 ahead: {' '.join(f'{x:.2f}' for x in hit.mean(1))} | {1000 * (time.time() - t) / hit.size:.1f} ms a guess", flush=True)
print("all   ", np.concatenate(allhit, axis=1).mean(1).round(2))
