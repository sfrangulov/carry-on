"""runahead_test.py TASK TOKENS: a layer lacks some experts. Go on without them for a few layers, only to learn which experts those will want:
how many of their real misses does that name, and how many reads are for nothing? Cache of 4 GB, the engine's own rule."""
import sys, numpy as np, mlx.core as mx, dream, bench
from mlx_vlm.models.cache import ArraysCache
from talk import copied
from transformers import AutoTokenizer
task, N = sys.argv[1], int(sys.argv[2]); FAR = 3; e = dream.Engine(gb=4, draft=None); V, pool = e.V, e.pool; tok = AutoTokenizer.from_pretrained(e.model_path)
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": bench.TASKS[task]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); h, _ = e.read(ids, st); b = int(mx.argmax(e.logits(h)[-1]).item())
hit, real, waste, waits = np.zeros(FAR), np.zeros(FAR), np.zeros(FAR), 0
for k in range(N):
    a = mx.array([[b]]); h = mx.tile(e.embed(np.array([[b]])), (1, 1, 4)); named = {}
    for i, (l, c) in enumerate(zip(e.layers, st)):
        old = pool.where[i].copy(); x, hh, w, idx, s, shared = V.front(l, h, a, c); id_ = np.array(idx); miss = {int(q) for q in id_.reshape(-1) if old[q] < 0}
        for d in range(1, FAR + 1):
            if (i, d) in named and k >= 20: g, was = named[i, d]; m = {q for q in miss}; hit[d - 1] += len(m & g); real[d - 1] += len(m); waste[d - 1] += len({q for q in g if old[q] < 0} - m)
        if miss and k >= 20: waits += 1
        if miss and i + 1 < 40:   # the draft run: the experts that are here, their weights as they are
            here = np.array([[[0.0 if int(q) in miss else 1.0 for q in id_[0, 0]]]], np.float32); sl = pool.where[i][id_]; hd = V.back(pool.all, x, hh, w, mx.array(np.maximum(sl, 0)), s * mx.array(here).astype(s.dtype), shared)
            for d in range(1, FAR + 1):
                j = i + d
                if j >= 40: break
                x2, h2, w2, i2, s2, sh2 = V.front(e.layers[j], hd, a, copied([st[j]])[0]); g = np.array(i2).reshape(-1); named[j, d] = ({int(q) for q in g}, i)
                if d < FAR and j + 1 < 40: ok = (pool.where[j][g] >= 0).astype(np.float32); hd = V.back(pool.all, x2, h2, w2, mx.array(np.maximum(pool.where[j][np.array(i2)], 0)), s2 * mx.array(ok.reshape(1, 1, 8)).astype(s2.dtype), sh2)
        h = V.back(pool.all, x, hh, w, mx.array(pool.need(i, id_)), s, shared)
    b = int(mx.argmax(e.logits(V._hyper_connection(e.mixer, h))[-1]).item())
print(f"{task}: {waits / (N - 20):.1f} layers a token wait")
for d in range(FAR): print(f"  {d + 1} layers past a wait: names {100 * hit[d] / max(1, real[d]):.0f}% of the misses there, {waste[d] / max(1, waste[d] + hit[d]) * 100:.0f}% of the reads for nothing ({(hit[d] + waste[d]) / (N - 20):.1f} named a token)")
