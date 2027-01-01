"""whole.py [TOKENS [TIMES]]: a whole text read with the kernels of rows.py and without them, in turns in one process: time and bits."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import hashlib, time, numpy as np, mlx.core as mx, carry, rows
from transformers import AutoTokenizer
n, times = (int(sys.argv[k]) if len(sys.argv) > k else v for k, v in ((1, 4096), (2, 4))); e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("core/core.mm").read())[:n]; experts, mix, theirs = rows.experts, rows.mix, carry.pointwise.__defaults__[0](4, 2048)[1]
ways = {"MLX's": (lambda x, i, g: g(x, i), theirs), "experts ours": (experts, theirs), "experts and mixing ours": (experts, mix)}; got = {k: [] for k in ways}; bits = set(); e.read(ids, e.fresh())
for k in range(times):
    for w in list(ways)[k % 3:] + list(ways)[:k % 3]: rows.experts, rows.mix = ways[w]; t = time.perf_counter(); h = e.read(ids, e.fresh()); got[w].append(time.perf_counter() - t); bits.add(hashlib.sha256(np.array(h.astype(mx.float16).view(mx.uint16)).tobytes()).hexdigest()[:8])
b = min(got["MLX's"]); print(f"{len(ids)} tokens, {times} times each, the same bits: {len(bits) == 1}")
for w, r in got.items(): print(f"   {w:26} best {min(r):.2f} s, {len(ids) / min(r):.0f} tok/s, {b / min(r):.3f} times | median {np.median(r):.2f} | {' '.join(f'{x:.2f}' for x in r)}")
