"""rates.py [TOKENS]: how well does MLX use the GPU for the experts of a real text while it reads? The rows that the router really sent, at three layers, in pieces of 512 to 8192 tokens;
beside it what the same products would take if every row went to one expert (nothing lost at the borders between experts) and with weights already unpacked to 16 bits."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import time, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
n = int(sys.argv[1]) if len(sys.argv) > 1 else 8192; L = (4, 20, 35); e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = (tok.encode(open("core/core.mm").read()) + tok.encode(open("README.ru.md").read()))[:n]; seen = {l: [] for l in L}; call = carry.Switch.__call__
def spy(s, x, i, *a, **k):
    if s._layer in seen: seen[s._layer].append((mx.contiguous(x), mx.contiguous(i))); mx.eval(seen[s._layer][-1])
    return call(s, x, i, *a, **k)
carry.Switch.__call__ = spy; e.read(ids, e.fresh()); carry.Switch.__call__ = call
def ms(f, k=5):
    mx.eval(f()); b = []
    for _ in range(k): t = time.perf_counter(); mx.eval(f()); b.append(time.perf_counter() - t)
    return 1e3 * min(b)
for l in L:
    e.pool.load(l, 0); g = e.pool.belts[0]; X, I = (mx.concatenate([p[j] for p in seen[l]], axis=1) for j in (0, 1)); mx.eval(X, I); c = np.bincount(np.array(I).reshape(-1), minlength=256)
    print(f"layer {l}: {X.shape[1]} tokens, {(c > 0).sum()} experts asked, rows an expert: median {np.median(c):.0f}, most {c.max()}")
    for w in (512, 2048, 4096, 8192):
        if w > X.shape[1]: continue
        x, i = X[:, :w], I[:, :w]; mx.eval(x, i); t = ms(lambda: g(x, i)); f = w * 8 * 3 * 2 * 2048 * 512; print(f"   {w:5} tokens at once: {t:6.1f} ms, {t * 512 / w:5.2f} for 512 tokens, {f / t / 1e9:.2f} TFLOPS", flush=True)
x = mx.contiguous(mx.repeat(X[0, :2048], 2, 0)); G = [getattr(g, p) for p in carry.SHAPE]; W = [(p.weight[7], p.scales[7], p.biases[7]) for p in G]; y = mx.contiguous(x[:, :512]); mx.eval(x, y, W)
t = [ms(lambda: mx.quantized_matmul(v, *w, transpose=True, group_size=64, bits=4)) for v, w in zip((x, x, y), W)]; f = 2 * 4096 * 2048 * 512; print("one expert for 4096 rows, TFLOPS of gate, up, down:", *(f"{f / a / 1e9:.2f}" for a in t))
H = [mx.dequantize(*w, group_size=64, bits=4).astype(mx.float16) for w in W]; mx.eval(H); t = [ms(lambda: v @ w.T) for v, w in zip((x, x, y), H)]; print("the same with weights of 16 bits:                 ", *(f"{f / a / 1e9:.2f}" for a in t))
