"""read_speed.py TOKENS [GB]: reading a real text layer by layer, then the first tokens written after it."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, sys, time, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
n = int(sys.argv[1]); e = carry.Engine(gb=float(sys.argv[2]) if len(sys.argv) > 2 else 4.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(os.path.expanduser("~/projects/claude-code-handbook-ru/README.md"), encoding="utf-8").read())[:n]; st = e.fresh(); at = [time.time()]
e.read(ids[:-4], st, lambda i, h: at.append(time.time())); d = np.diff(at); lin = [i for i in range(40) if i % 4 != 3]; att = [i for i in range(40) if i % 4 == 3]; w = e.pool.wait
print(f"read {n} in {at[-1] - at[0]:.1f} s = {n / (at[-1] - at[0]):.0f} tok/s; a recurrent layer {1000 * d[lin].mean():.0f} ms, an attention layer {1000 * d[att].mean():.0f} ms (a chunk of 2,048: {1000 * d[lin].mean() / (n / 2048):.0f} and {1000 * d[att].mean() / (n / 2048):.0f}); SSD wait {w:.1f} s; MLX peak {mx.get_peak_memory() / 1e9:.1f} GB, holds {mx.get_active_memory() / 1e9:.1f} + spare {mx.get_cache_memory() / 1e9:.1f}", flush=True)
for clear in (False, True):
    if clear: mx.clear_cache()
    s2 = [__import__("talk").copied(st)][0]; t = time.time(); out = []; stamps = []
    for b in e.write(ids[-4:], s2, n - 4, 64): out.append(b); stamps.append(time.time() - t)
    q = dict(zip(e.core.STAT, e.core.stat)); print(f"clear {clear}: first token after {stamps[0]:.2f} s, tokens 2-20 {19 / (stamps[20] - stamps[1]):.1f} tok/s, 21-63 {42 / (stamps[63] - stamps[21]):.1f} tok/s | in all SSD {q['wait_ms'] / 64:.0f} ms a token, GPU {(q['gpu_ms'] - q['wait_ms']) / 64:.0f}, encode {q['encode_ms'] / 64:.1f}", flush=True); e.core.stat[:] = 0
