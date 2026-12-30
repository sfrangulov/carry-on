"""gap.py WIRED_GB: real writing token by token, then the same tokens again with the experts already in memory. Where is the time?"""
import sys, time, numpy as np, mlx.core as mx, dream, bench
from transformers import AutoTokenizer
w = float(sys.argv[1]); mx.set_wired_limit(int(w * 1e9)) if w else None
e = dream.Engine(gb=4, draft=None); tok = AutoTokenizer.from_pretrained(e.model_path); p = e.pool
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": bench.TASKS["ru"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
T = dict(gpu=0.0, need=0.0)
def timed(self, x, i, *a, **k):
    if self._belt is not None: return old(self, x, i, *a, **k)
    t = time.perf_counter(); i = np.array(i); u = time.perf_counter(); s = p.need(self._layer, i); T["need"] += time.perf_counter() - u; T["gpu"] += u - t; return p.all(x, mx.array(s), *a, **k)
old = dream.Switch.__call__; dream.Switch.__call__ = timed
st = e.fresh(); h, _ = e.read(ids, st); b = int(mx.argmax(e.logits(h)[-1]).item()); keep = [list(c.state) for c in st]; out = [b]
def run(tokens, n, name):
    T.update(gpu=0.0, need=0.0); p.missed = 0; p.wait = 0.0; got = []; t0 = time.perf_counter(); b = out[0]
    for k in range(n):
        h, _ = e.step([b], st); b = int(mx.argmax(e.logits(h)[-1]).item()); got.append(b)
        if tokens: b = tokens[k]
    a = 1000 / n; print(f"wired {w} {name:22} {a * (time.perf_counter() - t0):6.1f} ms a token: waiting for the GPU at the routers {a * T['gpu']:.1f}, pool {a * T['need']:.1f} (of it SSD {a * p.wait:.1f}), {p.missed / n:.1f} experts read a token", flush=True); return got
first = run(None, 40, "writing"); 
for name in ("same tokens again", "and again"):
    for c, s in zip(st, keep): c.state = list(s)
    run(first, 40, name)
