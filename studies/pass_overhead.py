"""What does a pass cost beside the GPU and the SSD? The core's Python side, piece by piece."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, dream, core; from tasks import TASKS
from transformers import AutoTokenizer
e = dream.Engine(gb=4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS["ru"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); T = {}
def clock(o, k, name):
    f = getattr(o, k)
    def g(*a, **q): t = time.perf_counter(); r = f(*a, **q); T[name] = T.get(name, 0) + time.perf_counter() - t; return r
    setattr(o, k, g)
st = e.fresh(); e.read(ids[:-4], st); g = e.write(ids[-4:], st, len(ids) - 4, 200, (), ids[:-4], 1); next(g); c = e.core
clock(c, "rows", "embedding and table rows"); clock(dream.Table, "_read_rows", "  of it the table on the SSD"); clock(c, "step", "whole step"); clock(dream, "pick", "choice"); clock(dream, "real", "logits to float32")
c.stat[:] = 0; t = time.perf_counter(); n = len(list(g)); w = time.perf_counter() - t; q = dict(zip(c.STAT, c.stat)); print(f"a token {1000 * w / n:.2f} ms: in C++ {(q['encode_ms'] + q['run_ms']) / n:.2f} (encode {q['encode_ms'] / n:.2f}, run {q['run_ms'] / n:.2f}, GPU {q['gpu_ms'] / n:.2f}, of it SSD {q['wait_ms'] / n:.2f})")
for k, v in T.items(): print(f"  {1000 * v / n:6.2f} ms  {k}")
