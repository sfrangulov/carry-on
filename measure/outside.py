"""outside.py: how much of the time passes outside the GPU and the SSD, that is, in Python, in the core's C++ and in waiting between the two? Writing one token a pass and with proposals, 4 GB pool."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode("<|im_start|>user\nWrite a Python class for an LRU cache with tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
names = ("asked", "missed", "waits", "ahead", "wait_ms", "encode_ms", "run_ms", "gpu_ms", "gave_way", "head_ms", "invited")
for block in (1, 8):
    st = e.fresh(); e.read(ids[:-1], st); list(e.write(ids[-1:], st, len(ids) - 1, limit=40, block=block, past=ids[:-1], temperature=0)); st = e.fresh(); e.read(ids[:-1], st); c = e.core; a = c.stat.copy(); t = time.perf_counter(); k = len(list(e.write(ids[-1:], st, len(ids) - 1, limit=250, block=block, past=ids[:-1], temperature=0))); t = 1e3 * (time.perf_counter() - t); d = dict(zip(names, c.stat - a)); p = e.passes
    print(f"writing, {'proposals' if block > 1 else 'one token a pass'}: {k} tokens, {p} passes, {t / p:.2f} ms a pass: the core {(d['run_ms'] + d['head_ms']) / p:.2f} (waiting for the SSD {d['wait_ms'] / p:.2f}, the commands for the GPU {d['encode_ms'] / p:.2f}), Python around it {(t - d['run_ms'] - d['head_ms']) / p:.2f} ms, {100 * (t - d['run_ms'] - d['head_ms']) / t:.1f}%", flush=True)
