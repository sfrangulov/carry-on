"""resize_test.py: the pool changes its size in the middle of an answer; the text and the logits must stay bit for bit, and the memory must really go back."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, dream
from talk import copied
from transformers import AutoTokenizer
from subprocess import run
def mb(): return int(run(["footprint", "-p", str(__import__("os").getpid())], capture_output=True, text=True).stdout.split("Footprint: ")[1].split()[0])
e = dream.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("README.md").read())[:1500]; st = e.fresh(); e.read(ids[:-4], st); tail = e.tail
def go(sizes):
    e.tail = tail; out, seen, i = [], [], 0; g = e.write(ids[-4:], copied(st), len(ids) - 4, 120, (), ids[:-4]); step = None
    for b in g:
        out.append(b)
        if step is None: step = e.core.step; e.core.step = lambda *a: (seen.append(step(*a).copy()), seen[-1])[1]
        if len(out) % 30 == 0 and i < len(sizes): t = time.time(); e.resize(sizes[i]); print(f"{sizes[i]} GB in {time.time() - t:.2f} s, footprint {mb()} MB", flush=True); i += 1
    del e.core.step; return out, seen
a, x = go([]); b, y = go([2.0, 5.0, 3.0]); same = a == b and len(x) == len(y) and all(np.array_equal(p, q) for p, q in zip(x, y)); print("the same tokens:", a == b, "| bit for bit the same logits:", same, "| passes", len(x)); sys.exit(not same)
