"""best.py TOKENS GB RULE TASK[,TASK] [TIMES]: speed of writing as it is in life (look-ahead head and echo on); the best of TIMES runs, since other programs disturb."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time, numpy as np, carry
from transformers import AutoTokenizer
from tasks import TASKS
from talk import copied
N, gb, rule, names, times = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split(","), int(sys.argv[5]) if len(sys.argv) > 5 else 2
e = carry.Engine(gb=gb); e.home = rule; tok = AutoTokenizer.from_pretrained(e.model_path); out = []
for name in names:
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); tail = e.tail; r = []
    for _ in range(times):
        e.tail = tail; g = e.write(ids[-4:], copied(st), len(ids) - 4, N, {tok.convert_tokens_to_ids("<|im_end|>")}, ids[:-4]); next(g); e.core.stat[:] = 0; t = time.perf_counter(); n = len(list(g)); w = time.perf_counter() - t; q = dict(zip(e.core.STAT, e.core.stat)); r.append((n / w, n / e.passes, 1000 * w / e.passes, q["wait_ms"] / e.passes, q["missed"] * carry.EXPERT / 1e6 / n))
    b = max(r); out.append(b[0]); print(f"{gb:g} GB rule {rule:g} {name:5} {b[0]:5.1f} tok/s (runs {' '.join(f'{x[0]:.0f}' for x in r)}) | {b[1]:.2f} tokens a pass of {b[2]:.0f} ms, SSD wait {b[3]:.0f} ms, {b[4]:.0f} MB a token", flush=True)
