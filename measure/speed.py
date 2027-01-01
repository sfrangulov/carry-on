"""speed.py GB TOKENS TASK [-t] [-a: no running ahead]: the core writing one token at a time, where the time goes."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, mlx.core as mx, carry, core; from tasks import TASKS
from transformers import AutoTokenizer
gb, N, task = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; e = carry.Engine(gb=gb); tok = AutoTokenizer.from_pretrained(e.model_path)
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[task]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
st = e.fresh(); h = e.read(ids, st); c = core.Core(e); c.l.core_ahead(c.c, '-a' not in sys.argv); c.begin(st, len(ids)); b = int(np.argmax(np.array(e.logits(h))[-1])); out = [b]; c.step([b]); c.stat[:] = 0; t = time.perf_counter(); rows = pick = 0
b = int(core.real(c.view("logits", (248320,))).argmax()); out.append(b)
for k in range(N):
    z = c.step([b]); t1 = time.perf_counter(); b = int(core.real(z[0]).argmax()); pick += time.perf_counter() - t1; out.append(b)
t = time.perf_counter() - t; s = dict(zip(core.Core.STAT, c.stat.tolist())); print(f"{task} {gb} GB: {N / t:.1f} tok/s, {1e3 * t / N:.1f} ms a token: encode {s['encode_ms'] / N:.1f}, run {s['run_ms'] / N:.1f} (GPU {s['gpu_ms'] / N:.1f}, of it SSD {s['wait_ms'] / N:.1f}), choice {1e3 * pick / N:.1f} | in memory {100 - 100 * s['missed'] / s['asked']:.0f}%, {s['waits'] / N:.1f} waits, {s['missed'] * (float(e.pool.size.mean()) * 4096e-6 if e.pool.paged else 1.77) / N:.0f} MB a token")
if "-t" in sys.argv: print(tok.decode(out)[:200].replace("\n", " / "))
