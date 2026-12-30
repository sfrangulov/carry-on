"""deep.py TASK TOKENS DEEP...: how deep should a run ahead go? Exact mode, the same tokens for every depth: speed, waits, and that the logits are the same bits."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, dream, core
from transformers import AutoTokenizer
from tasks import TASKS
from talk import copied
e = dream.Engine(gb=4.0); e.home = float(__import__("os").environ.get("HOME_RULE", 0)); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[sys.argv[1]]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); N = int(sys.argv[2]); st = e.fresh(); e.read(ids[:-4], st); first = copied(st)
text = ids[-4:] + list(e.write(ids[-4:], st, len(ids) - 4, N, (), ids[:-4])); c, base = e.core, None; order = [int(x) for x in sys.argv[3:]]; res = {d: [] for d in order}
for turn in range(2):
    for d in order if turn == 0 else order[::-1]:
        c.l.core_ahead(c.c, d); c.begin(first, len(ids) - 4, N + 32); c.stat[:] = 0; z = 0; t = 0.0; P = 0
        for k in range(0, len(text) - 1, 2): a = time.perf_counter(); y = c.step(text[k:k + 2]); t += time.perf_counter() - a; P += 1; z = z * 31 + int(np.ascontiguousarray(y).view(np.uint64).sum()) & (1 << 60) - 1
        base = z if base is None else base; q = dict(zip(c.STAT, c.stat)); res[d].append((1000 * t / P, q["wait_ms"] / P, (q["gpu_ms"] - q["wait_ms"]) / P, (q["missed"] + q["ahead"]) * dream.EXPERT / 1e6 / P, q["ahead"] / max(1, q["missed"] + q["ahead"]), z == base, q["encode_ms"] / P))
for d in order: a = np.array(res[d]); print(f"{sys.argv[1]} depth {d}: {a[:, 0].min():.1f} ms a pass of two tokens (runs {' '.join(f'{x:.1f}' for x in a[:, 0])}): SSD wait {a[:, 1].mean():.1f}, GPU {a[:, 2].mean():.1f}, encode {a[:, 6].mean():.2f} | {a[:, 3].mean():.0f} MB, {a[:, 4].mean():.2f} of it named ahead | same bits: {bool(a[:, 5].all())}", flush=True)
