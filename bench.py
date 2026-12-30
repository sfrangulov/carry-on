"""bench.py [GB] [TOKENS] [BLOCKS] [TASK...]: speed of writing and whether blocks give the same text as one token at a time."""
import os, sys, time, numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
TASKS = {"ru": "Расскажи простыми словами, почему небо голубое, а закат красный. Ответь в трёх абзацах.",
         "code": "Write a Python function that parses a cron expression and returns the next run time. Include type hints and handle ranges, lists and steps.",
         "tool": "Исправь ошибку и верни файл целиком:\n```python\ndef mean(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(x)\n\ndef median(xs):\n    xs = sorted(xs)\n    n = len(xs)\n    if n % 2:\n        return xs[n // 2]\n    return (xs[n // 2 - 1] + xs[n // 2]) / 2\n```"}
if __name__ == "__main__":
    gb = float(sys.argv[1]) if len(sys.argv) > 1 else 4; N = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    blocks = [None if b == "auto" else int(b) for b in (sys.argv[3] if len(sys.argv) > 3 else "1,4,auto").split(",")]
    t = time.time(); e = dream.Engine(gb=gb); e.guess = tuple(map(int, os.environ.get('GUESS', '8,6').split(','))); e.V.exact = 'EXACT' in os.environ; tok = AutoTokenizer.from_pretrained(e.model_path); print(f"start {time.time() - t:.1f} s, MLX holds {mx.get_active_memory() / 1e9:.2f} GB, {e.pool.n} slots", flush=True)
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    for name in sys.argv[4:] or TASKS:
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); first = None
        for b in blocks:
            st = e.fresh(); t = time.time(); h, s = e.read(ids, st); r = time.time() - t; p = e.pool; p.zero(); mx.reset_peak_memory(); t = time.time()
            out = list(e.write(h, s, st, len(ids), N, stop, b)); w = time.time() - t; first = first or out; same = next((i for i, (x, y) in enumerate(zip(out, first)) if x != y), None)
            print(f"{name:5} block {b or 'auto'}: read {len(ids)} in {r:.1f} s | {len(out)} tokens, {(len(out) - 1) / w:.1f} tok/s, {(len(out) - 1) / max(1, e.passes):.2f} a pass, {1000 * w / max(1, e.passes):.0f} ms a pass, of it SSD {1000 * p.wait / max(1, e.passes):.0f} | in memory {100 - 100 * p.missed / p.asked:.0f}%, late {100 * p.late / p.asked:.0f}%, {p.missed * dream.EXPERT / 1e6 / len(out):.0f} MB a token | peak {mx.get_peak_memory() / 1e9:.2f} GB | {'same text' if same is None else f'differs at {same}'}", flush=True)
        print("   ", tok.decode(first)[:300].replace("\n", " / "), flush=True)
