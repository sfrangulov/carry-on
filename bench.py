"""bench.py [GB] [TOKENS] [WAYS] [TASK...] (ways: 1 one token at a time, d6 the draft, e8 echo, b8 both): speed of writing and whether blocks give the same text as one token at a time."""
import os, sys, time, numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
from tasks import TASKS
if __name__ == "__main__":
    gb = float(sys.argv[1]) if len(sys.argv) > 1 else 4; N = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    ways = (sys.argv[3] if len(sys.argv) > 3 else "1,e8,b8").split(",")
    t = time.time(); e = dream.Engine(gb=gb); tok = AutoTokenizer.from_pretrained(e.model_path); print(f"start {time.time() - t:.1f} s, {e.pool.n} slots", flush=True); stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    for name in sys.argv[4:] or TASKS:
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); first = None
        for way in ways:
            b = int(way.strip('deb'))
            st = e.fresh(); _, s = e.read(ids[:-4], st); out = []; g = e.write(ids[-4:], s if way[0] in 'db' else None, st, len(ids) - 4, N, stop, b, past=ids[:-4] if way[0] in 'eb' else None); out.append(next(g)); e.core.stat[:] = 0; t = time.time(); out += list(g); w = time.time() - t; q = dict(zip(e.core.STAT, e.core.stat)); n, p = len(out) - 1, max(1, e.passes); first = first or out
            same = next((i for i, (x, y) in enumerate(zip(out, first)) if x != y), None); used = os.popen(f"footprint -p {os.getpid()} 2>/dev/null | grep -m1 -o 'Footprint: [0-9.]* [GM]B'").read().strip()
            print(f"{name:5} {way:2}: {n / w:5.1f} tok/s | {n / p:.2f} tokens a pass of {np.mean([k for k, _ in e.took]):.2f} | {1000 * w / p:.0f} ms a pass: GPU {(q['gpu_ms'] - q['wait_ms']) / p:.0f}, SSD {q['wait_ms'] / p:.0f}, draft {e.draft_ms / p:.1f} | {q['missed'] * dream.EXPERT / 1e6 / n:.0f} MB a token | {used} | {'same text' if same is None else f'differs at {same}'}", flush=True)
        if "TEXT" in os.environ: print("   ", tok.decode(first)[:600].replace("\n", " / "), flush=True)
