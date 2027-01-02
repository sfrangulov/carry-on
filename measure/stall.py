"""stall.py [ROUNDS] [GB] [TASKS]: the same answers again and again: is a run now and then slower, and what took the time then: the GPU, the SSD or the rest? For each run the clock, the speed, the parts of a pass in ms, the longest pass and how many passes took three times the usual one."""
import os, signal, sys, time; sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "versus")]
import numpy as np, carry; from tasks import TASKS; from transformers import AutoTokenizer
rounds, gb, names = int(sys.argv[1]) if len(sys.argv) > 1 else 6, float(sys.argv[2]) if len(sys.argv) > 2 else 4.0, (sys.argv[3] if len(sys.argv) > 3 else "ru,code,edit").split(","); signal.alarm(60 + 30 * rounds * len(names))
e = carry.Engine(gb=gb); tok = AutoTokenizer.from_pretrained(e.model_path); speeds = {n: [] for n in names}
for _ in range(rounds):
    for name in names:
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
        st = e.fresh(); e.read(ids[:-4], st); g = e.write(ids[-4:], st, len(ids) - 4, 200, (), ids[:-4]); next(g); e.core.stat[:] = 0; t = last = time.perf_counter(); gaps = []
        for _x in g: now = time.perf_counter(); gaps.append(1000 * (now - last)); last = now
        w = 1000 * (last - t); q = dict(zip(e.core.STAT, e.core.stat)); p = e.passes; big = np.array([x for x in gaps if x > 1]); v = len(gaps) / w * 1000; speeds[name].append(v)
        print(f"{time.strftime('%T')} {name:4}: {v:5.1f} tok/s, {p} passes of {w / p:5.1f} ms: GPU {(q['gpu_ms'] - q['wait_ms']) / p:5.1f}, SSD {q['wait_ms'] / p:5.1f}, head {q['head_ms'] / p:4.1f}, encode {q['encode_ms'] / p:4.1f} | longest {big.max():4.0f} ms, over three times the usual {int((big > 3 * np.median(big)).sum())}", flush=True)
for n, v in speeds.items(): print(f"{n}: median {np.median(v):.1f}, from {min(v):.1f} to {max(v):.1f} over {len(v)} runs")
