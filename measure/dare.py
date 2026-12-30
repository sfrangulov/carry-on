"""dare.py TOKENS TASK,TASK DARE:SURE:TRUST...: how bold should the look-ahead head be? Env GB: memory for experts, 4."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time, collections, numpy as np, dream
from transformers import AutoTokenizer
from tasks import TASKS
N = int(sys.argv[1]); e = dream.Engine(gb=float(os.environ.get("GB", 4))); tok = AutoTokenizer.from_pretrained(e.model_path); stop = {tok.convert_tokens_to_ids("<|im_end|>")}; start = {}
for name in sys.argv[2].split(","): ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); start[name] = ids, st, e.tail
from talk import copied
for v in sys.argv[3:]:
    a, b, c = v.split(":"); e.dare, e.sure, e.trust = int(a), float(b), int(c); by = collections.defaultdict(list); each = []; wait = head = passes = 0
    for name, (ids, st, tail) in start.items():
        e.tail = tail; g = e.write(ids[-4:], copied(st), len(ids) - 4, N, stop, ids[:-4], 8 if e.dare else 1); next(g); e.core.stat[:] = 0; step = e.core.step
        def timed(x, k): t = time.perf_counter(); r = step(x, k); by[len(x)].append(1000 * (time.perf_counter() - t)); return r
        e.core.step = timed; t = time.time(); n = len(list(g)); w = time.time() - t; e.core.step = step; each.append((name, n, w)); q = dict(zip(e.core.STAT, e.core.stat)); wait += q['wait_ms']; head += q['head_ms']; passes += e.passes
    print(f"{v:9} {sum(n for _, n, _ in each) / sum(w for *_, w in each):5.1f} tok/s |", " ".join(f"{k} {n / w:.1f}" for k, n, w in each), f"| {sum(n for _, n, _ in each) / passes:.2f} tokens a pass, SSD {wait / passes:.1f}, head {head / passes:.1f} ms | passes of T: ms", " ".join(f"{T}: {len(x)} x {np.mean(x):.0f}" for T, x in sorted(by.items())), flush=True)
