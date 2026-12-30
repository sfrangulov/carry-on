"""first.py QUESTIONS SMALL...: how long does the first token of a short new question take? Every question of Spec-Bench is asked once, with the borders between the two ways of reading in turn, 24 tokens are written after each, so that the pool is as in life."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, time, numpy as np, dream
from transformers import AutoTokenizer
e = dream.Engine(gb=4.0); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); Q = [json.loads(l)["turns"][0] for l in open(os.path.expanduser("~/.cache/dream-engine/bench/spec_bench.jsonl"))]; Q = [q for q in Q if len(q) < 330]; Q = Q[::max(1, len(Q) // int(sys.argv[1]))][:int(sys.argv[1])]; ways = [int(x) for x in sys.argv[2:]]; res = {}
for i, q in enumerate(Q):
    s = dream.SMALL = ways[i % len(ways)]; ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); t = time.time(); e.read(ids[:-4], st); a = time.time() - t; g = e.write(ids[-4:], st, len(ids) - 4, 24, (), ids[:-4]); next(g); b = time.time() - t; list(g)
    if i >= len(ways): res.setdefault(s, []).append((len(ids), a, b))
for s, v in sorted(res.items()): n, a, b = np.array(v).T; print(f"belt from {s:4}: {len(v)} questions of {n.mean():.0f} tokens ({n.min():.0f}-{n.max():.0f}): read in {np.median(a):.2f} s, first token {np.median(b):.2f} s (mean {b.mean():.2f}, longest {b.max():.2f})")
