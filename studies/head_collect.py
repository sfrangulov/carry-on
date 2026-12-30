"""head_collect.py OUT: the model answers tasks; keeps the texts and the streams after the last layer, to try the look-ahead head on them."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
from tasks import TASKS
more = {"list": "Составь список из 12 дел перед переездом в другую страну, с коротким пояснением к каждому.", "sql": "Write SQL for a small library: tables for books, members and loans, then three useful queries with explanations.", "think": "A train leaves at 14:20 and goes 240 km at 80 km/h, waits 25 minutes, then goes 150 km at 60 km/h. When does it arrive? Think step by step."}
e = dream.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); out = {}
for name, q in {**TASKS, **more}.items():
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, enable_thinking=name == "think"); ids = tok.encode(ids); st = e.fresh(); e.read(ids[:-1], st)
    new = list(e.write(ids[-1:], st, len(ids) - 1, 220, past=ids[:-1])); whole = ids + new; got = []
    e.read(whole, e.fresh(), lambda i, h: got.append(np.array(h[0].astype(mx.float16))) if i == dream.LAYERS - 1 else None)
    out[name + ".ids"], out[name + ".h"], out[name + ".n"] = np.array(whole), got[0], len(ids); print(name, len(ids), len(new), flush=True)
np.savez(sys.argv[1], **out)
