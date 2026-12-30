"""overlap.py: how many different experts 2, 3 and 4 neighbouring tokens ask for in a layer, against 8 for each of them. Text of an answer, code, Russian."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, numpy as np, dream
from transformers import AutoTokenizer
e = dream.Engine(gb=2.0); tok = AutoTokenizer.from_pretrained(e.model_path); keep = e.pool.keep; got = {}
def spy(i, s): got[i] = s.copy(); keep(i, s)
e.pool.keep = spy
def text(f, n): r = [json.loads(l) for l in open(f)]; return "\n".join(x["text"] for x in r[:n])
for name, t in (("answers", text("results/spec-exact-4-r1.jsonl", 12)), ("code", open("dream.py").read()), ("russian", open("serve.py").read()[8000:] + "Небо днём голубое из-за рассеяния света в атмосфере. " * 3)):
    ids = tok.encode(t)[:1500]; e.read(ids, e.fresh()); out = []
    for k in (1, 2, 3, 4): out.append(np.mean([len(np.unique(s[a:a + k])) for i, s in got.items() for a in range(0, len(s) - k, k * 5)]))
    print(f"{name:8} {len(ids)} tokens: different experts for 1, 2, 3, 4 tokens: " + ", ".join(f"{x:.1f} of {8 * (k + 1)}" for k, x in enumerate(out)), flush=True)
