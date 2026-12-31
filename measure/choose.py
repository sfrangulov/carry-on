"""choose.py GB TASKS TOKENS: what the choice of a token costs with the model's usual temperature: as it was until 2026-12-31 (everything within reach sorted, the head's part spread over the whole vocabulary) against now.
Both write the same text, so each text is written once to warm the pool, then in the order old, new, new, old."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, time, numpy as np, carry; from talk import copied; from tasks import TASKS
from transformers import AutoTokenizer
now = carry.pick
def old(z, dice, place, temperature=0.0, words=None, top_p=1.0, top_k=0):
    if words is not None: f = np.full(248320, -np.inf, np.float32); f[words] = z; z = f
    m = z.max(); c = np.flatnonzero(z > m - 20 * temperature)
    if top_k and c.size > top_k: c = c[np.argpartition(-z[c], top_k - 1)[:top_k]]
    c = c[np.argsort(-z[c], kind="stable")]; p = np.exp((z[c] - m).astype(np.float64) / temperature); p /= p.sum(); n = max(1, int((np.cumsum(p) - p < top_p).sum())); return int(c[:n][np.argmax(np.log(p[:n] / p[:n].sum()) + dice.noise(place, c[:n]))])
e = carry.Engine(gb=float(sys.argv[1])); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); N = int(sys.argv[3]); how = {k: v for k, v in json.load(open(f"{e.model_path}/generation_config.json")).items() if k in ("temperature", "top_p", "top_k")}; took = {"old": [], "new": []}
for name in sys.argv[2].split(","):
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); tail = e.tail
    for seed in (1, 2):
        texts = set(); row = []
        for way in ("new", "old", "new", "new", "old"):
            carry.pick = old if way == "old" else now; e.tail = tail; t = []; out = [t.append(time.time()) or x for x in e.write(ids[-4:], copied(st), len(ids) - 4, N, (), ids[:-4], seed=seed, **how)]
            texts.add(tuple(out)); s = t[-1] - t[0]; row.append((way, (len(out) - 1) / s, 1e3 * s / e.passes, (len(out) - 1) / e.passes))
        for r in row[1:]: took[r[0]].append(r[1:])
        print(f"{name} seed {seed}: cold {row[0][1]:.1f} | " + ", ".join(f"{w} {a:.1f} tok/s {b:.1f} ms a pass" for w, a, b, _ in row[1:]) + f" | tokens a pass {row[0][3]:.2f} | same text: {len(texts) == 1}", flush=True)
a, b = (np.mean(took[k], 0) for k in ("old", "new")); print(f"{sys.argv[1]} GB: old {a[0]:.1f} tok/s, {a[1]:.1f} ms a pass | new {b[0]:.1f} tok/s, {b[1]:.1f} ms | {100 * (b[0] / a[0] - 1):+.1f}%")
