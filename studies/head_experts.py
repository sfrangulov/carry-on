"""head_experts.py TEXTS.npz [FILE...]: which experts of the look-ahead head are used most, on the model's own answers and on files; writes core/head_experts.json, the most used first."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
src = open(__file__.replace("head_experts", "head_test")).read(); argv, sys.argv = sys.argv, sys.argv[:2]; exec(src[:src.index("LEARN, JUDGE")]); tok = AutoTokenizer.from_pretrained(e.model_path); use = np.zeros(256); USED.clear()
def add(ids, h, title):
    USED.clear(); go(ids[1:], h[:, :-1], QSAKVCache()); z = np.array(USED[-1].astype(mx.float32)).reshape(-1, 256); u = np.bincount(np.argsort(-z, axis=1)[:, :8].reshape(-1), minlength=256) / len(z) / 8; global use; use = use + u; print(f"{title:20} its own 64 most used cover {np.sort(u)[::-1][:64].sum():.2f}", flush=True); return u
U = [add(d[k + ".ids"], mx.array(d[k + ".h"])[None], k) for k in names]
for f in argv[2:]:
    ids = tok.encode(open(os.path.expanduser(f), encoding="utf-8").read())[:1500]; got = []; e.read(ids, e.fresh(), lambda i, h: got.append(mx.array(h)) if i == carry.LAYERS - 1 else None); U.append(add(np.array(ids), got[0], os.path.basename(f)))
order = np.argsort(-use, kind="stable"); json.dump([int(x) for x in order], open(f"{os.path.dirname(carry.__file__)}/core/head_experts.json", "w"))
for k in (32, 64, 96, 128): print(k, "common ones cover", " ".join(f"{u[order[:k]].sum():.2f}" for u in U))
