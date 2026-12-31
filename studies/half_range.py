"""Do the numbers fit float16 (6e-8 .. 65,504)? Weights of all experts and the activations on real texts."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=1.4); p = e.pool; bad = n = 0; lo, hi, err = 1e9, 0, 0
for i in range(40):
    p.load(i, 0)
    for j, (part, k) in enumerate(carry.PARTS):
        if k == "weight": continue
        a = p.arrays[j][:256].astype(mx.float32); b = p.arrays[j][:256].astype(mx.float16).astype(mx.float32); d = mx.abs(a - b); bad += (d > 0).sum().item(); n += a.size; hi = max(hi, mx.abs(a).max().item()); lo = min(lo, mx.where(a == 0, 1e9, mx.abs(a)).min().item()); err = max(err, d.max().item())
print(f"experts: scales and biases from {lo:.2g} to {hi:.2g}; {bad} of {n} change in float16, by {err:.2g} at most")
tok = AutoTokenizer.from_pretrained(e.model_path)
for f in ("~/projects/claude-code-handbook-ru/README.md", ".venv/lib/python3.13/site-packages/mlx_vlm/models/cache.py"):
    ids = tok.encode(open(os.path.expanduser(f)).read())[:4000]; big = []; e.read(ids, e.fresh(), lambda i, h: big.append(mx.abs(h).max().item())); print(os.path.basename(f), "largest activation between layers:", " ".join(f"{b:.0f}" for b in big))
