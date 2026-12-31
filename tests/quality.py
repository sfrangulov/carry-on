"""quality.py FILE [TOKENS]: does the Metal core know the text as well as MLX? Mean loss per token over the same real text, and how often both name the same next token."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, sys, time, numpy as np, mlx.core as mx, carry, core
from transformers import AutoTokenizer
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500; n0 = 400; e = carry.Engine(gb=3.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(os.path.expanduser(sys.argv[1]), encoding="utf-8").read())[:n0 + N + 1]; N = len(ids) - n0 - 1
last = {}; e.read(ids[:-1], e.fresh(), lambda i, h: last.update(h=h) if i == 39 else None); A = []; topA = []
for a in range(n0, n0 + N, 256): z = e.lm.lm_head(e.mixer(last["h"][:, a:min(a + 256, n0 + N)])).astype(mx.float32)[0]; y = mx.array(ids[a + 1:a + 1 + z.shape[0]]); A.append(np.array(mx.logsumexp(z, axis=-1) - mx.take_along_axis(z, y[:, None], axis=-1)[:, 0])); topA.append(np.array(mx.argmax(z, axis=-1)))
A, topA = np.concatenate(A), np.concatenate(topA); last.clear(); st = e.fresh(); e.read(ids[:n0], st); c = core.Core(e); c.begin(st, n0, N + 16); B = []; topB = []; t = time.time()
for a in range(n0, n0 + N, 8):
    x = ids[a:min(a + 8, n0 + N)]; z = core.real(c.step(x)); m = z.max(-1, keepdims=True); B += (np.log(np.exp((z - m).astype(np.float64)).sum(-1)) + m[:, 0] - z[np.arange(len(x)), ids[a + 1:a + 1 + len(x)]]).tolist(); topB += z.argmax(-1).tolist()
B, topB, y = np.array(B), np.array(topB), np.array(ids[n0 + 1:n0 + 1 + N]); d = B - A
print(f"{os.path.basename(sys.argv[1])}: {N} tokens | loss MLX {A.mean():.4f}, core {B.mean():.4f}, difference {d.mean():+.4f} +- {d.std() / N ** .5:.4f} | next token right: MLX {(topA == y).mean():.3f}, core {(topB == y).mean():.3f} | both name the same: {(topA == topB).mean():.3f} | {time.time() - t:.0f} s")
