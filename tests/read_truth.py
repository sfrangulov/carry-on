"""read_truth.py FILE [TOKENS]: how far is each way of reading from float32? Mean KL of the next token's distribution over a real text, and the loss."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time, numpy as np, mlx.core as mx, mlx.nn as nn, dream
from transformers import AutoTokenizer
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2500; e = dream.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(os.path.expanduser(sys.argv[1]), encoding="utf-8").read())[:N]; N = len(ids) - 1; y = mx.array(ids[1:]); lang = dream.language; new, old = dream.attention, dream.attention.__kwdefaults__["sparse"]
def run():
    last = {}; t = time.time(); e.read(ids[:-1], e.fresh(), lambda i, h: last.update(h=h) if i == 39 else None); t = time.time() - t; out = [e.mixer(last["h"][:, a:a + 256]) for a in range(0, N, 256)]; h = mx.concatenate(out, axis=1); mx.eval(h); return h, t
def logp(h, a): z = e.lm.lm_head(h[:, a:a + 128]).astype(mx.float32)[0]; return z - mx.logsumexp(z, axis=-1, keepdims=True)
ways = {}
embed = e.embed; real_of = lambda a: a.dtype in (mx.float16, mx.float32, mx.bfloat16)
def cast(t):   # weights, experts' scales and embeddings
    e.lm.update(nn.utils.tree_map(lambda a: a.astype(t) if real_of(a) else a, e.lm.parameters())); mx.eval(e.lm.parameters()); e.embed = lambda i: embed(i).astype(t)
ways["float16 as the engine reads"] = run()
import mlx_vlm.models.qwen4_exp.language as L
norm = L.Qwen4ExpGatedDeltaNet._normalize_qk; L.Qwen4ExpGatedDeltaNet._normalize_qk = lambda s, q, k: tuple(x.astype(mx.float16) for x in norm(s, q.astype(mx.float32), k.astype(mx.float32))); ways["and the norms of q, k in float32"] = run(); L.Qwen4ExpGatedDeltaNet._normalize_qk = norm
rms = L.Qwen4ExpRMSNorm.__call__; L.Qwen4ExpRMSNorm.__call__ = lambda s, x: rms(s, x.astype(mx.float32)).astype(x.dtype); ways["and RMS norms in float32"] = run(); L.Qwen4ExpRMSNorm.__call__ = rms
cast(mx.bfloat16); T_ = dream.Table.__call__; dream.Table.__call__ = lambda s, i: T_(s, i).astype(mx.bfloat16); sw = dream.Switch.__call__; dream.Switch.__call__ = lambda s, x, i, *a, **k: sw(s, x.astype(mx.float16), i, *a, **k).astype(x.dtype); ways["bfloat16, but the experts"] = run(); dream.Switch.__call__, dream.Table.__call__ = sw, T_
cast(mx.float32); dream.STEP, lang.dispatch_qsa_attention = 512, old; truth, _ = run(); assert truth.dtype == mx.float32
rows = {k: [] for k in ways}; loss = {k: [] for k in ways}; base = []
for a in range(0, N, 128):
    p = logp(truth, a); g = y[a:a + 128]; base.append(np.array(mx.take_along_axis(p, g[:, None], axis=-1)[:, 0]))
    for k, (h, _) in ways.items(): q = logp(h, a); rows[k].append(np.array((mx.exp(p) * (p - q)).sum(-1))); loss[k].append(np.array(mx.take_along_axis(q, g[:, None], axis=-1)[:, 0]))
base = -np.concatenate(base); print(f"{os.path.basename(sys.argv[1])}, {N} tokens: loss in float32 {base.mean():.4f}")
for k in ways: r = np.concatenate(rows[k]); l = -np.concatenate(loss[k]); print(f"  {k:36} {ways[k][1]:5.1f} s | KL mean {r.mean():.5f}, median {np.median(r):.5f}, 99% {np.quantile(r, .99):.3f} | loss {l.mean():.4f} ({(l - base).mean():+.4f} +- {(l - base).std() / N ** .5:.4f})")
