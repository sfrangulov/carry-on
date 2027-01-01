"""quality.py FILE [TOKENS]: what would the Neural Engine's weights do to the reading? It takes 8 bits with one scale for an output row; the model has 4 bits with a scale for every 64 weights.
The products at the door of the 30 recurrent layers get such weights, made of the model's own, and the GPU reads with them. Compared with float32, as tests/read_truth.py does."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import os, time, numpy as np, mlx.core as mx, mlx.nn as nn, carry
from transformers import AutoTokenizer
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2500; e = carry.Engine(gb=1.4); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(os.path.expanduser(sys.argv[1]), encoding="utf-8").read())[:N]; N = len(ids) - 1; y = mx.array(ids[1:])
def eight(l):
    """The same product with 8 bits and one scale for a row: MLX's own form, every group of 128 with the scale of its row."""
    w = mx.dequantize(l.weight, l.scales.astype(mx.float32), l.biases.astype(mx.float32), l.group_size, l.bits); s = (mx.abs(w).max(1, keepdims=True) / 127).astype(mx.float16)
    q = nn.QuantizedLinear.__new__(nn.QuantizedLinear); nn.Module.__init__(q); q.group_size, q.bits, q.mode = 128, 8, "affine"
    q.weight = mx.contiguous((mx.clip(mx.round(w / s.astype(mx.float32)), -127, 127) + 128).astype(mx.uint8)).view(mx.uint32); q.scales = mx.repeat(s, w.shape[1] // 128, 1); q.biases = -128 * q.scales; mx.eval(q.parameters())
    back = mx.dequantize(q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32), 128, 8); off.append(mx.sqrt(mx.square(back - w).mean() / mx.square(w).mean()).item()); return q
def put(names):
    for l in e.layers:
        if l.is_linear:
            for n in ("in_proj_qkv", "in_proj_z"): setattr(l.linear_attn, n, (new if n in names else old)[id(l), n])
off = []; old = {(id(l), n): getattr(l.linear_attn, n) for l in e.layers if l.is_linear for n in ("in_proj_qkv", "in_proj_z")}; new = {k: eight(v) for k, v in old.items()}
print(f"{len(new)} products in 8 bits, their weights moved by {100 * np.mean(off):.2f}% on average, at most {100 * max(off):.2f}%")
def run():
    last = {}; t = time.time(); e.read(ids[:-1], e.fresh(), lambda i, h: last.update(h=h) if i == 39 else None); t = time.time() - t; h = mx.concatenate([e.mixer(last["h"][:, a:a + 256]) for a in range(0, N, 256)], axis=1); mx.eval(h); return h, t
def logp(h, a): z = e.lm.lm_head(h[:, a:a + 128]).astype(mx.float32)[0]; return z - mx.logsumexp(z, axis=-1, keepdims=True)
ways = {}
for name, which in (("as the engine reads now", ()), ("8 bits: z", ("in_proj_z",)), ("8 bits: qkv and z", ("in_proj_qkv", "in_proj_z"))): put(which); ways[name] = run()
put(()); embed = e.embed; real = lambda a: a.dtype in (mx.float16, mx.float32, mx.bfloat16)
e.lm.update(nn.utils.tree_map(lambda a: a.astype(mx.float32) if real(a) else a, e.lm.parameters())); mx.eval(e.lm.parameters()); e.embed = lambda i: embed(i).astype(mx.float32); carry.language.dispatch_qsa_attention = carry.attention.__kwdefaults__["theirs"]; truth, _ = run(); assert truth.dtype == mx.float32
rows = {k: [] for k in ways}; loss = {k: [] for k in ways}; same = {k: 0 for k in ways}; base = []
for a in range(0, N, 128):
    p = logp(truth, a); g = y[a:a + 128]; base.append(np.array(mx.take_along_axis(p, g[:, None], axis=-1)[:, 0]))
    for k, (h, _) in ways.items(): q = logp(h, a); rows[k].append(np.array((mx.exp(p) * (p - q)).sum(-1))); loss[k].append(np.array(mx.take_along_axis(q, g[:, None], axis=-1)[:, 0])); same[k] += (p.argmax(-1) == q.argmax(-1)).sum().item()
base = -np.concatenate(base); print(f"{os.path.basename(sys.argv[1])}, {N} tokens: loss in float32 {base.mean():.4f}")
for k in ways: r = np.concatenate(rows[k]); l = -np.concatenate(loss[k]); print(f"  {k:26} {ways[k][1]:5.1f} s | KL mean {r.mean():.5f}, median {np.median(r):.5f}, 99% {np.quantile(r, .99):.3f} | same first choice {100 * same[k] / N:.1f}% | loss {l.mean():.4f} ({(l - base).mean():+.4f} +- {(l - base).std() / N ** .5:.4f})")
