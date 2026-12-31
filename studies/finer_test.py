"""finer_test.py UNSLOTH TEXT CHUNKS [GROUPS]: what do finer weights for everything but the experts bring? Our engine with the 8-bit layers of Unsloth's MLX build in place of ours in 4 bits; the experts and the n-gram table stay as they are. Judged as in weights_test.py.
GROUPS, by commas: head, embed, hyper, mix (attention and recurrence), shared, gate, ple; "-" before them: all but these."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import glob, json, numpy as np, mlx.core as mx, mlx.nn as nn, carry
from transformers import AutoTokenizer
U = sys.argv[1]; where = json.load(open(f"{U}/model.safetensors.index.json"))["weight_map"]; W = {f: mx.load(f"{U}/{f}") for f in set(where.values()) if "mtp" not in f and "vision" not in f}; get = lambda k: W[where[k]][k]
e = carry.Engine(gb=3.0); tok = AutoTokenizer.from_pretrained(e.model_path); lm = e.lm; before = after = n = 0; half = lambda x: x.astype(mx.float16)
arg = sys.argv[4] if len(sys.argv) > 4 else ""; names = set(arg.lstrip("-").split(",")) - {""}
group = lambda p: "head" if "lm_head" in p else "hyper" if "hyper_connection" in p else "ple" if ".ple." in p else "gate" if p.endswith(("mlp.gate", "shared_expert_gate")) else "shared" if "shared_expert" in p else "mix"
wanted = lambda g: not names or (g in names) != arg.startswith("-")
key = lambda p: next(k for k in ("language_model." + p, p, "language_model." + p.replace("model.", "", 1)) if k + ".weight" in where)
def set_at(p, m):
    *up, last = p.split("."); o = lm
    for k in up: o = o[int(k)] if isinstance(o, (list, tuple)) else o[k] if k in o else getattr(o, k)
    setattr(o, last, m)
for p, m in list(lm.named_modules()):
    if not isinstance(m, nn.QuantizedLinear) or "switch_mlp" in p: continue
    if not wanted(group(p)): continue
    k = key(p); w = get(k + ".weight"); before += sum(m[x].nbytes for x in ("weight", "scales", "biases")); n += 1
    if k + ".scales" in where: m.weight, m.scales, m.biases = w, half(get(k + ".scales")), half(get(k + ".biases")); m.bits = w.shape[-1] * 32 * 64 // (m.scales.shape[-1] * 64 * 64); after += sum(m[x].nbytes for x in ("weight", "scales", "biases")); mx.eval(m.parameters())
    else: q = nn.Linear(1, 1, bias=False); q.weight = half(w); mx.eval(q.weight); after += q.weight.nbytes; set_at(p, q)
k = next(k for k in where if k.endswith("embed_tokens.weight"))[:-7]; ew, es, eb = get(k + ".weight"), half(get(k + ".scales")), half(get(k + ".biases")); mx.eval(ew, es, eb)
class Finer(nn.Module):
    def __call__(self, ids): i = mx.array(np.array(ids)); return mx.dequantize(ew[i], es[i], eb[i], group_size=64, bits=8)
if wanted("embed"): lm.model.embed_tokens = e.embed = Finer()
del W; mx.clear_cache(); print(f"{arg or 'all'}: {n} layers changed: {before / 1e9:.2f} GB before, {after / 1e9:.2f} after", flush=True)
x = tok.encode(open(sys.argv[2], encoding="utf-8").read(), add_special_tokens=False); L = []
for c in range(min(int(sys.argv[3]), len(x) // 1024)):
    y = x[1024 * c:1024 * (c + 1)]; s = e.fresh(); e.read(y[:512], s)
    for i in range(512, 1023, 64):
        part = y[i:min(i + 64, 1023)]; z = np.array(e.logits(e.step(part, s))).astype(np.float64); z -= z.max(-1, keepdims=True); L += list(-(z[np.arange(len(part)), y[i + 1:i + 1 + len(part)]] - np.log(np.exp(z).sum(-1))))
    print(f"piece {c + 1}: so far perplexity {np.exp(np.mean(L)):.3f}", flush=True)
