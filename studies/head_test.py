"""head_test.py TEXTS.npz [EXPERTS...]: how often does the model's own look-ahead head guess right, one and more tokens ahead? It sees the whole talk, or only the answer; it has all 256 experts, or few."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time, numpy as np, mlx.core as mx, mlx.nn as nn, dream
from mlx_vlm.models.qwen4_exp.language import QSAKVCache
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
d = np.load(sys.argv[1]); names = [k[:-4] for k in d if k.endswith(".ids")]; e = dream.Engine(gb=1.4); m = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config=e.cfg)); w = m.sanitize(mx.load(os.path.expanduser("~/.cache/dream-engine/head-bf16.safetensors")))
nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, x: hasattr(x, "to_quantized") and not p.endswith("mlp.gate")); have = dict(nn.utils.tree_flatten(m.parameters())); full = {}
for k, v in w.items():
    b = k[:-7] if k.endswith(".weight") else k
    if b + ".scales" in have: q = mx.quantize(v.astype(mx.float32), group_size=64, bits=4); mx.eval(q); full.update({f"{b}.{n}": x if n == "weight" else x.astype(mx.float16) for n, x in zip(("weight", "scales", "biases"), q)})
    else: full[k] = v.astype(mx.float16)
m.load_weights(list(full.items())); m.eval(); mx.eval(m.parameters()); layer = m.layers[0]; gate = layer.mlp.gate; plain = mx.array(gate.weight); print("experts of the head:", layer.mlp.switch_mlp.gate_proj.weight.shape, f"{sum(x.nbytes for k, x in full.items() if 'switch' in k) / 1e6:.0f} MB, the rest {sum(x.nbytes for k, x in full.items() if 'switch' not in k) / 1e6:.0f} MB")
MASK, USED, VOC = [None], [], [0]
class Gate(nn.Module):
    def __init__(self, g): super().__init__(); self.g = g
    def __call__(self, x): z = self.g(x); USED.append(z); return z if MASK[0] is None else z + MASK[0]
layer.mlp.gate = Gate(gate); head = e.lm.lm_head
def say(x): return head(x)[0, :, :VOC[0] or None].argmax(-1)
def go(tokens, h, cache):
    x = m.fuse_inputs(e.embed(np.asarray(tokens)[None]), h); y = layer(x, mx.array(np.asarray(tokens))[None], mask="causal" if len(tokens) > 1 else None, cache=cache, position_ids=None); return say(m.hyper_connection_mixer(y)), y
def test(name, tail, deep=3):
    ids, h, n = d[name + ".ids"], mx.array(d[name + ".h"])[None], int(d[name + ".n"]); a = max(0, n - 1 - tail); c = QSAKVCache(); first, y = go(ids[a + 1:-1], h[:, a:-2], c); first = np.array(first); hit = np.zeros((deep, len(ids) - n - 1 - deep)); s = n - 1 - a
    for p in range(hit.shape[1]):   # after token n + p is known: guess n + p + 1, ...
        good = first[s + p] == ids[n + p + 1]; hit[0, p] = good; hid, g = y[:, s + p:s + p + 1], int(first[s + p])
        if good and deep > 1:
            q = QSAKVCache(); t = s + p + 1; k, v, ik, pos, bk, r = c.state; q.state = (k[:, :, :t], v[:, :, :t], ik[:, :t], pos[..., :t], None, None)
            for j in range(1, deep):
                o, hid = go([g], hid, q); g = int(o[0])
                if g != ids[n + p + 1 + j]: break
                hit[j, p] = 1
    return hit
LEARN, JUDGE = ("code", "list", "think"), ("ru", "tool", "edit", "sql")
def show(title, tail, deep=3):
    t = time.time(); r = {k: test(k, tail, deep) for k in JUDGE}; al = np.concatenate(list(r.values()), axis=1).mean(1); print(f"{title:44} right 1, 2, 3 ahead: {' '.join(f'{x:.2f}' for x in al)} |", " ".join(f"{k} {v[0].mean():.2f}" for k, v in r.items()), f"| {time.time() - t:.0f} s", flush=True)
allids = np.concatenate([d[k + ".ids"][int(d[k + ".n"]):] for k in names]); print("tokens below 64k, 100k, 128k, 160k:", [f"{(allids < x).mean():.3f}" for x in (65536, 100000, 131072, 163840)], "ru:", [f"{(d['ru.ids'] < x).mean():.3f}" for x in (65536, 100000, 131072, 163840)])
for t in (99999, 512, 64, 0): show(f"256 experts, {t} tokens of the question", t)
USED.clear(); [test(k, 512, 1) for k in LEARN]; z = np.concatenate([np.array(u.astype(mx.float32)).reshape(-1, 256) for u in USED]); top = np.argsort(-z, axis=1)[:, :8]; use = np.bincount(top.reshape(-1), minlength=256); order = np.argsort(-use); print("share of the uses in the 32, 64, 128 most used:", [f"{use[order[:k]].sum() / use.sum():.2f}" for k in (32, 64, 128)])
for k in (128, 64, 32, 16): a = np.full(256, -1e4, np.float32); a[order[:k]] = 0; MASK[0] = mx.array(a).astype(mx.float16); show(f"{k} experts, 512 tokens of the question", 512)
keep = layer.mlp.switch_mlp; layer.mlp.switch_mlp = type("None_", (nn.Module,), {"__call__": lambda s, x, i: mx.zeros((*i.shape, 2048), x.dtype)})(); MASK[0] = None; show("only the shared expert, 512 tokens", 512); layer.mlp.switch_mlp = keep
VOC[0] = 131072; show("256 experts, 512 tokens, words below 128k", 512)
