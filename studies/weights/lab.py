"""lab.py: the original model in 16 bits and any packing of it, side by side on this Mac, one layer in memory at a time.
Every variant has its own common layers ("16": the original ones, "pack": ours, 4 and 8 bits) and its own experts (a function: layer -> gate, up, down in half precision). All go through the same texts together, so the 1.6 GB of a layer are read once.
Scored as in studies/weights_test.py: pieces of 1,024 tokens, the second half of each. The n-gram table is ours (4 bits) for everybody."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import json, os, time, types, numpy as np, mlx.core as mx, carry
from mlx.utils import tree_flatten
from mlx_vlm.models.qwen4_exp.language import LanguageModel
ORIG = os.path.expanduser("~/.cache/carry-on/original"); TEXTS = os.path.expanduser("~/.cache/carry-on/texts"); CHUNK = 1024

def check(module, new, all_of_them=True):
    """load_weights(strict=False) says nothing about a wrong name: then the old numbers would stay."""
    have = {k: x.shape for k, x in tree_flatten(module.parameters()) if "switch_mlp" not in k and "ple_embedding" not in k}; got = {k: x.shape for k, x in new}; bad = [k for k, d in got.items() if have.get(k) != d] + ([k for k in have if k not in got] if all_of_them else []); assert not bad, bad
class Original:
    """Common layers in half precision, each read when it is needed."""
    def __init__(self, cfg):
        self.lm = LanguageModel(cfg); self.layers = self.lm.model.layers
    @property
    def w(self): return mx.load(f"{ORIG}/dense.safetensors")   # anew each time: an array once read would stay in memory
    def take(self, prefix, module):
        new = []
        for k, v in self.w.items():
            if k.startswith(prefix) and ".ple_embedding." not in k: new.append((k[len(prefix):], (v.moveaxis(2, 1) if "conv1d.weight" in k and v.shape[-1] != 1 else v).astype(mx.float16)))
        check(module, new); module.load_weights(new, strict=False); mx.eval([x for _, x in new]); return module
    def layer(self, i): return self.take(f"model.language_model.layers.{i}.", self.layers[i])
    def drop(self, i): self.layers[i] = None
class Mixed:
    """Common layers of the original, those named by `ours` taken from a pack instead (its codes unpacked to half precision, so only the numbers differ)."""
    def __init__(self, lab, ours, name, home=carry.OURS):
        self.o, self.ours, self.name, self.p = lab.o, ours, name, f"{home}/dense.safetensors"; self.lab = lab
    def put(self, prefix, module, short):
        self.o.take(prefix, module); w = mx.load(self.p); new = []
        for k in [k for k in w if k.startswith(short) and self.ours(k)]:
            if k.endswith((".scales", ".biases")) or "ple_embedding" in k: continue
            v = w[k]
            if k[:-6] + "scales" in w: s, b = w[k[:-6] + "scales"], w[k[:-6] + "biases"]; v = mx.dequantize(v, s, b, group_size=64, bits=v.shape[-1] // s.shape[-1] // 2)
            new.append((k[len(short):], v.astype(mx.float16)))
        check(module, new, False); module.load_weights(new, strict=False); mx.eval([x for _, x in new]); return module
    def layer(self, i): return self.put(f"model.language_model.layers.{i}.", self.o.layers[i], f"model.layers.{i}.")
    def mixer(self): return self.put("model.language_model.hyper_connection_mixer.", self.o.lm.model.hyper_connection_mixer, "model.hyper_connection_mixer.")
    def head(self):
        if not self.ours("lm_head.weight"): w = self.o.w["lm_head.weight"]
        else: w = mx.load(self.p); w = mx.dequantize(w["lm_head.weight"], w["lm_head.scales"], w["lm_head.biases"], group_size=64, bits=w["lm_head.weight"].shape[-1] // w["lm_head.scales"].shape[-1] // 2)
        w = w.astype(mx.float16); mx.eval(w); return lambda x: x @ w.T
def original_experts(l):
    w = mx.load(f"{ORIG}/experts-{l:02d}.safetensors"); k = f"model.language_model.layers.{l}.mlp.experts."; gu, d = w[k + "gate_up_proj"].astype(mx.float16), w[k + "down_proj"].astype(mx.float16); mx.eval(gu, d); return gu[:, :512], gu[:, 512:], d
AT = np.cumsum([0, *carry.BYTES])
def packed(path):
    """Codes, scales and biases of the 256 experts of a layer, as they lie on the disk."""
    raw = np.fromfile(path, np.uint8).reshape(carry.EXPERTS, carry.EXPERT); return [mx.array(np.ascontiguousarray(raw[:, AT[i]:AT[i + 1]]).view(np.uint32 if k == "weight" else np.uint16).reshape(carry.EXPERTS, *d)) for i, ((p, k), d) in enumerate(zip(carry.PARTS, carry.DIMS))]
def pack_experts(l, home=carry.OURS):
    a = packed(f"{home}/experts/{l:02d}.bin"); out = [mx.dequantize(a[j], a[j + 1].view(mx.float16), a[j + 2].view(mx.float16), group_size=64, bits=4).astype(mx.float16) for j in (0, 3, 6)]; mx.eval(out); return out

def glu(G, U, D, x): g = x @ G.T; return (mx.sigmoid(g.astype(mx.float32)).astype(mx.float16) * g * (x @ U.T)) @ D.T
def experts(W, x, idx):
    """x: T, 2048; idx: T, 8. Returns T, 8, 2048. Every expert gets its rows at once."""
    i = np.array(idx).reshape(-1); o = np.argsort(i, kind="stable"); n = np.bincount(i, minlength=256); at = np.concatenate([[0], np.cumsum(n)]); r = x[mx.array(o // idx.shape[1])]; y = [glu(W[0][e], W[1][e], W[2][e], r[int(at[e]):int(at[e + 1])]) for e in range(256) if n[e]]
    return mx.concatenate(y)[mx.array(np.argsort(o))].reshape(*idx.shape, -1)
def front(l, h, ids, c):
    """Everything before the experts of a layer. Returns their input, what they are added to, how, the router's choice, its weights and the shared expert's word."""
    if "ple" in l: h = h + l.ple(h, ids, c, None)
    m, r, w = l.attn_hyper_connection(h); b = l.linear_attn(m, mask=None, cache=c) if l.is_linear else l.self_attn(m, mask="causal", cache=c, position_ids=None); h = r + (b[..., None, :] * w[..., None]).reshape(*r.shape)
    m, r, w = l.mlp_hyper_connection(h); p = mx.softmax(l.mlp.gate(m), axis=-1, precise=True); i = mx.argpartition(p, kth=-8, axis=-1)[..., -8:]; s = mx.take_along_axis(p, i, -1); s = s / s.sum(-1, keepdims=True) if l.mlp.norm_topk_prob else s
    return m, r, w, i, s, l.mlp._shared_expert_scale(m) * l.mlp.shared_expert(m)
def back(r, w, y, s, shared): b = (y * s[..., None]).sum(-2) + shared; return r + (b[..., None, :] * w[..., None]).reshape(*r.shape)

def texts(names, tok, n, skip=0):
    out = []
    for f in names: x = tok.encode(open(f if "/" in f else f"{TEXTS}/{f}", encoding="utf-8").read(), add_special_tokens=False); out += [(f.rsplit("/", 1)[-1], x[CHUNK * c:CHUNK * (c + 1)]) for c in range(skip, min(skip + n, len(x) // CHUNK))]
    return out
class Lab:
    def __init__(self):
        from transformers import AutoTokenizer
        self.e = carry.Engine(carry.OURS, 1.4); self.e.pool.let_go(); self.o = Original(self.e.cfg); self.tok = AutoTokenizer.from_pretrained(self.e.model_path); mx.clear_cache(); mx.set_cache_limit(2_000_000_000)   # the next layer takes the memory of the last one: new memory from macOS costs seconds
    def run(self, pieces, variants, layers=carry.LAYERS, watch=None, say=True):
        """variants: name -> (common layers, experts: function of the layer). watch(layer, name, [x, idx, s, y by piece]) sees the work of the experts. The first variant is the reference."""
        e, o = self.e, self.o; ids = [mx.array(np.array(x, np.int64))[None] for _, x in pieces]; H = {}; emb = o.w["model.language_model.embed_tokens.weight"]
        for v, (kind, _) in variants.items(): H[v] = [mx.tile((e.embed(i) if kind == "pack" else emb[i]).astype(mx.float16), (1, 1, 4)) for i in ids]; mx.eval(H[v])
        del emb
        ref = next(iter(variants)); t = time.time(); self.errors = {v: [] for v in variants}
        for l in range(layers):
            L = {"pack": e.layers[l]}; got = {}
            for v, (kind, f) in variants.items():
                L[kind] = e.layers[l] if kind == "pack" else (o.layer(l) if kind == "16" else kind.layer(l))   # the 16-bit ones share one place: loaded anew for each variant
                W = got[f] if f in got else got.setdefault(f, f(l)); new = []; seen = []
                for h, i in zip(H[v], ids):
                    c = carry.ArraysCache(size=4 if "ple" in L[kind] else 2) if L[kind].is_linear else carry.Memory(); x, r, w, idx, s, shared = front(L[kind], h, i, c); mx.eval(x, r, w, idx, s, shared); y = experts(W, x[0], idx[0])[None]; h = back(r, w, y, s, shared); mx.eval(h); new.append(h)
                    if watch: seen.append((x[0], idx[0], s[0], y[0]))
                H[v] = new; names = list(variants)
                if f not in [variants[u][1] for u in names[names.index(v) + 1:]]: got.pop(f)
                del W
                if watch: watch(l, v, seen)
                del seen
            for v in variants: self.errors[v].append(float(np.mean([((a.astype(mx.float32) - b.astype(mx.float32)) ** 2).sum().item() / (b.astype(mx.float32) ** 2).sum().item() for a, b in zip(H[v], H[ref])])))
            o.drop(l); del L, got
            if say and (l % 10 == 9 or l == 0): print(f"   layer {l}: {time.time() - t:.0f} s, error of the streams " + ", ".join(f"{v} {100 * self.errors[v][-1]:.2f}%" for v in variants if v != ref), flush=True)
        return H, ids
    def score(self, H, ids, pieces, variants):
        """Loss on what people wrote, and how far the forecast is from the reference's (KL in nats, share of the same first choice)."""
        e, o = self.e, self.o; own = Mixed(self, lambda k: False, "16"); out = {v: [] for v in variants}; forecast = {}
        for v, (kind, _) in variants.items():   # the last mixer first, for all pieces; then the output matrices, one in memory for all that share it
            m = e.mixer if kind == "pack" else (own if kind == "16" else kind).mixer(); forecast[v] = [m(h[:, 512:-1]) for h in H[v]]; mx.eval(forecast[v])
        head = {}; plain = own.head()
        for v, (kind, _) in variants.items(): head[v] = e.lm.lm_head if kind == "pack" else plain if kind == "16" or not kind.ours("lm_head.weight") else kind.head()
        for n in range(len(ids)):
            goal = ids[n][0, 513:]; P = None
            for v, (kind, _) in variants.items():
                z = head[v](forecast[v][n])[0].astype(mx.float32); z = z - mx.logsumexp(z, -1, keepdims=True); mx.eval(z); P = z if P is None else P
                out[v].append(np.stack([np.array(-mx.take_along_axis(z, goal[:, None], -1)[:, 0]), np.array((mx.exp(P) * (P - z)).sum(-1)), np.array((P.argmax(-1) == z.argmax(-1)).astype(mx.float32))])); del z
            mx.clear_cache()
        out = {v: np.stack(a) for v, a in out.items()}; names = [n for n, _ in pieces]
        for f in dict.fromkeys(names):
            at = [i for i, n in enumerate(names) if n == f]; print(f"{f}: {len(at)} pieces"); base = None
            for v in variants: a = out[v][at]; ce, kl, same = (a[:, j].mean() for j in range(3)); base = base if base is not None else a; d = (a[:, 0] - base[:, 0]).ravel(); print(f"   {v:34} perplexity {np.exp(ce):7.3f} | loss {ce:.4f}, more than the original {d.mean():+.4f} +- {d.std() / d.size ** .5:.4f} | KL {kl:.4f} | same first choice {100 * same:.1f}%", flush=True)
        return out
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; lab = Lab(); P = texts(("ru.txt", "en.txt", "code.txt"), lab.tok, n); print(len(P), "pieces; GB in use:", round(mx.get_active_memory() / 1e9, 2))
    V = {"original, 16 bits": ("16", original_experts), "only the common layers are ours": ("pack", original_experts), "only the experts are ours": ("16", pack_experts), "ours": ("pack", pack_experts)}
    H, ids = lab.run(P, V); out = lab.score(H, ids, P, V); os.makedirs(f"{ORIG}/../lab", exist_ok=True); np.savez(f"{ORIG}/../lab/who.npz", **{k.replace(" ", "_"): v for k, v in out.items()}); print("GB at most:", round(mx.get_peak_memory() / 1e9, 2))
