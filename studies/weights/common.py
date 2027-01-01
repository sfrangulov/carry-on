"""common.py LEARN MODE NAME [trained]: the common layers packed again to the same 4 bits, layer after layer, on what they really hear. Those with 8 bits stay.
MODE plain: each matrix loses least on its own inputs (GPTQ's minimum). mend: each matrix is fitted so that from the spoilt input of the packed model it makes what the original makes from the clean one: a layer mends what the layers before it have spoilt (the idea of QEP, arXiv 2504.09629).
With `trained` the packed model has the experts of ISTA-DASLab (gsq_lab.fits), so the common layers mend what those spoil.
The learning texts and the exam go through both models together; the exam is never used for the choice. Writes the new matrices to ~/.cache/carry-on/lab/NAME.safetensors, codes as in the pack."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *; import repack as R; from listen import pieces; import mlx.nn as nn
LAB = os.path.expanduser("~/.cache/carry-on/lab")
class Streams:
    """The four streams of every piece, in a file: 17 MB a piece."""
    def __init__(self, path, n): self.a = np.memmap(path, np.uint16, "w+", shape=(n, CHUNK, 8192))
    def __getitem__(self, i): return mx.array(self.a[i]).view(mx.float16)[None]
    def __setitem__(self, i, h): self.a[i] = np.array(h[0].view(mx.uint16))
class Ear(nn.Linear):
    """A product that keeps what it hears."""
    heard = None
    def __call__(self, x): Ear.heard[id(self)] = x; return x @ self.weight.T
def sums(a, b): a, b = (x.reshape(-1, x.shape[-1]).astype(R.F) for x in (a, b)); return b.T @ b, a.T @ b   # spoilt by spoilt, clean by spoilt
def codes(q, c, a):
    """Our codes in MLX's order: eight to a word, the first lowest."""
    q = q.reshape(*q.shape[:-1], -1, 8).astype(mx.uint32); w = mx.zeros(q.shape[:-1], mx.uint32)
    for k in range(8): w = w | (q[..., k] << (4 * k))
    return w, c.astype(mx.float16), a.astype(mx.float16)
def choose(W, H, X, mode, rows=16384, damp=.01):
    n = H.shape[0]; H, X = ((h + h.T) / 2 if k == 0 else h for k, h in enumerate((H, X))); eye = mx.eye(n) * (mx.diagonal(H).mean() * damp); M = None
    if mode == "mend": M = mx.linalg.solve(H + eye, (X + eye).T, stream=mx.cpu).T; mx.eval(M)   # W M hears the spoilt input as W hears the clean one
    V, C = [], []
    for a in range(0, W.shape[0], rows): w = W[a:a + rows].astype(R.F); v, c = R.shaped((w if M is None else w @ M)[None], (H + eye)[None]); V.append(v[0].astype(mx.float16)); C.append(codes(*(k[0] for k in c))); mx.eval(V[-1], C[-1])
    return mx.concatenate(V), [mx.concatenate([c[k] for c in C]) for k in range(3)]
class Two:
    """The original and the model being packed, side by side."""
    def __init__(self, lab, P, learn, mode, name, experts_of=pack_experts):
        self.lab, self.learn, self.mode, self.n, self.new, self.experts_of = lab, learn, mode, len(P), {}, experts_of; self.ids = [mx.array(np.array(x, np.int64))[None] for _, x in P]; os.makedirs(LAB, exist_ok=True); self.T, self.S = Streams(f"{LAB}/{name}-clean.tmp", self.n), Streams(f"{LAB}/{name}-packed.tmp", self.n); emb = lab.o.w["model.language_model.embed_tokens.weight"]; self.lm = LanguageModel(lab.e.cfg)
        for i, x in enumerate(self.ids): self.T[i] = mx.tile(emb[x].astype(mx.float16), (1, 1, 4)); self.S[i] = mx.tile(lab.e.embed(x).astype(mx.float16), (1, 1, 4))
        self.packed = Mixed(lab, lambda k: True, "all"); self.packed.o = types.SimpleNamespace(take=lambda p, m: lab.o.take(p, m), layers=self.lm.model.layers, lm=self.lm)
    def fit(self, short, pairs, run):
        """pairs: name -> (matrix of the original, of the packed one), all with the same input. run(i) -> that input in both, for piece i."""
        H = X = 0
        for i in range(self.learn): h, x = sums(*run(i)); H, X = H + h, X + x; mx.eval(H, X)
        for k, (a, b) in pairs.items(): v, c = choose(a.weight, H, X, self.mode); before = lambda w: ((lambda d: mx.sum((d @ H) * d))(a.weight.astype(R.F) - w.astype(R.F)) / mx.sum((a.weight.astype(R.F) @ H) * a.weight.astype(R.F))).item(); self.say.append(f"{k} {100 * before(b.weight):.2f} to {100 * before(v):.2f}"); b.weight = v; self.new.update({f"{short}{k}.{n}": x for n, x in zip(("weight", "scales", "biases"), c)}); mx.eval(b.weight)
    def layer(self, l):
        lab, t = self.lab, time.time(); self.say = []; A = lab.o.layer(l); B = self.packed.layer(l); short = f"model.layers.{l}."; mix = "linear_attn" if A.is_linear else "self_attn"; a, b = A[mix], B[mix]; cache = lambda: carry.ArraysCache(size=4 if "ple" in A else 2) if A.is_linear else carry.Memory()
        mid = [Streams(f"{LAB}/mid-{k}.tmp", self.n) for k in range(2)] if not hasattr(self, "mid") else self.mid; self.mid = mid; C = [[None] * self.n for _ in range(2)]
        for i in range(self.n):   # the n-gram part of layer 1 once
            for k, (m, h) in enumerate(((A, self.T), (B, self.S))):
                C[k][i] = cache()
                if "ple" in m: x = h[i]; x = x + m.ple(x, self.ids[i], C[k][i], None); h[i] = x
        def heard(i): return A.attn_hyper_connection(self.T[i])[0], B.attn_hyper_connection(self.S[i])[0]
        first = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"] if A.is_linear else ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]; get = lambda m, k: m.indexer.index_qk_proj if "indexer" in k else m[k]
        self.fit(short, {f"{mix}.{k}": (get(a, k), get(b, k)) for k in first}, heard); last = "out_proj" if A.is_linear else "o_proj"; a[last].__class__ = b[last].__class__ = Ear; Ear.heard = {}
        def go(m, h, c, k=mix): x, r, w = m.attn_hyper_connection(h); y = m.linear_attn(x, mask=None, cache=c) if m.is_linear else m.self_attn(x, mask="causal", cache=c, position_ids=None); return y, r, w
        def heard_out(i): mx.eval(go(A, self.T[i], cache())[0], go(B, self.S[i], cache())[0]); return Ear.heard[id(a[last])], Ear.heard[id(b[last])]
        self.fit(short, {f"{mix}.{last}": (a[last], b[last])}, heard_out)
        for i in range(self.n):
            for m, h in ((A, self.T), (B, self.S)): y, r, w = go(m, h[i], cache()); h[i] = r + (y[..., None, :] * w[..., None]).reshape(*r.shape)
        Ear.heard = {}; sa, sb = A.mlp.shared_expert, B.mlp.shared_expert
        self.fit(short, {f"mlp.shared_expert.{k}": (sa[k], sb[k]) for k in ("gate_proj", "up_proj")}, lambda i: (A.mlp_hyper_connection(self.T[i])[0], B.mlp_hyper_connection(self.S[i])[0])); sa.down_proj.__class__ = sb.down_proj.__class__ = Ear
        def heard_down(i): mx.eval(sa(A.mlp_hyper_connection(self.T[i])[0]), sb(B.mlp_hyper_connection(self.S[i])[0])); return Ear.heard[id(sa.down_proj)], Ear.heard[id(sb.down_proj)]
        self.fit(short, {"mlp.shared_expert.down_proj": (sa.down_proj, sb.down_proj)}, heard_down)
        for m, h, f in ((A, self.T, original_experts), (B, self.S, self.experts_of)):
            W = f(l)
            for i in range(self.n): x, r, w, idx, s, shared = rear(m, h[i]); h[i] = back(r, w, experts(W, x[0], idx[0])[None], s, shared)
            del W
        e = np.mean([((lambda p, q: ((p - q) ** 2).sum() / (p ** 2).sum())(self.T[i].astype(R.F), self.S[i].astype(R.F))).item() for i in range(self.learn, self.n)]); lab.o.drop(l); self.lm.model.layers[l] = None; Ear.heard = {}; print(f"layer {l}: {time.time() - t:.0f} s, error of the streams on the exam {100 * e:.2f}% | {', '.join(self.say)}", flush=True); return e
    def head(self):
        """The output matrix last: it may mend what has come through all layers."""
        t = time.time(); self.say = []; m = [Mixed(self.lab, lambda k: False, "16").mixer, self.packed.mixer]; F = []
        for k, (mixer, h) in enumerate(zip(m, (self.T, self.S))): x = mixer(); F.append([x(h[i]) for i in range(self.n)]); mx.eval(F[-1])
        w = self.lab.o.w["lm_head.weight"].astype(mx.float16); mx.eval(w); H = X = 0
        for i in range(self.learn): h, x = sums(F[0][i], F[1][i]); H, X = H + h, X + x; mx.eval(H, X)
        v, c = choose(w, H, X, self.mode); self.new.update({f"lm_head.{n}": x for n, x in zip(("weight", "scales", "biases"), c)}); print(f"output matrix {time.time() - t:.0f} s", flush=True); return F, w, v
def rear(l, h): m, r, w = l.mlp_hyper_connection(h); p = mx.softmax(l.mlp.gate(m), axis=-1, precise=True); i = mx.argpartition(p, kth=-8, axis=-1)[..., -8:]; s = mx.take_along_axis(p, i, -1); s = s / s.sum(-1, keepdims=True) if l.mlp.norm_topk_prob else s; return m, r, w, i, s, l.mlp._shared_expert_scale(m) * l.mlp.shared_expert(m)
def judge(F, heads, P, learn, ids):
    """heads: name -> (which hidden rows, output matrix). The first is the reference."""
    out = {k: {} for k in heads}
    for n in range(learn, len(P)):
        goal = ids[n][0, 513:]; ref = None
        for v, (k, w) in heads.items():
            z = (F[k][n][0, 512:-1] @ w.T).astype(mx.float32); z = z - mx.logsumexp(z, -1, keepdims=True); mx.eval(z); ref = z if ref is None else ref; out[v].setdefault(P[n][0], []).append([x.item() for x in (-mx.take_along_axis(z, goal[:, None], -1).mean(), (mx.exp(ref) * (ref - z)).sum(-1).mean(), (ref.argmax(-1) == z.argmax(-1)).astype(mx.float32).mean())])
    kinds = list(out[next(iter(out))]); print(f"{'':34}" + "".join(f"{k:>22}" for k in kinds) + "   all: KL, same first")
    for v, d in out.items(): m = {k: np.mean(x, 0) for k, x in d.items()}; a = np.mean([x for y in d.values() for x in y], 0); print(f"{v:34}" + "".join(f"{np.exp(m[k][0]):9.3f} {m[k][1]:6.4f} {100 * m[k][2]:4.1f}" for k in kinds) + f"   {a[1]:.4f} {100 * a[2]:.1f}%", flush=True)
    return out
if __name__ == "__main__":
    learn, mode, name = int(sys.argv[1]), sys.argv[2], sys.argv[3]; lab = Lab(); from gsq_lab import fits; which = fits if "trained" in sys.argv[4:] else pack_experts; mx.set_memory_limit(9_000_000_000); P = pieces("learn", lab.tok, learn) + texts(("ru.txt", "en.txt", "code.txt"), lab.tok, 2) + pieces("exam", lab.tok, 14); two = Two(lab, P, learn, mode, name, which); print(len(P), "pieces,", learn, "to learn from", flush=True)
    for l in range(carry.LAYERS): two.layer(l)
    F, w, v = two.head(); mx.save_safetensors(f"{LAB}/{name}.safetensors", two.new); p = mx.load(f"{carry.OURS}/dense.safetensors"); old = mx.dequantize(p["lm_head.weight"], p["lm_head.scales"], p["lm_head.biases"], group_size=64, bits=4).astype(mx.float16)
    judge(F, {"original": (0, w), "new, original output matrix": (1, w), "new, output matrix of the pack": (1, old), "new": (1, v)}, P, learn, two.ids); print("GB at most:", round(mx.get_peak_memory() / 1e9, 2)); [os.remove(f"{LAB}/{f}") for f in os.listdir(LAB) if f.endswith(".tmp")]
