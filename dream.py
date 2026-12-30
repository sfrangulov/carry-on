"""Dream engine: a big model on a small Mac. The full Qwen4-35B-A3B, 4 bits, no experts skipped, in a few GB of memory.

One pool of memory holds experts; the SSD writes straight into it, the GPU reads straight from it.
Reading a text: the text stands still and the model rides past it, layer after layer, the next one coming from the SSD meanwhile.
Writing: the pool keeps the experts asked for last; a small draft model proposes a block and the full model checks it in one pass.
The layers' maths and the draft are mlx-vlm's; the pool, the ride and the loop are ours.

  dream.py pack MODEL OUT      MLX build of the model -> files laid out for this engine
"""
import concurrent.futures as cf, fcntl, glob, json, mmap, os, struct, sys, time
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp import ple_storage
from mlx_vlm.models.qwen4_exp.language import LanguageModel, QSAKVCache, Qwen4ExpBatchInvariantForward
from mlx_vlm.models.qwen4_moe.config import TextConfig
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
from mlx_vlm.speculative.drafters.dflash2 import dflash2

HOME = os.path.expanduser("~/.cache/dream-engine/qwen4-35b-a3b-4bit")
DRAFT = os.path.expanduser("~/.cache/huggingface/hub/models--dari-ai--Qwen4-35B-A3B-DFlash2-Agent/snapshots/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9")
EXPERTS, LAYERS, STEP, BLOCK, SMALL = 256, 40, 2048, 8, 256
# one expert on the disk: three matrices, each with its scales and biases, one after another, whole pages
PARTS = [(p, k) for p in ("gate_proj", "up_proj", "down_proj") for k in ("weight", "scales", "biases")]
SHAPE = {"gate_proj": (512, 2048), "up_proj": (512, 2048), "down_proj": (2048, 512)}
SIZE = {"weight": lambda o, i: (o, i // 8), "scales": lambda o, i: (o, i // 64), "biases": lambda o, i: (o, i // 64)}
DIMS = [SIZE[k](*SHAPE[p]) for p, k in PARTS]
BYTES = [a * b * (4 if k == "weight" else 2) for (a, b), (_, k) in zip(DIMS, PARTS)]
THIRD = sum(BYTES[:3]); EXPERT = sum(BYTES); assert THIRD * 3 == EXPERT and THIRD % 16384 == 0

# ---------------------------------------------------------------- files
def pack(model, out):
    os.makedirs(f"{out}/experts", exist_ok=True); T = {}
    for f in sorted(glob.glob(f"{model}/model-*.safetensors")):
        with open(f, "rb") as h: n = struct.unpack("<Q", h.read(8))[0]; head = json.loads(h.read(n))
        for k, v in head.items():
            if k != "__metadata__": T[k] = (f, 8 + n + v["data_offsets"][0], v["shape"])
    def experts(i):
        m = []
        for (p, k), d, b in zip(PARTS, DIMS, BYTES):
            f, at, shape = T[f"language_model.model.layers.{i}.mlp.switch_mlp.{p}.{k}"]; assert tuple(shape) == (EXPERTS, *d), (i, p, k, shape)
            m.append(np.memmap(f, np.uint8, "r", at, (EXPERTS, b)))
        with open(f"{out}/experts/{i:02d}.part", "wb") as o:
            for e in range(EXPERTS):
                for x in m: o.write(x[e])
        os.rename(f"{out}/experts/{i:02d}.part", f"{out}/experts/{i:02d}.bin")
    with cf.ThreadPoolExecutor(4) as ex: list(ex.map(experts, range(LAYERS)))
    rest = {}
    for f in sorted({v[0] for v in T.values()}):
        for k, v in mx.load(f).items():
            if k.startswith("language_model.") and "switch_mlp" not in k and "ngram_embedding" not in k: rest[k.removeprefix("language_model.")] = v
    embed = {k.rsplit(".", 1)[1]: rest.pop(k) for k in list(rest) if k.startswith("model.embed_tokens.")}
    mx.save_safetensors(f"{out}/dense.safetensors", rest); mx.save_safetensors(f"{out}/embed.safetensors", embed)
    if not os.path.exists(f"{out}/table.json"): ple_storage.materialize_interleaved_ple_store(model, f"{out}/table.json", data_file="table.rows")
    json.dump(dict(model=os.path.abspath(model), text_config=json.load(open(f"{model}/config.json"))["text_config"]), open(f"{out}/index.json", "w"))

class Table(ple_storage.QuantizedMMapNGramEmbedding):
    """The n-gram table (11.5 GB) stays on the SSD; the rows of a whole text are fetched at once by many threads."""
    threads = cf.ThreadPoolExecutor(32)
    def __init__(self, path, **kw): super().__init__(path, **kw); self._interleaved._mmap.madvise(mmap.MADV_RANDOM)
    def _read_rows(self, ids):
        ids = np.asarray(ids, np.int64); parts = np.array_split(ids, min(256, max(1, len(ids) // 16))) if len(ids) > 64 else np.array_split(ids, min(16, len(ids)))
        raw = np.concatenate(list(self.threads.map(lambda p: self._interleaved[p], parts))); w = self._packed_bytes
        return raw[:, :w].copy().view(np.uint32), raw[:, w:w + 4].copy().view(np.uint16), raw[:, w + 4:w + 8].copy().view(np.uint16)
ple_storage.QuantizedMMapNGramEmbedding = Table

class Rows(nn.Module):
    """Token embeddings by rows from the disk: 0.29 GB that need not be in memory."""
    def __init__(self, path):
        super().__init__(); n = struct.unpack("<Q", open(path, "rb").read(8))[0]; f = open(path, "rb"); f.seek(8); head = json.loads(f.read(n))
        self._m = [np.memmap(path, {"U32": np.uint32, "BF16": np.uint16}[head[k]["dtype"]], "r", 8 + n + head[k]["data_offsets"][0], tuple(head[k]["shape"])) for k in ("weight", "scales", "biases")]
    def __call__(self, ids):
        i = np.array(ids); w, s, b = (np.asarray(m[i]) for m in self._m)
        return mx.dequantize(mx.array(w), mx.array(s).view(mx.bfloat16), mx.array(b).view(mx.bfloat16), group_size=64, bits=4)

def one_block(path):
    """All dense weights in one piece of memory: MLX sees arrays, the Metal core sees the same bytes by their offsets."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); head.pop("__metadata__", None); size = max(v["data_offsets"][1] for v in head.values())
        block = mx.zeros((size,), mx.uint8); mx.eval(block); m = memoryview(np.array(block, copy=False)).cast("B"); at = 0
        while at < size: at += f.readinto(m[at:at + (1 << 28)])
    kind = {"U32": mx.uint32, "BF16": mx.bfloat16, "I64": mx.int64}; names, offsets = [], []; w = []
    for k, v in head.items(): a, b = v["data_offsets"]; w.append((k, block[a:b].view(kind[v["dtype"]]).reshape(v["shape"]))); names.append(k); offsets.append(a)
    return block, names, offsets, w

# ---------------------------------------------------------------- the pool
class Pool:
    """Slots for experts, shared by the SSD (writes) and the GPU (reads). Slots 0..511 double as the belt for reading."""
    BELT = 2 * EXPERTS
    def __init__(self, home, slots):
        self.n = slots; assert slots >= self.BELT + 256
        raw = [mx.zeros((slots, *d), mx.uint32 if k == "weight" else mx.uint16) for d, (_, k) in zip(DIMS, PARTS)]; mx.eval(raw)
        self.mem = [np.array(r, copy=False) for r in raw]; self.arrays = [r if k == "weight" else r.view(mx.bfloat16) for r, (_, k) in zip(raw, PARTS)]; mx.eval(self.arrays); self.raw = raw
        self.fd = [os.open(f"{home}/experts/{i:02d}.bin", os.O_RDONLY) for i in range(LAYERS)]
        for f in self.fd: fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        self.bytes = [memoryview(m).cast("B") for m in self.mem]
        self.where = np.full((LAYERS, EXPERTS), -1, np.int32); self.owner = np.full(slots, -1, np.int32); self.stamp = np.zeros(slots, np.int64); self.clock = np.full(1, 100, np.int64); self.use = np.zeros((3, LAYERS * EXPERTS), np.float32)
        self.io = cf.ThreadPoolExecutor(12); self.ahead = cf.ThreadPoolExecutor(1); self.zero()
        self.all = self.core(0, slots); self.belts = [self.core(EXPERTS * b, EXPERTS * (b + 1)) for b in (0, 1)]
    @property
    def now(self): return int(self.clock[0])
    @now.setter
    def now(self, v): self.clock[0] = v
    def zero(self): self.asked = self.missed = 0; self.wait = 0.0
    def core(self, a, b):
        g = SwitchGLU.__new__(SwitchGLU); nn.Module.__init__(g); g.num_experts = EXPERTS; g.activation = SwitchGLU.__init__.__defaults__[0]
        for j, p in enumerate(SHAPE):
            q = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear); nn.Module.__init__(q); q.group_size, q.bits, q.mode = 64, 4, "affine"
            q.weight, q.scales, q.biases = (x if (a, b) == (0, self.n) else x[a:b] for x in self.arrays[3 * j:3 * j + 3]); setattr(g, p, q)
        mx.eval(g.parameters()); g.eval(); return g
    def whole(self, job):
        layer, e, slot = job
        if os.preadv(self.fd[layer], [b[slot * n:(slot + 1) * n] for b, n in zip(self.bytes, BYTES)], e * EXPERT) != EXPERT: raise OSError(f"layer {layer}, expert {e}: short read")
    def drop(self, slots):
        old = self.owner[slots]; old = old[old >= 0]; self.where.reshape(-1)[old] = -1; self.owner[slots] = -1
    def give(self, layer, experts, slots): self.where[layer, experts] = slots; self.owner[slots] = layer * EXPERTS + experts
    def worth(self): u = self.use; return u[0] + .4 * u[1] + .05 * u[2]
    def used(self, layer, routes):
        """Count the uses of experts by a text's tokens, the late ones more: halved after 2, 20 and 200 tokens."""
        age = len(routes) - 1 - np.repeat(np.arange(len(routes)), 8)
        for u, half in zip(self.use, (2, 20, 200)): v = u[layer * EXPERTS:(layer + 1) * EXPERTS]; v *= 2.0 ** (-len(routes) / half); v += np.bincount(routes.reshape(-1), 2.0 ** (-age / half), EXPERTS).astype(np.float32)
    def need(self, layer, idx):
        """Make sure these experts are in memory; returns their slots."""
        self.used(layer, idx.reshape(-1, 8)); u = np.unique(idx); s = self.where[layer, u]; self.now += 1; self.stamp[s[s >= 0]] = self.now; miss = u[s < 0]; self.asked += u.size
        if miss.size:
            t = time.perf_counter(); k = miss.size; w = self.worth(); v = np.where(self.owner < 0, -1.0, w[self.owner]); v[self.stamp >= self.now - 2] = np.inf; v = np.argpartition(v, k - 1)[:k]
            self.drop(v); self.give(layer, miss, v); self.stamp[v] = self.now; self.missed += k; list(self.io.map(self.whole, [(layer, int(e), int(p)) for e, p in zip(miss, v)])); self.wait += time.perf_counter() - t
        return self.where[layer][idx]
    # reading: whole layers on the belt
    def load(self, layer, side):
        lo = side * EXPERTS; self.drop(np.arange(lo, lo + EXPERTS)); list(self.io.map(self.whole, [(layer, e, lo + e) for e in range(EXPERTS)], chunksize=2))
    def keep(self, layer, side, routes):
        """After a layer was read: its most wanted experts move from the belt into the pool for the writing."""
        self.used(layer, routes); lo = side * EXPERTS; w = self.worth()[layer * EXPERTS:(layer + 1) * EXPERTS]; best = np.argsort(-w, kind="stable")[:(self.n - self.BELT) // LAYERS]; best = best[w[best] > 0]; new = best[self.where[layer, best] < 0]
        if new.size:
            v = np.where(self.owner < 0, -1.0, self.worth()[self.owner]); v[:self.BELT] = np.inf; mine = self.where[layer, best]; v[mine[mine >= 0]] = np.inf; v = np.argpartition(v, new.size - 1)[:new.size]; self.drop(v)
            list(self.io.map(lambda p: [m.__setitem__(int(p[1]), m[lo + int(p[0])]) for m in self.mem], zip(new, v))); self.give(layer, new, v); self.stamp[v] = self.now

class Switch(nn.Module):
    """Stands where the 256 experts of a layer were."""
    def __init__(self, pool, layer): super().__init__(); self._pool, self._layer, self._belt, self._seen = pool, layer, None, []
    def __call__(self, x, indices, *a, **k):
        if self._belt is not None: self._seen.append(indices); return self._pool.belts[self._belt](x, indices, *a, **k)
        return self._pool.all(x, mx.array(self._pool.need(self._layer, np.array(indices))), *a, **k)

# ---------------------------------------------------------------- the engine
class Maths(Qwen4ExpBatchInvariantForward):
    """mlx-vlm's block forward. Its exact kernels give the same bits for 1 and 8 tokens but crawl on an M2 from 4 tokens on, so by default
    blocks of 3 and more use MLX's own product: the same weights and formulas, other rounding in the last digits. exact=True: always the same bits."""
    exact = False
    def _linear(self, q, x): return super()._linear(q, x) if self.exact or x.shape[1] < 3 else q(x)
    def _linears(self, qs, x): return super()._linears(qs, x) if self.exact or x.shape[1] < 3 else tuple(q(x) for q in qs)
    def front(self, l, h, ids, cache):
        """A layer up to the choice of experts."""
        mask = "causal" if h.shape[1] > 1 and not l.is_linear else None
        if "ple" in l: h = h + self._ple(l.ple, h, ids, cache, None)
        x, h, w = self._hyper_connection(l.attn_hyper_connection, h)
        h = self._inject(self._gated_delta(l.linear_attn, x, mask, cache) if l.is_linear else self._qsa_attention(l.self_attn, x, cache, None, mask), h, w)
        x, h, w = self._hyper_connection(l.mlp_hyper_connection, h); m = l.mlp; g = mx.softmax(self._linear(m.gate, x), axis=-1, precise=True); i = mx.argpartition(g, kth=-8, axis=-1)[..., -8:]
        s = mx.take_along_axis(g, i, axis=-1); s = s / s.sum(axis=-1, keepdims=True) if m.norm_topk_prob else s
        return x, h, w, i, s, mx.sigmoid(self._linear(m.shared_expert_gate, x)) * self._feed_forward(m.shared_expert, x)
    def back(self, core, x, h, w, slots, s, shared): return self._inject((self._switch_glu(core, x, slots) * s[..., None]).sum(axis=-2) + shared, h, w)

class Engine:
    def __init__(self, home=HOME, gb=4.0, draft=DRAFT, draft_bits=4):
        mx.set_cache_limit(600_000_000)   # more spare memory makes reading slower, not faster
        ix = json.load(open(f"{home}/index.json")); self.model_path = ix["model"]
        self.cfg = c = TextConfig(**{**{k: v for k, v in ix["text_config"].items() if v is not None and k in TextConfig.__dataclass_fields__}, "ple_storage": {"manifest": f"{home}/table.json"}})
        self.pool = Pool(home, max(Pool.BELT + 256, int(gb * 1e9 / EXPERT))); self.lm = lm = LanguageModel(c)
        for i, l in enumerate(lm.model.layers): l.mlp.switch_mlp = Switch(self.pool, i)
        lm.model.embed_tokens = self.embed = Rows(f"{home}/embed.safetensors"); lm.set_dtype(mx.bfloat16)
        nn.quantize(lm, group_size=64, bits=4, class_predicate=lambda p, x: isinstance(x, nn.Linear) and ({"group_size": 64, "bits": 8} if p.endswith(("mlp.gate", "shared_expert_gate")) else True))
        self.dense, self.names, self.offsets, w = one_block(f"{home}/dense.safetensors"); lm.load_weights(w); lm.eval(); mx.eval(lm.parameters()); self.layers, self.mixer = lm.model.layers, lm.model.hyper_connection_mixer
        self.V = Maths(); self.draft = None; self.core = None
        if draft:
            raw = json.load(open(f"{draft}/config.json")); conf = dflash2.DFlash2Config.from_dict({**raw, "is_causal": False})
            conf.is_causal = bool(raw.get("is_causal")); d = dflash2.DFlash2DraftModel(conf)   # mlx-vlm's check refuses causal blocks, its attention can do them
            d.load_weights(list(d.sanitize(mx.load(f"{draft}/model.safetensors")).items()))
            if draft_bits: nn.quantize(d, group_size=64, bits=draft_bits, class_predicate=lambda p, x: isinstance(x, nn.Linear))
            d.embed_tokens, d.lm_head = self.embed, lm.lm_head; d.eval(); mx.eval(d.parameters()); self.draft = d
        self.eyes = list(self.draft.config.target_layer_ids) if self.draft else []; mx.clear_cache()
    def fresh(self): return [ArraysCache(size=4 if "ple" in l else 2) if l.is_linear else QSAKVCache() for l in self.layers]
    def read(self, ids, state, tick=None):
        """The text goes through the model; returns the last hidden row and what the draft model wants to see (last 2,047 tokens)."""
        ids = np.asarray(ids, np.int64)[None]; T = ids.shape[1]; pool = self.pool; seen = []; belt = T > SMALL; want = self.draft.config.sliding_window - 1 if self.draft else 0
        h = mx.tile(self.embed(ids), (1, 1, self.cfg.hc_count)); ids = mx.array(ids); nxt = pool.ahead.submit(pool.load, 0, 0) if belt else None
        for i, (l, c) in enumerate(zip(self.layers, state)):
            sw = l.mlp.switch_mlp; side = i % 2
            if belt:
                t = time.perf_counter(); nxt.result(); pool.wait += time.perf_counter() - t; sw._belt = side; sw._seen = []
                if i + 1 < LAYERS: nxt = pool.ahead.submit(pool.load, i + 1, 1 - side)
            out = []
            for a in range(0, T, STEP):
                x = h[:, a:a + STEP]; x = l(x, ids[:, a:a + STEP], "causal" if x.shape[1] > 1 and not l.is_linear else None, c, None); mx.eval(x, c.state, sw._seen[-1:]); out.append(x)
            h = out[0] if len(out) == 1 else mx.concatenate(out, axis=1); del out, x
            if belt:
                s = np.concatenate([np.array(q).reshape(-1, 8) for q in sw._seen]); sw._belt, sw._seen = None, []; pool.now += 1; pool.keep(i, side, s)
            if i in self.eyes: seen.append(self.mixer(h[:, -want:])); mx.eval(seen[-1])
            if tick: tick(i, h)
        if T == 0: raise ValueError("nothing to read")
        if belt:   # the last two layers are still on the belt: use them
            for i in (LAYERS - 2, LAYERS - 1):
                e = np.flatnonzero(pool.where[i] < 0); pool.give(i, e, i % 2 * EXPERTS + e); pool.stamp[i % 2 * EXPERTS + e] = 1
        out = self.mixer(h[:, -1:]), mx.concatenate(seen, axis=-1) if seen else None; mx.eval(out[0], *out[1:] if seen else []); del h, seen; mx.clear_cache(); return out
    def close(self):
        if self.core: self.core.close(); self.core = None
        for f in self.pool.fd: os.close(f)
    def step(self, ids, state):
        """One pass over 1 to 8 tokens by MLX: the judge of the Metal core (core.py), which does the same several times faster."""
        V, pool = self.V, self.pool; a = np.asarray(ids, np.int64)[None]; h = mx.tile(self.embed(a), (1, 1, self.cfg.hc_count)); a = mx.array(a); seen = []
        for i, (l, c) in enumerate(zip(self.layers, state)):
            x, h, w, idx, s, shared = V.front(l, h, a, c); h = V.back(pool.all, x, h, w, mx.array(pool.need(i, np.array(idx))), s, shared)
            if i in self.eyes: seen.append(V._hyper_connection(self.mixer, h))
        return V._hyper_connection(self.mixer, h), mx.concatenate(seen, axis=-1) if seen else None
    def logits(self, hidden): return self.V._linear(self.lm.lm_head, hidden)[0].astype(mx.float32)
    def write(self, ids, seen, state, length, limit=512, stop=(), block=8, sure=.65, seed=None, past=None, **how):
        """Yields tokens. ids: the last 1 to 8 tokens of the text, not read yet; state, seen: what read() made of the `length` tokens before them.
        At the end the state holds self.length tokens: everything but the last token yielded. block: at most so many tokens a pass; 1: no proposals.
        past: all tokens before ids; what the text has already said once is proposed again for nothing."""
        core = self.core = self.core or core_of(self); core.begin(state, length, min(limit, 4096) + 16); rng = np.random.default_rng(seed); self.passes, self.took, self.draft_ms, self.trail = 0, [], 0.0, []; keep = 0
        echo = Echo([*past, *ids]) if past is not None and block > 1 else None; dc = self.draft.make_cache() if self.draft and block > 1 and seen is not None else None; turn = Turns(bool(dc))
        if dc:
            for c in dc: c.offset = length - seen.shape[1]
            seen = [seen]
        try:
            z = core.step(ids, 0); keep = len(ids); b = pick(real(z[-1]), rng, **how); done = 1
            if self.draft: self.trail.append(core.taps(keep))
            if dc: seen += self.trail
            yield b
            if echo: echo.add([b])
            while b not in stop and done < limit:
                t = time.perf_counter(); prop = echo.say(min(block, limit - done) - 1) if echo else []; heard = bool(prop); n = min(block, 6, limit - done)
                if turn.draft and n > 1 and not heard:
                    c = Sure(); p = self.draft.draft_block(b, mx.concatenate(seen, axis=1)[:, -(self.draft.config.sliding_window - 1):] if len(seen) > 1 else seen[0], dc, n, c); q = mx.stack(c.p); mx.eval(p, q); seen = []
                    prop = np.array(p)[0, :int((np.cumprod(np.array(q)) >= sure).sum())].tolist(); self.draft_ms += 1000 * (time.perf_counter() - t)
                z = core.step([b, *prop], keep); new = []
                for j in range(len(prop) + 1):
                    b = pick(real(z[j]), rng, **how); new.append(b)
                    if b in stop or j == len(prop) or b != prop[j]: break
                keep = len(new); self.passes += 1; self.took.append((len(prop) + 1, keep)); done += keep
                if self.draft: self.trail.append(core.taps(keep))
                if dc: seen.append(self.trail[-1])
                if echo: echo.add(new, len(prop) if heard else 0)
                if not heard: turn.passed(time.perf_counter() - t, keep)
                yield from new
        finally: self.length = core.end(state, keep)

class Echo:
    """A draft without a network: when the last tokens have stood in the text before, what followed them then is proposed again. Costs nothing and suits edits, quotes and code."""
    def __init__(self, ids): self.ids, self.at, self.need, self.size, self.said, self.right = [], {}, 3, 3, 0, 0; self.add(ids)
    def add(self, new, said=0):
        if said:   # how the last proposal went: sure of itself, it says more; wrong, it waits for a longer match
            ok = len(new) - 1; self.said += said; self.right += ok
            if ok == said: self.need, self.size = 3, min(7, self.size + 2)
            elif not ok: self.need, self.size = min(24, self.need * 2), 3
            else: self.size = max(3, ok)
        for t in new:
            if len(self.ids) >= 3: self.at[tuple(self.ids[-3:])] = len(self.ids)   # known only once something follows
            self.ids.append(t)
    def say(self, n):
        x = self.ids; p = self.at.get(tuple(x[-3:])); m = 3
        if n < 1 or not p: return []
        while m < self.need and m < p and x[p - 1 - m] == x[-1 - m]: m += 1
        return x[p:p + min(n, self.size)] if m >= self.need else []

class Turns:
    """Does the draft pay? Both ways are timed on the text at hand; the quicker one writes on, the other gets another chance later and later."""
    def __init__(self, able): self.able, self.draft, self.cost, self.left, self.rest, self.trial, self.t, self.n = able, able, {}, 10, 48, True, 0.0, 0
    def passed(self, seconds, tokens):
        if not self.able: return
        self.t += seconds; self.n += tokens; self.left -= 1
        if self.left: return
        self.cost[self.draft] = self.t / self.n; self.t = self.n = 0
        if self.trial and len(self.cost) < 2: self.draft = not self.draft; self.left = 6
        elif self.trial: best = min(self.cost, key=self.cost.get); self.rest = min(384, self.rest * 2); self.draft, self.trial, self.left = best, False, self.rest
        else: self.draft, self.trial, self.left = not self.draft, True, 6

class Sure:
    """The draft's own certainty for every token of a block."""
    def __init__(self): self.p = []
    def __call__(self, q): return mx.argmax(q, axis=-1)
    def sample_proposal(self, s): self.p.append(mx.softmax(s.astype(mx.float32), axis=-1).max()); return mx.argmax(s, axis=-1)

def real(a): return (a.astype(np.uint32) << 16).view(np.float32)
def pick(z, rng, temperature=0.0, top_p=1.0, top_k=0, min_p=0.0):
    if not temperature: return int(z.argmax())
    m = z.max(); c = np.flatnonzero(z > m - 20 * temperature)
    if top_k and c.size > top_k: c = c[np.argpartition(-z[c], top_k - 1)[:top_k]]
    c = c[np.argsort(-z[c], kind="stable")]; p = np.exp((z[c] - m).astype(np.float64) / temperature); p /= p.sum(); n = max(1, int((np.cumsum(p) - p < top_p).sum())); n = min(n, max(1, int((p >= min_p * p[0]).sum()))); return int(rng.choice(c[:n], p=p[:n] / p[:n].sum()))
def core_of(engine):
    from core import Core
    return Core(engine)

if __name__ == "__main__":
    t = time.time(); assert sys.argv[1] == "pack"; pack(*sys.argv[2:]); print(f"packed in {time.time() - t:.0f} s")
