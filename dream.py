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
from mlx_vlm.speculative.cache_state import start_speculative_cache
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
        self.io = cf.ThreadPoolExecutor(12); self.ahead = cf.ThreadPoolExecutor(1); self.due = {}; self.zero()
        self.all = self.core(0, slots); self.belts = [self.core(EXPERTS * b, EXPERTS * (b + 1)) for b in (0, 1)]
    @property
    def now(self): return int(self.clock[0])
    @now.setter
    def now(self, v): self.clock[0] = v
    def zero(self): self.asked = self.missed = self.late = self.ahead_n = 0; self.wait = 0.0
    def core(self, a, b):
        g = SwitchGLU.__new__(SwitchGLU); nn.Module.__init__(g); g.num_experts = EXPERTS; g.activation = SwitchGLU.__init__.__defaults__[0]
        for j, p in enumerate(SHAPE):
            q = QuantizedSwitchLinear.__new__(QuantizedSwitchLinear); nn.Module.__init__(q); q.group_size, q.bits, q.mode = 64, 4, "affine"
            q.weight, q.scales, q.biases = (x if (a, b) == (0, self.n) else x[a:b] for x in self.arrays[3 * j:3 * j + 3]); setattr(g, p, q)
        mx.eval(g.parameters()); g.eval(); return g
    def third(self, job):
        layer, e, slot, j = job; at = e * EXPERT + j * THIRD
        if os.preadv(self.fd[layer], [self.bytes[k][slot * BYTES[k]:(slot + 1) * BYTES[k]] for k in range(3 * j, 3 * j + 3)], at) != THIRD: raise OSError(f"layer {layer}, expert {e}: short read")
    def whole(self, job): layer, e, slot = job; [self.third((layer, e, slot, j)) for j in range(3)]
    def drop(self, slots):
        old = self.owner[slots]; old = old[old >= 0]; self.where.reshape(-1)[old] = -1; self.owner[slots] = -1
    def give(self, layer, experts, slots): self.where[layer, experts] = slots; self.owner[slots] = layer * EXPERTS + experts
    def bring(self, layer, miss, stamp):
        """Start reading these experts into the slots unused the longest."""
        k = miss.size; v = np.argpartition(self.stamp, k - 1)[:k]; self.drop(v); self.give(layer, miss, v); self.stamp[v] = stamp; self.missed += k
        for e, p in zip(miss.tolist(), v.tolist()): self.due[layer, e] = [self.io.submit(self.third, (layer, e, p, j)) for j in range(3)]
    def fetch(self, layer, idx):
        """Read ahead what the next layer will probably ask for."""
        u = np.unique(idx); s = self.where[layer, u]; self.now += 1; self.stamp[s[s >= 0]] = self.now; miss = u[s < 0]
        if miss.size: self.bring(layer, miss, self.now); self.ahead_n += miss.size
    def need(self, layer, idx):
        """Make sure these experts are in memory; returns their slots."""
        u = np.unique(idx); s = self.where[layer, u]; self.now += 1; self.stamp[s[s >= 0]] = self.now; miss = u[s < 0]; self.asked += u.size
        if miss.size: self.bring(layer, miss, self.now); self.late += miss.size
        if self.due:
            t = time.perf_counter()
            for e in u.tolist():
                for f in self.due.pop((layer, e), ()): f.result()
            for k in [k for k, f in self.due.items() if all(x.done() for x in f)]: [x.result() for x in self.due.pop(k)]
            self.wait += time.perf_counter() - t
        return self.where[layer][idx]
    def settle(self):
        for f in self.due.values(): [x.result() for x in f]
        self.due.clear()
    # reading: whole layers on the belt
    def load(self, layer, side):
        lo = side * EXPERTS; self.drop(np.arange(lo, lo + EXPERTS)); list(self.io.map(self.whole, [(layer, e, lo + e) for e in range(EXPERTS)], chunksize=2))
    def keep(self, layer, side, last):
        """After a layer was read: its experts used last stay in the pool for the writing."""
        lo = side * EXPERTS; k = (self.n - self.BELT) // LAYERS; best = np.argsort(-last, kind="stable")[:k]; best = best[last[best] >= 0]; held = self.where[layer, best]
        self.stamp[held[held >= 0]] = self.now; new = best[held < 0]
        if new.size:
            st = self.stamp.copy(); st[:self.BELT] = np.iinfo(np.int64).max; v = np.argpartition(st, new.size - 1)[:new.size]; self.drop(v)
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
        ix = json.load(open(f"{home}/index.json")); self.model_path = ix["model"]
        self.cfg = c = TextConfig(**{**{k: v for k, v in ix["text_config"].items() if v is not None and k in TextConfig.__dataclass_fields__}, "ple_storage": {"manifest": f"{home}/table.json"}})
        self.pool = Pool(home, max(Pool.BELT + 256, int(gb * 1e9 / EXPERT))); self.lm = lm = LanguageModel(c)
        for i, l in enumerate(lm.model.layers): l.mlp.switch_mlp = Switch(self.pool, i)
        lm.model.embed_tokens = self.embed = Rows(f"{home}/embed.safetensors"); lm.set_dtype(mx.bfloat16)
        nn.quantize(lm, group_size=64, bits=4, class_predicate=lambda p, x: isinstance(x, nn.Linear) and ({"group_size": 64, "bits": 8} if p.endswith(("mlp.gate", "shared_expert_gate")) else True))
        self.dense, self.names, self.offsets, w = one_block(f"{home}/dense.safetensors"); lm.load_weights(w); lm.eval(); mx.eval(lm.parameters()); self.layers, self.mixer = lm.model.layers, lm.model.hyper_connection_mixer
        self.V = Maths(); self.guess = (8, 6); self.draft = None; self.core = None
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
        ids = np.asarray(ids, np.int64)[None]; T = ids.shape[1]; pool = self.pool; pool.settle(); seen = []; belt = T > SMALL; want = self.draft.config.sliding_window - 1 if self.draft else 0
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
                last = np.full(EXPERTS, -1, np.int64); s = np.concatenate([np.array(q).reshape(-1, 8) for q in sw._seen]); np.maximum.at(last, s.reshape(-1), np.repeat(np.arange(len(s)), 8))
                sw._belt, sw._seen = None, []; pool.now += 1; pool.keep(i, side, last)
            if i in self.eyes: seen.append(self.mixer(h[:, -want:])); mx.eval(seen[-1])
            if tick: tick(i, h)
        if belt:   # the last two layers are still on the belt: use them
            for i in (LAYERS - 2, LAYERS - 1):
                e = np.flatnonzero(pool.where[i] < 0); pool.give(i, e, i % 2 * EXPERTS + e); pool.stamp[i % 2 * EXPERTS + e] = 1
        return self.mixer(h[:, -1:]), mx.concatenate(seen, axis=-1) if seen else None
    def step(self, ids, state):
        """One pass over 1 to 8 tokens; the result does not depend on how many go together."""
        V, pool = self.V, self.pool; a = np.asarray(ids, np.int64)[None]; h = mx.tile(self.embed(a), (1, 1, self.cfg.hc_count)); a = mx.array(a); seen = []
        for i, (l, c) in enumerate(zip(self.layers, state)):
            # the routers of this layer and the next look at the state too early, before the attention: they still name most experts, and the SSD works meanwhile
            g = [self.name_experts(self.layers[j], h, n) for j, n in zip(range(i, LAYERS), self.guess) if n]; mx.async_eval(g)
            x, h, w, idx, s, shared = V.front(l, h, a, c); mx.async_eval(idx, shared)
            for j, q in zip([j for j, n in zip(range(i, LAYERS), self.guess) if n], g): pool.fetch(j, np.array(q))
            h = V.back(pool.all, x, h, w, mx.array(pool.need(i, np.array(idx))), s, shared)
            if i in self.eyes: seen.append(V._hyper_connection(self.mixer, h))
        return V._hyper_connection(self.mixer, h), mx.concatenate(seen, axis=-1) if seen else None
    def name_experts(self, l, h, n): return mx.argpartition(-l.mlp.gate(self.V._hyper_connection(l.mlp_hyper_connection, h)[0]), kth=n, axis=-1)[..., :n]
    def logits(self, hidden): return self.V._linear(self.lm.lm_head, hidden)[0].astype(mx.float32)
    def pick(self, z, temperature=0.0, top_p=1.0, top_k=0):
        if not temperature: return mx.argmax(z, axis=-1)
        z = z / temperature
        if top_k: z = mx.where(z < mx.sort(z, axis=-1)[:, -top_k][:, None], -mx.inf, z)
        if top_p < 1:
            o = mx.argsort(-z, axis=-1); p = mx.softmax(mx.take_along_axis(z, o, axis=-1), axis=-1); cut = mx.cumsum(p, axis=-1) - p >= top_p
            z = mx.put_along_axis(z, o, mx.where(cut, -mx.inf, mx.take_along_axis(z, o, axis=-1)), axis=-1)
        return mx.random.categorical(z)
    def write(self, hidden, seen, state, length, limit=512, stop=(), block=None, **how):
        """Yields tokens. hidden, seen: what read() returned; length: tokens already in the state."""
        z = self.logits(hidden)
        if mx.any(mx.isnan(z)).item(): raise ArithmeticError("NaN in the output")
        b = int(self.pick(z, **how)[-1].item()); self.passes = 0; self.took = []; done = 1; yield b
        dc = None
        if self.draft and block != 1:
            dc = self.draft.make_cache()
            for c in dc: c.offset = length - seen.shape[1]
        size = block or 4
        while b not in stop and done < limit:
            n = min(size, limit - done + 1) if dc else 1
            prop = np.array(self.draft.draft_block(b, seen, dc, n, lambda q: mx.argmax(q, axis=-1)))[0].tolist() if n > 1 else []
            tr = start_speculative_cache(state, n) if n > 1 else None; h, s = self.step([b, *prop], state); got = np.array(self.pick(self.logits(h), **how)).tolist(); ok = 0
            while ok < len(prop) and prop[ok] == got[ok]: ok += 1
            new = got[:ok + 1]
            for j, t in enumerate(new):
                if t in stop: new = new[:j + 1]; break
            if tr: tr.commit(len(new))
            seen = s[:, :len(new)] if s is not None else None; self.passes += 1; self.took.append((n, len(new))); b = new[-1]; done += len(new)
            if dc and not block: size = max(2, min(BLOCK, round(1.6 + sum(k for _, k in self.took[-8:]) / len(self.took[-8:]))))
            yield from new

if __name__ == "__main__":
    t = time.time(); assert sys.argv[1] == "pack"; pack(*sys.argv[2:]); print(f"packed in {time.time() - t:.0f} s")
