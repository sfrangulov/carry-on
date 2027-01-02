"""Carry-on: a big model on a small Mac. The full Qwen4-35B-A3B, 4 bits, no experts skipped, in a few GB of memory.

One pool of memory holds experts; the SSD writes straight into it, the GPU reads straight from it.
Reading a text: the text stands still and the model rides past it, layer after layer, the next one coming from the SSD meanwhile.
Writing: the pool keeps the experts asked for last; what the text has already said once is proposed again and checked in one pass.
While the SSD brings an expert the GPU runs ahead without it, only to learn which experts to order next (core/core.mm).
Reading uses mlx-vlm's layers; the pool, the ride, the loop and the Metal core that writes are ours.

  carry.py pack MODEL OUT      MLX build of the model -> files laid out for this engine
"""
import collections, concurrent.futures as cf, ctypes, fcntl, glob, itertools, json, mmap, os, shutil, struct, sys, threading, time, types
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp import language, ple_storage
from mlx_vlm.models.qwen4_exp.language import LanguageModel, QSAKVCache, Qwen4ExpBatchInvariantForward
from mlx_vlm.models.qwen4_moe.config import TextConfig
from mlx_vlm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU
from look import best, look
import rows

HERE = os.path.dirname(os.path.abspath(__file__))
PACKS = [os.path.expanduser(f"~/.cache/carry-on/qwen4-35b-a3b-{x}") for x in ("gsq", "4bit-fine")]   # trained experts of 2 and 3 bits, or ours of 4: the first that is built (small.py)
HOME = os.path.expanduser(os.environ.get("PACK") or next((x for x in PACKS if os.path.exists(f"{x}/index.json")), PACKS[-1]))   # scales and biases in float16: an M2 has no bfloat16 in hardware
OURS = os.path.expanduser(os.environ.get("PACK") or PACKS[-1])   # the pack that this file makes
EXPERTS, LAYERS, STEP, BLOCK, SMALL, TAIL = 256, 40, 512, 8, 100, 256; WIDE = 2048; AHEAD = 1; DENSE = 2048
# one expert on the disk: three matrices, each with its scales and biases, one after another, whole pages
PARTS = [(p, k) for p in ("gate_proj", "up_proj", "down_proj") for k in ("weight", "scales", "biases")]
SHAPE = {"gate_proj": (512, 2048), "up_proj": (512, 2048), "down_proj": (2048, 512)}
SIZE = {"weight": lambda o, i: (o, i // 8), "scales": lambda o, i: (o, i // 64), "biases": lambda o, i: (o, i // 64)}
DIMS = [SIZE[k](*SHAPE[p]) for p, k in PARTS]
BYTES = [a * b * (4 if k == "weight" else 2) for (a, b), (_, k) in zip(DIMS, PARTS)]
THIRD = sum(BYTES[:3]); EXPERT = sum(BYTES); assert THIRD * 3 == EXPERT and THIRD % 16384 == 0

# ---------------------------------------------------------------- files
def halves(raw): return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float16).tobytes()   # exact for all experts of this model
def small_files(model, out):
    """Tokenizer, chat template and settings of the model go into the pack, so that the source can be deleted."""
    os.makedirs(f"{out}/model", exist_ok=True)
    for f in ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"): shutil.copyfile(f"{model}/{f}", f"{out}/model/{f}")
def pack(model, out):
    if not (files := sorted(glob.glob(f"{model}/model-*.safetensors"))): raise SystemExit(f"! no model in {model}")
    os.makedirs(f"{out}/experts", exist_ok=True); T = {}
    for f in files:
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
                for x, (_, k) in zip(m, PARTS): o.write(x[e] if k == "weight" else halves(x[e]))
        os.rename(f"{out}/experts/{i:02d}.part", f"{out}/experts/{i:02d}.bin")
    with cf.ThreadPoolExecutor(4) as ex: list(ex.map(experts, range(LAYERS)))
    rest = {}
    for f in sorted({v[0] for v in T.values()}):
        for k, v in mx.load(f).items():
            if k.startswith("language_model.") and "switch_mlp" not in k and "ngram_embedding" not in k: rest[k.removeprefix("language_model.")] = v.astype(mx.float16) if v.dtype == mx.bfloat16 else v
    embed = {k.rsplit(".", 1)[1]: rest.pop(k) for k in list(rest) if k.startswith("model.embed_tokens.")}
    mx.save_safetensors(f"{out}/dense.safetensors", rest); mx.save_safetensors(f"{out}/embed.safetensors", embed)
    if not os.path.exists(f"{out}/table.json"): ple_storage.materialize_interleaved_ple_store(model, f"{out}/table.json", data_file="table.rows")
    small_files(model, out)
    json.dump(dict(model="model", text_config=json.load(open(f"{model}/config.json"))["text_config"]), open(f"{out}/index.json", "w"))

def pack_head(source, out=OURS, few=64):
    """The model's own look-ahead head (mtp.*, left out of the MLX build; fetch.py brings it): 4 bits, only the experts it uses most."""
    w, o = mx.load(source), {}; keep = json.load(open(f"{HERE}/core/head_experts.json"))[:int(few)]
    def add(k, x, bits=4): q = mx.quantize(x.astype(mx.float32), group_size=64, bits=bits); o.update({f"{k}.{n}": v if n == "weight" else v.astype(mx.float16) for n, v in zip(("weight", "scales", "biases"), q)}); mx.eval(q)
    for k, x in w.items():
        k = k.removesuffix(".weight")
        if k.endswith("gate_up_proj"): x = x[mx.array(keep)]; add("mtp.pool.gate_proj", x[:, :512]); add("mtp.pool.up_proj", x[:, 512:])
        elif k.endswith("experts.down_proj"): add("mtp.pool.down_proj", x[mx.array(keep)])
        elif x.ndim == 2: add(k, x, 8 if k.endswith("gate") else 4)
        else: o[k + ".weight"] = x.astype(mx.float16)
    m = np.full(EXPERTS, 0xffffffff, np.uint32); m[keep] = np.arange(len(keep)); o["mtp.map"] = mx.array(m); mx.save_safetensors(f"{out}/head.safetensors", o)

def pack_fine(old, finer, out=OURS):
    """The pack again with 8 bits where they pay: hyper-connections, token embeddings, keys and values of the n-gram table (studies/finer_test.py: 0.2 GB more, most of the gain of 8 bits for all common layers). finer: those layers of Unsloth's MLX build, from fetch.py. All else is the old pack, by hard links."""
    os.makedirs(f"{out}/experts"); shutil.copytree(f"{old}/model", f"{out}/model"); [shutil.copyfile(f"{old}/{f}", f"{out}/{f}") for f in ("index.json", "table.json")]
    for f in ("table.rows", "head.safetensors", *(f"experts/{i:02d}.bin" for i in range(LAYERS))): os.link(f"{old}/{f}", f"{out}/{f}")
    new = {k: x if x.dtype == mx.uint32 else x.astype(mx.float16) for k, x in mx.load(finer).items()}; o = mx.load(f"{old}/dense.safetensors")
    for k in [k for k in o if k.endswith(".scales") and ("hyper_connection" in k or ".ple." in k)]:
        for n in ("weight", "scales", "biases"): q = k[:-6] + n; o[q] = new["language_model." + q]
    mx.save_safetensors(f"{out}/dense.safetensors", o); mx.save_safetensors(f"{out}/embed.safetensors", {n: new[f"language_model.model.embed_tokens.{n}"] for n in ("weight", "scales", "biases")})

class Table(ple_storage.QuantizedMMapNGramEmbedding):
    """The n-gram table (11.5 GB) stays on the SSD; the rows of a whole text are fetched at once by many threads."""
    threads = cf.ThreadPoolExecutor(32)
    def __init__(self, path, **kw): super().__init__(path, **kw); self._interleaved._mmap.madvise(mmap.MADV_RANDOM); self.file = os.open(self._interleaved.filename, os.O_RDONLY)
    def __call__(self, ids): return super().__call__(ids).astype(mx.float16)
    def _read_rows(self, ids):
        """A few rows through the mapped file. Many: each once, by pread, 2 to 3 times as quick, since 32 threads that fault pages into one mapping wait for each other (measure/table.py)."""
        ids = np.asarray(ids, np.int64); w, wide = self._packed_bytes, self._interleaved.shape[1]
        if len(ids) <= 64: raw = np.concatenate(list(self.threads.map(lambda p: self._interleaved[p], np.array_split(ids, min(16, len(ids))))))
        else:
            rows, back = np.unique(ids, return_inverse=True); raw = np.empty((len(rows), wide), np.uint8)
            def some(part):
                for j in part: raw[j] = np.frombuffer(os.pread(self.file, wide, int(rows[j]) * wide), np.uint8)
            list(self.threads.map(some, np.array_split(np.arange(len(rows)), min(256, max(1, len(rows) // 16))))); raw = raw[back]
        return raw[:, :w].copy().view(np.uint32), raw[:, w:w + 4].copy().view(np.uint16), raw[:, w + 4:w + 8].copy().view(np.uint16)
ple_storage.QuantizedMMapNGramEmbedding = Table

def attention(q, k, v, *blocks, scale, block_size, causal, mask_factory, theirs=language.dispatch_qsa_attention, **how):
    """Reading: our kernel, 5 times as quick as the one of mlx-vlm in a long talk; up to 2,048 tokens every block is chosen and the usual attention does."""
    n = k.shape[-2]
    if causal and q.shape[-2] > BLOCK and n <= DENSE: return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    if causal and q.shape[-2] > BLOCK and q.dtype == mx.float16 and q.shape[0] == 1: return look(q, k, v, *blocks, scale)
    return theirs(q, k, v, *blocks, scale=scale, block_size=block_size, causal=causal, mask_factory=mask_factory, **how)
language.dispatch_qsa_attention = attention
def pointwise(streams, size, theirs=language._qwen4_hyper_pointwise):
    act, mix, gate = theirs(streams, size); return act, lambda up, x: rows.mix(up, x) if x.dtype == up.dtype == mx.float16 and x.shape[0] == 1 and x.shape[2:] == (8192,) else mix(up, x), gate
language._qwen4_hyper_pointwise = pointwise

class Memory(QSAKVCache):
    """What an attention layer keeps of a talk, once, in one place: MLX adds to it while it reads, the Metal core while it writes, bookmarks lean on it.
    This object is only a length over that place, so its copy is a bookmark. Who goes on from the end adds there; who goes on from the middle gets a place of their own.
    Four tokens share one index key, the mean of their own ones. Those are not kept: only the rows of the last, unfinished block (rest, 0 to 3 of them), and they go with this object."""
    SPARE, index_block_ratio = 4096, 4
    def __init__(self): self.offset, self.place, self.rest = 0, None, None
    keys, values = property(lambda s: s.place and s.place.k), property(lambda s: s.place and s.place.v)
    arrays = property(lambda s: [s.place.k, s.place.v, s.place.bk] if s.place else [])
    def room(self, more, kind=mx.float16):
        """Space for `more` tokens after mine; one layer at a time, so that a growing talk never lies twice."""
        p, n = self.place, self.offset; mine = p is not None and p.end == n
        if mine and n + more <= p.size: return
        size = -(-(n + more) // self.SPARE) * self.SPARE; new = [mx.zeros(s, p.k.dtype if p else kind) for s in ((1, 2, size, 256), (1, 2, size, 256), (1, 1, size // 4, 128))]
        if n: new = [mx.slice_update(x, old[..., :m, :], mx.array([0]), axes=(-2,)) for x, old, m in zip(new, self.arrays, (n, n, n // 4))]
        mx.eval(new); mine or setattr(self, "place", p := types.SimpleNamespace(end=n)); p.k, p.v, p.bk = new; p.size = size; del new
        mx.clear_cache()
    def at(self, n, rest): self.offset = self.place.end = n; self.rest = rest   # the core has written so far
    def index(self, indexer, raw):
        """The own index keys of new tokens: every block that is whole now gets its one key. Returns those of all whole blocks."""
        n, T = self.offset, raw.shape[1]; self.room(T, raw.dtype); p = self.place; f, m = n // 4, (n + T) // 4; raw = raw if self.rest is None else mx.concatenate([self.rest, raw], axis=1); p.end = n + T
        if m > f: p.bk[:, :, f:m] = indexer._apply_rope(indexer.k_layernorm(raw[:, :4 * (m - f)].reshape(1, m - f, 4, 128).astype(mx.float32).mean(2).astype(p.bk.dtype))[:, None], 4 * mx.arange(f, m, dtype=mx.int32)[None])
        self.rest = mx.contiguous(raw[:, 4 * (m - f):]) if (n + T) % 4 else None; return p.bk[:, :, :m]
    def update_and_fetch(self, k, v): n, p = self.offset, self.place; self.offset = m = p.end; p.k[..., n:m, :] = k; p.v[..., n:m, :] = v; return p.k[..., :m, :], p.v[..., :m, :]
    @property
    def state(self): n = self.offset; return (self.keys[..., :n, :], self.values[..., :n, :], self.rest, mx.arange(n)[None], self.place.bk[:, :, :n // 4] if n > 3 else None, 4) if self.place else (None,) * 6
    @state.setter
    def state(self, new):
        """Files written before 2027 hold the own index keys of all tokens: the last ones are taken."""
        k, v, raw, _, bk, _ = new; n = self.offset = k.shape[2]; self.rest = mx.contiguous(raw[:, raw.shape[1] - n % 4:]) if n % 4 else None; self.place = types.SimpleNamespace(k=k, v=v, bk=mx.zeros((1, 1, 0, 128), k.dtype) if bk is None else bk, end=n, size=n)
        if self.place.bk.shape[2] != n // 4: raise ValueError("a state without all its index keys")
        if n % 4: mx.eval(self.rest)

def select(self, qk, cache, position_ids, theirs=language.Qwen4ExpQSAIndexer.select_from_projected):
    """Which blocks each token looks at: the model's own steps, but the best 512 are picked by a kernel of ours in place of sorting all."""
    B, T, _ = qk.shape
    if not isinstance(cache, Memory): return theirs(self, qk, cache, position_ids)
    n = cache.offset; k = cache.index(self, qk[..., 512:])
    if T <= BLOCK or qk.dtype != mx.float16 or n + T <= DENSE:   # of the own keys theirs wants to know only how many there are: all blocks have theirs already
        return theirs(self, qk, types.SimpleNamespace(offset=n, index_block_keys=k, index_block_ratio=4, update_indexer=lambda raw, at: (mx.broadcast_to(mx.zeros((1, 1, 1), raw.dtype), (1, n + T, 128)), at)), position_ids)
    ends = n + mx.arange(T, dtype=mx.int32) + 1; position_ids = self._default_position_ids(1, n, T) if position_ids is None else position_ids
    qk = qk.reshape(1, T, 5, 128); q = self._apply_rope(self.q_layernorm(qk[:, :, :4]).transpose(0, 2, 1, 3), position_ids); score = mx.maximum(q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2), 0).sum(1)
    return types.SimpleNamespace(selected_blocks=best(score[0], ends)[None], query_ends=ends[None], complete_counts=ends[None] // 4, left_padding=mx.zeros((1,), mx.int32), key_len=n + T, zero_padding=True)
language.Qwen4ExpQSAIndexer.select_from_projected = select

class Rows(nn.Module):
    """Token embeddings by rows from the disk: 0.29 GB that need not be in memory."""
    def __init__(self, path):
        super().__init__(); n = struct.unpack("<Q", open(path, "rb").read(8))[0]; f = open(path, "rb"); f.seek(8); head = json.loads(f.read(n))
        self._m = [np.memmap(path, {"U32": np.uint32, "F16": np.float16}[head[k]["dtype"]], "r", 8 + n + head[k]["data_offsets"][0], tuple(head[k]["shape"])) for k in ("weight", "scales", "biases")]
    def __call__(self, ids):
        i = np.array(ids); w, s, b = (np.asarray(m[i]) for m in self._m)
        return mx.dequantize(mx.array(w), mx.array(s), mx.array(b), group_size=64, bits=w.shape[-1] // s.shape[-1] // 2)

def finer(shapes):
    """The matrices of a file that are kept in 8 bits; the others have 4."""
    return {k[:-7] for k, d in shapes.items() if k.endswith(".scales") and shapes[k[:-6] + "weight"][-1] == 16 * d[-1]}
def one_block(path):
    """All dense weights in one piece of memory: MLX sees arrays, the Metal core sees the same bytes by their offsets."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); head.pop("__metadata__", None); size = max(v["data_offsets"][1] for v in head.values())
        block = mx.zeros((size,), mx.uint8); mx.eval(block); m = memoryview(np.array(block, copy=False)).cast("B"); at = 0
        while at < size: at += f.readinto(m[at:at + (1 << 28)])
    kind = {"U32": mx.uint32, "F16": mx.float16, "I64": mx.int64}; names, offsets = [], []; w = []
    for k, v in head.items(): a, b = v["data_offsets"]; w.append((k, block[a:b].view(kind[v["dtype"]]).reshape(v["shape"]))); names.append(k); offsets.append(a)
    return block, names, offsets, w

# ---------------------------------------------------------------- the pool
class Pool:
    """Slots for experts, shared by the SSD (writes) and the GPU (reads). Slots 0..511 double as the belt for reading."""
    BELT = 2 * EXPERTS; paged = False
    @classmethod
    def slots(cls, gb): return max(cls.BELT + 256, int(gb * 1e9 / EXPERT))
    @property
    def gb(self): return self.n * EXPERT / 1e9
    def __init__(self, home, slots):
        self.fd = [os.open(f"{home}/experts/{i:02d}.bin", os.O_RDONLY) for i in range(LAYERS)]
        for f in self.fd: fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        self.clock = np.full(1, 100, np.int64); self.use = np.zeros((3, LAYERS * EXPERTS), np.float32); self.io = cf.ThreadPoolExecutor(12); self.copies = cf.ThreadPoolExecutor(4); self.gate = threading.Condition(); self.zero(); self.take(slots)
    def take(self, slots):
        self.n = slots; assert slots >= self.BELT + 256
        raw = [mx.zeros((slots, *d), mx.uint32 if k == "weight" else mx.uint16) for d, (_, k) in zip(DIMS, PARTS)]; mx.eval(raw)
        self.mem = [np.array(r, copy=False) for r in raw]; self.arrays = [r if k == "weight" else r.view(mx.float16) for r, (_, k) in zip(raw, PARTS)]; mx.eval(self.arrays); self.raw = raw
        self.bytes = [memoryview(m).cast("B") for m in self.mem]
        self.where = np.full((LAYERS, EXPERTS), -1, np.int32); self.owner = np.full(slots, -1, np.int32); self.stamp = np.zeros(slots, np.int64)
        self.all = self.core(0, slots); self.belts = [self.core(EXPERTS * b, EXPERTS * (b + 1)) for b in (0, 1)]
    def let_go(self): self.mem = self.arrays = self.raw = self.bytes = self.all = self.belts = None; mx.clear_cache()
    def fill(self):
        """The most wanted experts into an empty pool."""
        w = self.worth(); e = np.argsort(-w, kind="stable")[:self.n]; e = e[w[e] > 0]; s = np.arange(self.n - e.size, self.n); list(self.io.map(self.whole, [(int(x) // EXPERTS, int(x) % EXPERTS, int(p)) for x, p in zip(e, s)])); self.where.reshape(-1)[e] = s; self.owner[s] = e
    @property
    def now(self): return int(self.clock[0])
    @now.setter
    def now(self, v): self.clock[0] = v
    def zero(self): self.asked = self.missed = self.carried = 0; self.wait = 0.0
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
    def load(self, layer, side): lo = side * EXPERTS; self.drop(np.arange(lo, lo + EXPERTS)); list(self.io.map(self.whole, [(layer, e, lo + e) for e in range(EXPERTS)], chunksize=2))   # a whole layer, for studies
    # reading: a layer's experts come onto its side of the belt, those the router has asked for first, the others by their worth while there is time; what the pool holds is copied, not read again. The GPU gets the belt and not the pool: MLX has a kernel three times as quick for sorted rows, but only when there are 4 rows for every expert it is shown
    belt, planned = [None, None], LAYERS
    def start(self):
        with self.gate: self.planned = LAYERS   # a reading that was broken off may still have loads on their way: no new ones, and wait for the last
        for side in (0, 1):
            if b := self.belt[side]: b.queue.clear(); self.still(side)
        self.drop(np.arange(self.BELT)); self.belt, self.planned, self.reached = [None, None], 0, -1
    def go_on(self, at=None):
        """The next layer may come when this one is here and the one before is done with. at: the layer that is computed now."""
        with self.gate:
            if at is not None: self.reached = at
            n = self.planned
            if n >= LAYERS or n > self.reached + 1 or n and (self.belt[(n - 1) % 2].queue or self.belt[(n - 1) % 2].moving): return
            side = n % 2; self.still(side); w = self.worth()[n * EXPERTS:(n + 1) * EXPERTS]
            self.belt[side] = b = types.SimpleNamespace(layer=n, had=self.where[n].copy(), here=np.zeros(EXPERTS, bool), queue=collections.deque(np.argsort(-w, kind="stable").tolist()), moving=0, cond=threading.Condition(), lost=None); self.planned_as(b)
            self.planned = n + 1; self.gate.notify_all()
        for _ in range(12): self.io.submit(self.carry, b)
    def planned_as(self, b): pass
    def still(self, side):   # nothing is on its way to this side any more
        if b := self.belt[side]:
            with b.cond: b.cond.wait_for(lambda: not b.moving)
    def carry(self, b):
        while True:
            with b.cond:
                if not b.queue: break
                e = b.queue.popleft(); b.moving += 1
            try:
                to, old = b.layer % 2 * EXPERTS + e, b.had[e]
                if old < 0: self.whole((b.layer, e, to)); self.carried += 1
                else:
                    for m in self.mem: m[to] = m[old]
            except Exception as x: b.lost = x
            with b.cond: b.here[e] = True; b.moving -= 1; b.cond.notify_all()
        self.go_on()
    def ask(self, layer, indices, last):
        """Wait until the experts these tokens go to are here. last: no more tokens will ask in this layer."""
        with self.gate: self.gate.wait_for(lambda: self.planned > layer)
        b = self.belt[layer % 2]
        if not b.here.all():   # else no need to stop the GPU for the names
            u = np.unique(np.array(indices)); t = time.perf_counter()
            with b.cond: now = {int(e) for e in u if not b.here[e]}; q = b.queue; b.queue = collections.deque([e for e in q if e in now] + ([] if last else [e for e in q if e not in now])); b.cond.wait_for(lambda: b.here[u].all())
            self.wait += time.perf_counter() - t
        if b.lost: raise b.lost
        self.go_on(); return self.belts[layer % 2]
    def keep(self, layer, routes):
        """After a layer was read: its most wanted experts move from the belt into the pool for the writing."""
        self.used(layer, routes); side = layer % 2; b = self.belt[side]; w = self.worth()[layer * EXPERTS:(layer + 1) * EXPERTS]; best = np.argsort(-w, kind="stable")[:(self.n - self.BELT) // LAYERS]; best = best[(w[best] > 0) & b.here[best]]
        with self.gate:   # the next layer counts on what it has found in the pool
            new = best[self.where[layer, best] < 0]; n = self.belt[1 - side]
            if not new.size: return
            v = np.where(self.owner < 0, -1.0, self.worth()[self.owner]); v[:self.BELT] = np.inf; mine = self.where[layer, best]; v[mine[mine >= 0]] = np.inf
            if n and n.layer == layer + 1: v[n.had[n.had >= 0]] = np.inf
            v = np.argpartition(v, new.size - 1)[:new.size]; self.drop(v); self.give(layer, new, v); self.stamp[v] = self.now
        list(self.copies.map(lambda p: [m.__setitem__(int(p[1]), m[side * EXPERTS + int(p[0])]) for m in self.mem], zip(new, v)))
    def stop(self):   # the last two layers are still on the belt: use them
        for side in (0, 1): self.still(side); b = self.belt[side]; e = np.flatnonzero(b.here & (self.where[b.layer] < 0)); self.give(b.layer, e, side * EXPERTS + e); self.stamp[side * EXPERTS + e] = 1

class Pages(Pool):
    """The pool as one block of bytes in pages of 4,096, for experts of several kinds: each layer has its own bits, small.py tells how 2 and 3 lie. kinds: for each layer the bits of gate and up, and of down.
    Slots have a few sizes, laid in turns, so the belt at the beginning takes from each its share; an expert goes only to slots of its layer's size. When a text is read, what the pool holds is used where it lies."""
    paged = True; PAGE = 4096
    def __init__(self, home, kinds, gb):
        self.bits = [tuple(k) for k in kinds]; self.size = np.array([2 * rows.PAGES[a] + rows.PAGES[b] for a, b in self.bits]); self.side = EXPERTS * int(self.size.max()); sizes = sorted(set(self.size.tolist())); waste = lambda g: sum(min(r for r in g if r >= z) - z for z in self.size)
        self.room = np.array(min((g for n in range(1, 4) for g in itertools.combinations(sizes, n) if g[-1] == sizes[-1]), key=waste))   # at most three sizes of slots, those that waste least
        self.kind = np.array([int(np.flatnonzero(self.room >= z)[0]) for z in self.size], np.uint8); super().__init__(home, self.slots(gb))
    def slots(self, gb): return max(int(gb * 1e9 / self.PAGE), 2 * self.side + LAYERS * 12 * int(self.size.max()))   # here: pages
    @property
    def gb(self): return self.pages * self.PAGE / 1e9
    def take(self, pages):
        self.pages = pages; n = np.bincount(self.kind, minlength=len(self.room)).astype(float); share = n * (pages / (n * self.room).sum()); few = share < 96   # a pass of 8 tokens may want 64 experts of one layer
        share[few] = 96; share[~few] = n[~few] * ((pages - (96 * self.room[few]).sum()) / (n * self.room)[~few].sum()); self.many = share.astype(int); k = np.repeat(np.arange(len(n)), self.many); turn = np.concatenate([(np.arange(m) + .5) / m for m in self.many]); self.sort = k[np.argsort(turn, kind="stable")].astype(np.uint8)
        end = np.cumsum(self.room[self.sort]); self.page = (end - self.room[self.sort]).astype(np.uint32); self.n = len(self.page); self.BELT = int(np.searchsorted(self.page, 2 * self.side)); assert end[-1] <= pages
        self.raw = mx.zeros((pages, self.PAGE // 4), mx.uint32); mx.eval(self.raw); self.mem = [np.array(self.raw, copy=False)]; self.bytes = memoryview(self.mem[0]).cast("B")
        self.where = np.full((LAYERS, EXPERTS), -1, np.int32); self.owner = np.full(self.n, -1, np.int32); self.stamp = np.zeros(self.n, np.int64)
    def let_go(self): self.mem = self.raw = self.bytes = None; mx.clear_cache()
    def bring(self, layer, e, page):
        n = int(self.size[layer]) * self.PAGE; at = int(page) * self.PAGE
        if os.preadv(self.fd[layer], [self.bytes[at:at + n]], e * n) != n: raise OSError(f"layer {layer}, expert {e}: short read")
    def whole(self, job): layer, e, slot = job; self.bring(layer, e, self.page[slot])
    def fill(self):
        w = self.worth().reshape(LAYERS, EXPERTS); jobs = []
        for k in range(len(self.room)): l = np.flatnonzero(self.kind == k); v = w[l].ravel(); s = np.flatnonzero(self.sort == k)[::-1]; e = np.argsort(-v, kind="stable")[:len(s)]; e = e[v[e] > 0]; jobs += [(int(l[x // EXPERTS]), int(x % EXPERTS), int(p)) for x, p in zip(e, s)]
        list(self.io.map(self.whole, jobs))
        for l, e, p in jobs: self.where[l, e] = p; self.owner[p] = l * EXPERTS + e
    def cheapest(self, layer, k, spare):
        """k slots of this layer's size whose experts are worth least."""
        v = np.where(self.owner < 0, -1.0, self.worth()[self.owner]); v[spare] = np.inf; v[self.sort != self.kind[layer]] = np.inf; v = np.argpartition(v, k - 1)[:k]; assert (self.sort[v] == self.kind[layer]).all(); return v
    def need(self, layer, idx):
        """Make sure these experts are in memory; returns where each of the 256 begins. Only those of this very call are kept from leaving: what was asked for before has been computed, as the router's choice is known here. To spare the two calls before as well left no room in a layer with 96 slots, about once in 350 short texts (tests/room_test.py)."""
        self.used(layer, idx.reshape(-1, 8)); u = np.unique(idx); s = self.where[layer, u]; self.now += 1; self.stamp[s[s >= 0]] = self.now; miss = u[s < 0]; self.asked += u.size
        if miss.size: t = time.perf_counter(); v = self.cheapest(layer, miss.size, self.stamp == self.now); self.drop(v); self.give(layer, miss, v); self.stamp[v] = self.now; self.missed += miss.size; list(self.io.map(self.whole, [(layer, int(e), int(p)) for e, p in zip(miss, v)])); self.wait += time.perf_counter() - t
        return self.page[self.where[layer]]
    def carry(self, b):
        while True:
            with b.cond:
                if not b.queue: break
                e = b.queue.popleft(); b.moving += 1
            try:
                if b.had[e] < 0: self.bring(b.layer, e, b.page[e]); self.carried += 1
            except Exception as x: b.lost = x
            with b.cond: b.here[e] = True; b.moving -= 1; b.cond.notify_all()
        self.go_on()
    def planned_as(self, b): b.page = np.where(b.had >= 0, self.page[b.had], b.layer % 2 * self.side + np.arange(EXPERTS) * self.size[b.layer]).astype(np.uint32); return b
    def ask(self, layer, indices, last): super().ask(layer, indices, last); return self.belt[layer % 2].page
    belts = (None, None)
    def keep(self, layer, routes):
        self.used(layer, routes); b = self.belt[layer % 2]; w = self.worth()[layer * EXPERTS:(layer + 1) * EXPERTS]; k = self.kind[layer]; best = np.argsort(-w, kind="stable")[:int((self.sort[self.BELT:] == k).sum() // (self.kind == k).sum())]; best = best[(w[best] > 0) & b.here[best]]
        with self.gate:   # the next layer counts on what it has found in the pool
            new = best[self.where[layer, best] < 0]; n = self.belt[1 - layer % 2]
            if not new.size: return
            spare = np.zeros(self.n, bool); spare[:self.BELT] = True; mine = self.where[layer, best]; spare[mine[mine >= 0]] = True
            if n and n.layer == layer + 1: spare[n.had[n.had >= 0]] = True
            v = self.cheapest(layer, new.size, spare); self.drop(v); self.give(layer, new, v); self.stamp[v] = self.now
        m, z = self.mem[0], int(self.size[layer]); list(self.copies.map(lambda p: m.__setitem__(slice(int(p[1]), int(p[1]) + z), m[int(p[0]):int(p[0]) + z]), zip(b.page[new], self.page[v])))
    def stop(self):
        for side in (0, 1): self.still(side)
    def say(self, layer, x, idx, page): return rows.paged(x, idx, self.raw, mx.array(page), self.bits[layer])

class Switch(nn.Module):
    """Stands where the 256 experts of a layer were."""
    def __init__(self, pool, layer): super().__init__(); self._pool, self._layer, self._seen, self._last = pool, layer, None, True   # _seen: the choices of the router while a long text is read
    def __call__(self, x, indices, *a, **k):
        if self._pool.paged:
            if self._seen is None:
                out, n = [], max(1, int(self._pool.many[self._pool.kind[self._layer]]) // 12)   # a layer with few slots takes a short text in pieces
                for a in range(0, x.shape[1], n): i = indices[:, a:a + n]; out.append(self._pool.say(self._layer, x[:, a:a + n].astype(mx.float16), i, self._pool.need(self._layer, np.array(i)))); x.shape[1] > n and mx.eval(out[-1])
                return out[0] if len(out) == 1 else mx.concatenate(out, axis=1)
            self._seen.append(indices); page = self._pool.ask(self._layer, indices, self._last)
            return self._pool.say(self._layer, x.astype(mx.float16), indices, page)
        if self._seen is not None: self._seen.append(indices); belt = self._pool.ask(self._layer, indices, self._last); return rows.experts(x, indices, belt) if x.dtype == mx.float16 else belt(x, indices, *a, **k)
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

LIBC = ctypes.CDLL(None)
def sysctl(name): v, n = ctypes.c_int(0), ctypes.c_size_t(4); LIBC.sysctlbyname(name.encode(), ctypes.byref(v), ctypes.byref(n), None, 0); return v.value
def pressure(): return sysctl("kern.memorystatus_vm_pressure_level")   # what macOS says itself, 1: calm, 2: short, 4: critical
clock = time.monotonic

class Norm(language.Qwen4ExpRMSNorm):
    """The norm of the four streams, 2,048 numbers each: the model's formula in one kernel of our own, 1.4 ms down to 0.3 for 512 tokens."""
    kernel = mx.fast.metal_kernel(name="streams", input_names=["x", "w", "eps"], output_names=["y"], source="""
        uint r = threadgroup_position_in_grid.x, i = thread_position_in_threadgroup.x * 2; auto a = (device const half4*)(x + r * 2048), g = (device const half4*)(w + r % 4 * 2048); auto o = (device half4*)(y + r * 2048);
        float4 u = float4(a[i]), v = float4(a[i + 1]); threadgroup float part[64]; part[simdgroup_index_in_threadgroup] = simd_sum(dot(u, u) + dot(v, v)); threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = 0; for (uint k = 0; k < simdgroups_per_threadgroup; k++) s += part[k]; s = rsqrt(s / 2048 + eps[0]); o[i] = half4(u * s * (1 + float4(g[i]))); o[i + 1] = half4(v * s * (1 + float4(g[i + 1])));""")
    def __call__(self, x):
        if x.dtype != mx.float16 or x.shape[-1] != 8192 or self.group_size != 2048: return super().__call__(x)
        return self.kernel(inputs=[x, self.weight, mx.array([self.eps])], grid=(256 * (x.size // 2048), 1, 1), threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float16])[0]
def branch(part, h, *a, **k): x, rest, w = part[0](h); y = part[1](x, *a, **k); return rest + (y[..., None, :] * w[..., None]).reshape(*rest.shape)
def first(l, h, ids, mask, cache):   # the two halves of the model's own layer
    if "ple" in l: h = h + l.ple(h, ids, cache, mask)
    return branch((l.attn_hyper_connection, l.linear_attn if l.is_linear else l.self_attn), h, mask=mask, cache=cache, **({} if l.is_linear else {"position_ids": None}))
def second(l, h): return branch((l.mlp_hyper_connection, l.mlp), h)

class Engine:
    QUICK = 0.09   # the setting for `--quick`
    home = float(os.environ.get("HOME_RULE", 0))   # how much of the experts' say may be missing in a layer rather than waited for, see choose() in core.mm; 0: every expert is waited for, bit for bit the model
    dare, sure = int(os.environ.get("DARE", 2)), float(os.environ.get("SURE", .5))   # how many tokens the look-ahead head may propose, and how sure it must be of all of them together
    ahead = int(os.environ["DEPTH"]) if "DEPTH" in os.environ else None   # layers a run ahead may go; None: 1, or 0 where a slow pace leaves time for the SSD (a second layer is 2% quicker for 8% more energy, measure/energy.py)
    trust = int(os.environ.get("TRUST", 99))   # an echo longer than this needs no word of the head; 99: the head always vouches, 32 against 29 tokens a second on edits and code
    def __init__(self, home=HOME, gb=4.0, polite=False):
        """gb: memory for experts. polite: give some of it back while the Mac is short of memory; never more than gb."""
        import core; core.build().core_note()   # from here on the core knows the buffers MLX makes
        self.polite, self.gb = polite, gb; mx.set_cache_limit(150_000_000)   # more spare memory does not make reading quicker
        ix = json.load(open(f"{home}/index.json")); self.model_path = os.path.join(home, ix["model"])
        self.cfg = c = TextConfig(**{**{k: v for k, v in ix["text_config"].items() if v is not None and k in TextConfig.__dataclass_fields__}, "ple_storage": {"manifest": f"{home}/table.json"}})
        self.pool = Pages(home, ix["experts"], gb) if "experts" in ix else Pool(home, Pool.slots(gb)); self.lm = lm = LanguageModel(c)
        for i, l in enumerate(lm.model.layers): l.mlp.switch_mlp = Switch(self.pool, i)
        for l in lm.model.layers: l.attn_hyper_connection.hc_norm.__class__ = l.mlp_hyper_connection.hc_norm.__class__ = Norm
        lm.model.embed_tokens = self.embed = Rows(f"{home}/embed.safetensors"); lm.set_dtype(mx.float16)
        self.dense, self.names, self.offsets, w = one_block(f"{home}/dense.safetensors"); self.eight = finer({k: x.shape for k, x in w})
        nn.quantize(lm, group_size=64, bits=4, class_predicate=lambda p, x: isinstance(x, nn.Linear) and ({"group_size": 64, "bits": 8} if p in self.eight else True)); lm.load_weights(w); lm.eval(); mx.eval(lm.parameters()); self.layers, self.mixer = lm.model.layers, lm.model.hyper_connection_mixer
        self.V = Maths(); self.core = self.tail = None; self.head = one_block(f"{home}/head.safetensors") if os.path.exists(f"{home}/head.safetensors") else None; self.eight |= finer({k: x.shape for k, x in self.head[3]}) if self.head else set(); mx.clear_cache()
    def resize(self, gb):
        """Another size of the pool, also in the middle of an answer: with every expert waited for, the text does not depend on it."""
        if self.core: self.core.rest()
        self.pool.let_go(); self.pool.take(self.pool.slots(gb)); self.pool.fill()
        if self.core: self.core.pool(self.pool)
    short, seen, shrunk, back, wait = None, -9e9, -9e9, -9e9, 60   # since when memory is short; the last look; when the pool last gave way and came back; how long it then stays small
    LONG = (70000, 3.0), (24000, 4.0), (6000, 6.0); talked = -9e9, 0   # from so many tokens on the pool is at most so large; the last long talk and its size
    def fit(self, between=False, tokens=0):
        """macOS calls memory short for some seconds whenever somebody takes much of it, then it has put idle programs aside and is calm again (measure/pressure.py). So the pool gives way only to a shortage that lasts:
        a quarter of it after 12 seconds, two fifths after 4 in a critical moment, again if that was not enough, down to 2 GB. Between two answers, after a minute of calm, it takes its full size again; if that brings the shortage back, the next wait is twice as long.
        A long talk needs memory itself: from about 10 GB in all macOS swaps and reading falls to a third (tests/long_test.py). So between answers the pool makes room for it, once, and has its size back a minute after the last long turn."""
        if not self.polite: return
        have, p, now = self.pool.gb, pressure(), clock(); self.short = None if p < 2 else self.short if self.short is not None and now - self.seen < 5 else now; self.seen = now
        if between and (most := next((g for n, g in self.LONG if tokens > n), 0)): self.talked = now, most
        top = min(self.gb, self.talked[1]) if now - self.talked[0] < 60 else self.gb
        if between and have > top + .1: self.resize(top); return
        if p > 1 and have > 2.1 and now - self.short >= (4 if p > 2 else 12): self.wait = min(3600, self.wait * 2) if now - self.back < 300 else 60; self.shrunk = self.short = now; self.resize(max(2, have * (.6 if p > 2 else .75)))
        elif p < 2 and between and have < top - .1 and now - self.shrunk > self.wait: self.back = now; self.resize(top)
    def fresh(self): return [ArraysCache(size=4 if "ple" in l else 2) if l.is_linear else Memory() for l in self.layers]
    RIDE = 8192   # tokens that the model rides past at once: a whole long text would lie in memory twice, 16 KB a token
    def read(self, ids, state, tick=None):
        """The text goes through the model; returns the last hidden row. The cuts fall where the pieces of a whole text have theirs, so the numbers are the same to the bit."""
        T = len(ids); cuts = [*range(0, max(1, T - WIDE), self.RIDE), T]
        for a, b in zip(cuts, cuts[1:]): out = self.ride(ids[a:b], state, tick and (lambda i, h: tick((a * LAYERS + (b - a) * (i + 1)) / T - 1, h)))
        return out
    def ride(self, ids, state, tick=None):
        ids = np.asarray(ids, np.int64)[None]; T = ids.shape[1]; pool = self.pool; belt = T > SMALL
        h = mx.tile(self.embed(ids), (1, 1, self.cfg.hc_count)); ids = mx.array(ids)
        for l in self.layers: l.mlp.switch_mlp._seen = None
        if belt: pool.start()
        for i, (l, c) in enumerate(zip(self.layers, state)):
            sw = l.mlp.switch_mlp; l.is_linear or c.room(T); keeps = lambda: c.state if l.is_linear else c.arrays + [c.rest] * (c.rest is not None)
            if belt: pool.go_on(i); sw._seen = []
            out = []
            for a in range(0, T, STEP):   # the first half of the layer: recurrence or attention
                x = h[:, a:a + STEP]; x = first(l, x, ids[:, a:a + STEP], "causal" if x.shape[1] > 1 and not l.is_linear else None, c); out.append(x)
                if T > STEP: mx.async_eval(x, keeps()); mx.eval(out[-1 - AHEAD:-AHEAD])   # the GPU always has the next piece, the memory holds few
            h = out[0] if len(out) == 1 else mx.concatenate(out, axis=1); out = []
            for a in range(0, T, WIDE): sw._last = a + WIDE >= T; x = second(l, h[:, a:a + WIDE]); mx.eval(x, keeps(), (sw._seen or [])[-1:]); out.append(x)   # the second: experts, cheaper in wide pieces
            h = out[0] if len(out) == 1 else mx.concatenate(out, axis=1); del out, x
            if belt:
                s = np.concatenate([np.array(q).reshape(-1, 8) for q in sw._seen]); sw._seen = None; pool.now += 1; pool.keep(i, s)
            if tick: tick(i, h)
        if T == 0: raise ValueError("nothing to read")
        if belt: pool.stop()
        if self.head: self.tail = ids[0, -TAIL:].tolist(), np.array(h[0, -TAIL:].astype(mx.float16).view(mx.uint16))   # what the look-ahead head will see of the text
        out = self.mixer(h[:, -1:]); mx.eval(out); del h; mx.clear_cache(); return out
    def close(self):
        if self.core: self.core.close(); self.core = None
        for f in self.pool.fd: os.close(f)
    def step(self, ids, state):
        """One pass over 1 to 8 tokens by MLX: the judge of the Metal core (core.py), which does the same several times faster."""
        V, pool = self.V, self.pool; a = np.asarray(ids, np.int64)[None]; h = mx.tile(self.embed(a), (1, 1, self.cfg.hc_count)); a = mx.array(a)
        for i, (l, c) in enumerate(zip(self.layers, state)):
            x, h, w, idx, s, shared = V.front(l, h, a, c)
            if pool.paged: h = V._inject((pool.say(i, x.astype(mx.float16), idx, pool.need(i, np.array(idx))) * s[..., None]).sum(axis=-2) + shared, h, w); continue
            h = V.back(pool.all, x, h, w, mx.array(pool.need(i, np.array(idx))), s, shared)
        return V._hyper_connection(self.mixer, h)
    def logits(self, hidden): return self.V._linear(self.lm.lm_head, hidden)[0].astype(mx.float32)
    def write(self, ids, state, length, limit=512, stop=(), past=(), block=8, pace=0, seed=None, shy=None, turn=None, **how):
        """Yields tokens. ids: the last 1 to 8 tokens of the text, not read yet; state: what read() made of the `length` tokens before them, past: those tokens.
        At the end the state holds self.length tokens: everything but the last token yielded.
        block: at most so many tokens a pass, 1: no proposals; pace: not more tokens a second than this, for a cool Mac; how: temperature, top_p, top_k, min_p.
        shy: talk.Letters, what is added to the logit of a token because of the one before it (foreign letters in the middle of a sentence or a word).
        turn: (token, how): once this token is written, the next ones are chosen that other way."""
        core = self.core = self.core or core_of(self); core.begin(state, length, min(limit, 4096) + 16); core.l.core_ahead(core.c, self.ahead if self.ahead is not None else 0 if 0 < pace <= 20 else 1); dice = Dice(seed); place = length + len(ids); rule = shy.knowing([*past, *ids]) if shy else lambda last: None; see = lambda z, last, words=slice(None): real(z) if (more := rule(last)) is None else real(z) + more[words]; draw = (lambda z, last, at, words: pick(see(z, last, words), dice, at, words=words, **how)) if how.get("temperature") else None; past = list(past); echo = Echo([*past, *ids]); self.passes, self.took, keep = 0, [], 0
        head = core.head and block > 1
        if head: t, h = self.tail if self.tail and self.tail[0] == past[-len(self.tail[0]):] else ([], np.zeros((1, 8192), np.uint16)); core.past_of_head(h, [*t[1:], ids[0]] if t else [])
        try:
            z = core.step(ids, 0); keep = len(ids); b = pick(see(z[-1], ids[-1]), dice, place, **how); how.update(turn[1] if turn and b == turn[0] else {}); place += 1; echo.add([b]); new = [*ids[1:], b]; done = 1; t = time.monotonic(); yield b
            while b not in stop and done < limit:
                most = min(block, limit - done) - 1; prop = echo.say(most)
                if head: mine, p = core.guess(new, 0 if len(prop) > self.trust else min(most, self.dare), self.sure, draw, place); prop = prop if len(prop) > self.trust or prop and prop[:len(mine)] == mine else mine
                z = core.step([b, *prop], keep); new = []
                for j in range(len(prop) + 1):
                    b = pick(see(z[j], b), dice, place, **how); how.update(turn[1] if turn and b == turn[0] else {}); place += 1; new.append(b)
                    if b in stop or j == len(prop) or b != prop[j]: break
                keep = len(new); self.passes += 1; self.took.append((len(prop) + 1, keep)); done += keep; echo.add(new, len(prop))
                if pace: t = max(t + keep / pace, time.monotonic() - .5); time.sleep(max(0, t - time.monotonic()))
                if self.passes % 32 == 0: self.fit()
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

def real(a): return a.view(np.float16).astype(np.float32)
class Dice:
    """One throw for every place in the text, known before the token is: the look-ahead head and the model use the same one, so a guess comes true far more often, and the answers keep exactly the model's distribution.
    Gumbel's trick: the token with the largest log p + noise is drawn with probability p; the noise is a hash of the place and the token."""
    def __init__(self, seed=None): self.key = np.random.SeedSequence(seed).generate_state(1, np.uint64)[0]
    def noise(self, place, tokens):
        with np.errstate(over="ignore"):
            x = np.asarray(tokens, np.uint64) * np.uint64(0x9E3779B97F4A7C15) + (self.key ^ np.uint64(place) * np.uint64(0xD1342543DE82EF95))
            for shift, by in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)): x = (x ^ x >> np.uint64(shift)) * np.uint64(by)
            x ^= x >> np.uint64(31)
        return -np.log(-np.log(((x >> np.uint64(11)).astype(np.float64) + .5) * 2.0 ** -53))
def allowed(z, temperature, top_p=1.0, top_k=0, min_p=0.0):
    """The tokens that may be drawn and their chances, the likeliest first; of equals the one with the lower number."""
    m = z.max(); low = m - np.float32(20 * temperature)
    if top_k and z.size > 64 * top_k: low = max(low, np.nextafter(np.partition(z[::16], -top_k)[-top_k], np.float32(-np.inf)))   # the k-th best of every 16th token is never above the k-th best of all: some hundreds are left to sort, not all
    c = np.flatnonzero(z > low); c = c[np.argsort(-z[c], kind="stable")][:top_k or None]; p = np.exp((z[c] - m).astype(np.float64) / temperature); p /= p.sum(); n = max(1, int((np.cumsum(p) - p < top_p).sum())); n = min(n, max(1, int((p >= min_p * p[0]).sum()))); return c[:n], p[:n] / p[:n].sum()
def pick(z, dice, place, temperature=0.0, words=None, **how):
    """words: the tokens that z speaks of, all of them by default."""
    if not temperature: return int(z.argmax())
    c, p = allowed(z, temperature, **how); c = c if words is None else words[c]; return int(c[np.argmax(np.log(p) + dice.noise(place, c))])
def core_of(engine):
    from core import Core
    return Core(engine)

if __name__ == "__main__":
    t = time.time(); {"pack": pack, "head": pack_head, "fine": pack_fine}[sys.argv[1]](*sys.argv[2:]); print(f"packed in {time.time() - t:.0f} s")
