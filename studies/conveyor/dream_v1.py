"""Dream engine, first piece: a big model reads a document while only two of its layers are in memory.

  dream.py pack MODEL OUT                 MLX build of Qwen4-35B-A3B, 4 bits -> one file per layer and a row file of the n-gram table
  dream.py read OUT DOC STATE [TOKENS]    read the document once and save the state
  dream.py ask  OUT STATE QUESTIONS.json  answer all questions at once from the saved state; each is asked without the document too

Reading: the whole document goes through layer 1, the layer is dropped, layer 2 comes from the SSD, and so on.
Writing here is the slow way (the model rides past for every token), enough to check answers. The layers' maths is mlx-vlm's.
"""
import concurrent.futures as cf, fcntl, glob, json, mmap, os, struct, sys, time
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp import ple_storage
from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpDecoderLayer, Qwen4ExpGatedResidual
from mlx_vlm.models.qwen4_moe.config import TextConfig

PAGE, PIECE, STEP, ROOT = 16384, 4 << 20, 2048, "language_model."
KIND = {"U32": ("uint32", np.uint32), "BF16": ("bfloat16", np.uint16), "I64": ("int64", np.int64)}

def tensors(model):
    out = {}
    for f in sorted(glob.glob(f"{model}/model-*.safetensors")):
        with open(f, "rb") as h: n = struct.unpack("<Q", h.read(8))[0]; head = json.loads(h.read(n))
        for k, v in head.items():
            if k != "__metadata__": out[k] = (f, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
    return out

def pack(model, out):
    os.makedirs(out, exist_ok=True); T = tensors(model); cfg = json.load(open(f"{model}/config.json"))["text_config"]; made = {}
    def one(name, prefix, skip=()):
        at, lay = 0, []; tmp = f"{out}/{name}.part"
        with open(tmp, "wb") as o:
            for k, (f, pos, nb, t, shape) in sorted(T.items()):
                if not k.startswith(prefix) or any(s in k for s in skip): continue
                o.seek(at)
                with open(f, "rb") as h: h.seek(pos); o.write(h.read(nb))
                lay.append((k[len(prefix):], KIND[t][0], shape, at, nb)); at += -(-nb // PAGE) * PAGE
            o.truncate(at)
        os.rename(tmp, f"{out}/{name}.bin"); made[name] = lay
    with cf.ThreadPoolExecutor(4) as ex:
        jobs = [ex.submit(one, f"{i:02d}", f"{ROOT}model.layers.{i}.", ("ple_embedding",)) for i in range(cfg["num_hidden_layers"])]
        jobs += [ex.submit(one, n, ROOT + p) for n, p in (("embed", "model.embed_tokens."), ("mixer", "model.hyper_connection_mixer."), ("head", "lm_head."))]
        if not os.path.exists(f"{out}/table.json"): jobs.append(ex.submit(ple_storage.materialize_interleaved_ple_store, model, f"{out}/table.json", data_file="table.rows"))
        for j in jobs: j.result()
    json.dump(dict(model=os.path.abspath(model), text_config=cfg, tensors=made), open(f"{out}/index.json", "w"))

class Table(ple_storage.QuantizedMMapNGramEmbedding):
    """The n-gram table stays on the SSD; the rows of the whole document are fetched at once by many threads."""
    pool = cf.ThreadPoolExecutor(32)
    def __init__(self, path, **kw): super().__init__(path, **kw); self._interleaved._mmap.madvise(mmap.MADV_RANDOM)
    def _read_rows(self, ids):
        ids = np.asarray(ids, np.int64); raw = np.concatenate(list(self.pool.map(lambda p: self._interleaved[p], np.array_split(ids, min(256, max(1, len(ids) // 16))))))
        w = self._packed_bytes; return raw[:, :w].copy().view(np.uint32), raw[:, w:w + 4].copy().view(np.uint16), raw[:, w + 4:w + 8].copy().view(np.uint16)
ple_storage.QuantizedMMapNGramEmbedding = Table

def quantized(m):
    m.set_dtype(mx.bfloat16)
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, x: isinstance(x, nn.Linear) and p.endswith(("mlp.gate", "shared_expert_gate")) and {"group_size": 64, "bits": 8}
                or hasattr(x, "to_quantized") and "ngram_embedding" not in p)
    return m

class Engine:
    def __init__(self, d):
        self.d = d; ix = json.load(open(f"{d}/index.json")); self.model, self.lay = ix["model"], ix["tensors"]
        c = {k: v for k, v in ix["text_config"].items() if v is not None and k in TextConfig.__dataclass_fields__}
        self.cfg = c = TextConfig(**{**c, "ple_storage": {"manifest": f"{d}/table.json"}}); self.n = c.num_hidden_layers
        kinds = {}; self.shells = []
        for i in range(self.n):   # layers of one kind share the module, only the numbers in it change
            k = (c.layer_types[i], i + 1 in c.ple_layer_ids); kinds.setdefault(k, None) or kinds.__setitem__(k, quantized(Qwen4ExpDecoderLayer(c, i))); self.shells.append(kinds[k])
        self.size = [max(a + nb for *_, a, nb in self.lay[f"{i:02d}"]) for i in range(self.n)]
        self.pool, self.one = cf.ThreadPoolExecutor(6), cf.ThreadPoolExecutor(1)
        self.buf = [mx.zeros(max(self.size) + PAGE, mx.uint8) for _ in range(2)]; mx.eval(self.buf); self.view = [memoryview(np.array(b, copy=False)) for b in self.buf]
        self.mixer = quantized(Qwen4ExpGatedResidual(c, use_combine=False)); self.mixer.update(self.load("mixer")); self.head = None; self.wait = self.io = 0.0
    def load(self, name):
        raw = np.fromfile(f"{self.d}/{name}.bin", np.uint8); a = mx.array(raw)
        return tree_unflatten([(n, a[at:at + nb].view(getattr(mx, t)).reshape(s)) for n, t, s, at, nb in self.lay[name]])
    def fill(self, slot, i):
        t = time.time(); f = os.open(f"{self.d}/{i:02d}.bin", os.O_RDONLY); fcntl.fcntl(f, fcntl.F_NOCACHE, 1); end = -(-self.size[i] // PAGE) * PAGE; mv = self.view[slot]
        def part(a):
            want = min(a + PIECE, end) - a
            if os.preadv(f, [mv[a:a + want]], a) != want: raise OSError(f"layer {i}: short read at {a}")
        list(self.pool.map(part, range(0, end, PIECE))); os.close(f); self.io += time.time() - t
    def embed(self, ids):
        w, s, b = [np.memmap(f"{self.d}/embed.bin", KIND2[t], "r", at, tuple(sh)) for want in ("weight", "scales", "biases") for n, t, sh, at, nb in self.lay["embed"] if n == want]
        x = mx.dequantize(mx.array(w[ids]), mx.array(s[ids]).view(mx.bfloat16), mx.array(b[ids]).view(mx.bfloat16), group_size=64, bits=4)
        return mx.tile(x[None], (1, 1, self.cfg.hc_count))
    def fresh(self): return [ArraysCache(size=4 if i + 1 in self.cfg.ple_layer_ids else 2) if self.shells[i].is_linear else QSAKVCache() for i in range(self.n)]
    def ride(self, streams):
        """Every stream is (token ids, its state). The model rides past once, all of them move on. Returns the last hidden row of each."""
        ids = [np.asarray(t, np.int64) for t, _ in streams]; hs = [self.embed(t) for t in ids]; ids = [mx.array(t)[None] for t in ids]
        nxt = self.one.submit(self.fill, 0, 0)
        for i in range(self.n):
            t = time.time(); nxt.result(); self.wait += time.time() - t; slot = i % 2
            if i + 1 < self.n: nxt = self.one.submit(self.fill, 1 - slot, i + 1)
            m, b = self.shells[i], self.buf[slot]
            m.update(tree_unflatten([(n, b[at:at + nb].view(getattr(mx, t)).reshape(s)) for n, t, s, at, nb in self.lay[f"{i:02d}"]]))
            for j, (_, state) in enumerate(streams):
                out, h = [], hs[j]
                for a in range(0, h.shape[1], STEP):
                    x = m(h[:, a:a + STEP], ids[j][:, a:a + STEP], "causal" if not m.is_linear and h[:, a:a + STEP].shape[1] > 1 else None, state[i], None)
                    mx.eval(x, state[i].state); out.append(x)
                hs[j] = out[0] if len(out) == 1 else mx.concatenate(out, axis=1); mx.eval(hs[j])
        return [self.mixer(h[:, -1:]) for h in hs]
    def next(self, hidden):
        if self.head is None: self.head = self.load("head")
        out = []
        for h in hidden:
            z = mx.quantized_matmul(h, self.head["weight"], self.head["scales"], self.head["biases"], transpose=True, group_size=64, bits=4)[0, -1].astype(mx.float32)
            if mx.any(mx.isnan(z)).item(): raise ArithmeticError("NaN in the output")
            out.append(int(mx.argmax(z).item()))
        return out
KIND2 = {"uint32": np.uint32, "bfloat16": np.uint16}

def save(path, state, note):
    flat, plain = {}, {}
    for i, c in enumerate(state):
        for j, a in enumerate(c.state): (flat if isinstance(a, mx.array) else plain)[f"{i}.{j}"] = a
    mx.save_safetensors(path, flat, {"plain": json.dumps(plain), "note": json.dumps(note)})
def restore(eng, path):
    flat, meta = mx.load(path, return_metadata=True); plain = json.loads(meta["plain"]); state = eng.fresh()
    for i, c in enumerate(state):
        n = len(c.state); c.state = [flat.get(f"{i}.{j}", plain.get(f"{i}.{j}")) for j in range(n)]
    mx.eval(list(flat.values())); return state, json.loads(meta["note"])
def fork(eng, state):
    new = eng.fresh()
    for a, b in zip(new, state): a.state = list(b.state)
    return new
def words(eng):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(eng.model); mark = "\u2402"
    text = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok, *text.split(mark)

if __name__ == "__main__":
    mx.set_cache_limit(256 << 20); cmd, a = sys.argv[1], sys.argv[2:]; t0 = time.time()
    if cmd == "pack": pack(*a); print(f"packed in {time.time() - t0:.0f} s")
    if cmd == "read":
        e = Engine(a[0]); tok, before, _ = words(e); enc = lambda s: tok.encode(s, add_special_tokens=False)
        doc = enc(open(a[1], encoding="utf-8").read())[:int(a[3]) if len(a) > 3 else None]; ids = enc(before) + doc; state = e.fresh(); mx.reset_peak_memory()
        t = time.time(); mx.eval(e.ride([(ids, state)])); s = time.time() - t; save(a[2], state, {"tokens": len(ids)})
        print(f"read {len(ids)} tokens in {s:.1f} s = {len(ids) / s:.0f} tok/s, waited for the SSD {e.wait:.1f} s, MLX peak {mx.get_peak_memory() / 1e9:.2f} GB, state {os.path.getsize(a[2]) / 1e6:.0f} MB")
    if cmd == "ask":
        e = Engine(a[0]); tok, before, after = words(e); enc = lambda s: tok.encode(s, add_special_tokens=False); q = json.load(open(a[2]))
        t = time.time(); state, note = restore(e, a[1]); print(f"state of {note['tokens']} tokens is back in {time.time() - t:.2f} s")
        tail = lambda x: "\n\n" + x["question"] + " Ответь только самим значением, без пояснений. Если не знаешь, ответь «не знаю»." + after
        S = [[enc(tail(x)), fork(e, state), [], x, True] for x in q] + [[enc(before + tail(x).lstrip()), e.fresh(), [], x, False] for x in q]
        t = time.time(); stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}; live = S; rides = 0
        while live and rides < 16:
            got = e.next(e.ride([(s[0], s[1]) for s in live])); rides += 1
            for s, g in zip(live, got): s[2].append(g); s[0] = [g]
            live = [s for s in live if s[2][-1] not in stop]
        print(f"{rides} rides in {time.time() - t:.1f} s for {len(S)} answers, MLX peak {mx.get_peak_memory() / 1e9:.2f} GB")
        for s in S: print("with the document" if s[4] else "without         ", "|", s[3]["question"], "|", tok.decode([x for x in s[2] if x not in stop]).strip(), "| right:", s[3]["answer"])
