"""One conversation partner on top of the engine: chat template, saved states (nothing is read twice), thoughts, answers and tool calls apart.
Texts whose state is worth keeping lie in ~/.cache/carry-on/states: token numbers and numbers of the model, on this Mac only."""
import copy, hashlib, json, os, re, time
import mlx.core as mx, numpy as np
from mlx_lm.tool_parsers import qwen3_coder
from mlx_vlm.models.cache import ArraysCache
from transformers import AutoTokenizer
import carry

STATES = os.path.expanduser(os.environ.get("STATES", "~/.cache/carry-on/states-half"))

class Saved:
    """The model's state after a text, so that the text need not be read again. What attention keeps only grows as a talk goes on: a shorter text leans on the longer one's
    memory, so that a bookmark in a long talk costs 65 MB and not a gigabyte."""
    def __init__(self, ids, state):
        self.ids, self.state = list(ids), copied(state); size = lambda recurrent: sum(x.nbytes for c in self.state if isinstance(c, ArraysCache) == recurrent for x in (c.cache if recurrent else c.state) if isinstance(x, mx.array)); self.own, self.shared = size(True), [size(False)]
    def starts(self, other): return len(self.ids) < len(other.ids) and other.ids[:len(self.ids)] == self.ids
    def lean(self, other):
        n = len(self.ids)
        for a, b in zip(self.state, other.state):
            if not isinstance(a, ArraysCache): k, v, ik, pos, bk, ratio = b.state; a.state = (k[..., :n, :], v[..., :n, :], ik[..., :n, :], pos[..., :n], bk if bk is None else bk[..., :n // 4, :], ratio); mx.eval([x for x in a.state if isinstance(x, mx.array)])
        self.shared = other.shared
def copied(state):   # other array objects over the same memory: MLX copies on write
    out = []
    for c in state:
        d = copy.copy(c); f = lambda x: x[...] if isinstance(x, mx.array) else x
        if isinstance(d, ArraysCache): d.cache = [f(x) for x in c.cache]
        else: d.__dict__.update({k: f(v) for k, v in c.__dict__.items()})
        out.append(d)
    return out

class Talk:
    ROOM, DISK, LONG = 7e8, 6e9, 1500   # bytes for states in memory, beside the newest, and on the disk; shorter texts are not worth a file
    def __init__(self, gb=4.0, save=True, pace=0, quick=False, foreign=False, home=carry.HOME):
        self.e = e = carry.Engine(home, gb, polite=True); e.home = e.QUICK if quick else e.home; self.pace = pace; self.tok = t = AutoTokenizer.from_pretrained(e.model_path); self.save, self.kept = save, []; i = t.convert_tokens_to_ids
        self.stop = {i("<|im_end|>"), i("<|endoftext|>")}; self.start, self.think, self.unthink, self.tool, self.untool = (i(x) for x in ("<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>")); os.makedirs(STATES, exist_ok=True)
        try: self.how = {k: v for k, v in json.load(open(f"{e.model_path}/generation_config.json")).items() if k in ("temperature", "top_p", "top_k")}
        except OSError: self.how = dict(temperature=1.0, top_p=.95, top_k=20)
        self.shy = None if foreign else self.held_back(-4.0)
    def held_back(self, by):
        """Qwen4 drops Chinese and Korean words into Russian sentences, in every engine and with full weights too (tests/cjk_test.py). Its tokens with such letters get `by` added when the token before has none:
        a slip was at most about as likely as the right word, where Chinese is asked for it leads by far more."""
        bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; byte = {chr(b): b for b in bs} | {chr(256 + k): b for k, b in enumerate(x for x in range(256) if x not in bs)}; a = np.zeros(self.e.cfg.vocab_size, np.float32)   # the letters that stand for bytes in the vocabulary
        for t, i in self.tok.get_vocab().items():
            if i < a.size and any(0xE3 <= byte.get(c, 0) <= 0xED for c in t): a[i] = by   # first bytes of U+3000 to U+DFFF
        return a
    def shy_for(self, messages):
        """Nothing is held back when the user writes with such letters or speaks of these languages."""
        said = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), ""); return None if re.search("[\u3040-\ud7af]|\\bкита[йяе]|япон|\\bкоре[йяею]|иерогл|chinese|china|japan|korea|mandarin|hanzi|kanji", said, re.I) else self.shy
    def close(self): self.kept = []; self.e.close()
    # ---- saved states
    def remember(self, ids, state, disk=False):
        new = Saved(ids, state); self.kept = [k for k in self.kept if k.ids != new.ids]
        for k in self.kept:
            if k.starts(new): k.lean(new)
        self.kept.append(new); self.thin()
        if disk and self.save and len(ids) >= max(self.LONG, 2 * self.on_disk(new.ids)[0]):   # a growing talk is written again only when it has doubled
            a = np.array(ids, np.int32); path = f"{STATES}/{hashlib.sha256(a.tobytes()).hexdigest()[:24]}"
            if not os.path.exists(path + ".safetensors"):
                T, ratio = {}, {}
                for i, c in enumerate(state):
                    for j, x in enumerate(c.cache if isinstance(c, ArraysCache) else c.state):
                        if isinstance(x, mx.array): T[f"{i}.{j}"] = mx.contiguous(x)
                        elif x is not None: ratio[f"{i}.{j}"] = x
                mx.save_safetensors(path + ".part.safetensors", T, {"plain": json.dumps(ratio), "model": self.e.model_path}); a.tofile(path + ".ids"); os.rename(path + ".part.safetensors", path + ".safetensors"); self.tidy()
    def thin(self):   # the newest always stays
        while len(self.kept) > 1 and sum(k.own for k in self.kept) + sum(x[0] for x in {id(k.shared): k.shared for k in self.kept if k.shared is not self.kept[-1].shared}.values()) > self.ROOM: self.kept.pop(0)
    def on_disk(self, ids, less=0):
        """The longest text with a file that this one starts with: its length and the file."""
        a = np.array(ids, np.int32); n, path = 0, None
        for f in os.listdir(STATES):
            if f.endswith(".ids") and n < (m := os.path.getsize(f"{STATES}/{f}") // 4) <= len(a) - less and os.path.exists(p := f"{STATES}/{f[:-4]}.safetensors") and np.array_equal(np.fromfile(f"{STATES}/{f}", np.int32), a[:m]): n, path = m, p
        return n, path
    def tidy(self):
        f = sorted((os.path.getmtime(p), os.path.getsize(p), p) for p in (f"{STATES}/{x}" for x in os.listdir(STATES)) if p.endswith(".safetensors")); total = sum(x[1] for x in f)
        for _, n, p in f[:-1]:
            if total <= self.DISK: break
            os.remove(p); os.path.exists(q := p.replace(".safetensors", ".ids")) and os.remove(q); total -= n
    def recall(self, ids):
        """The longest text already read that this one starts with."""
        best = max((k for k in self.kept if len(k.ids) < len(ids) and k.ids == ids[:len(k.ids)]), key=lambda k: len(k.ids), default=None); n, path = self.on_disk(ids, 1)
        if best and len(best.ids) >= n: path = None
        if path:
            T, meta = mx.load(path, return_metadata=True)
            if meta.get("model") == self.e.model_path:
                plain = json.loads(meta["plain"]); state = self.e.fresh(); os.utime(path)
                for i, c in enumerate(state):
                    v = [T.get(f"{i}.{j}", plain.get(f"{i}.{j}")) for j in range(len(c.cache) if isinstance(c, ArraysCache) else 6)]
                    if isinstance(c, ArraysCache): c.cache = v
                    else: c.state = tuple(v)
                T.pop("seen", None); mx.eval(list(T.values())); best = Saved(ids[:n], state); self.kept.append(best); self.thin()
        return (list(best.ids), copied(best.state)) if best else ([], self.e.fresh())
    def parts(self, ids, a, cut):
        """Where to stop reading and save: before the last message, and where a long text read earlier went another way."""
        at = [i for i, x in enumerate(ids[:cut]) if x == self.start]; stops = {at[-1]} if at else set(); x = np.array(ids[:cut], np.int32); old = [np.array(k.ids, np.int32) for k in self.kept] + [np.fromfile(f"{STATES}/{f}", np.int32) for f in os.listdir(STATES) if f.endswith(".ids")]
        for o in old: n = min(len(o), len(x)); d = np.flatnonzero(o[:n] != x[:n]); stops.add(int(d[0]) if d.size else n)
        good = [a]
        for s in sorted(stops):
            if s - good[-1] >= self.LONG and s < cut: good.append(s)
        return [(p, q) for p, q in zip(good, good[1:] + [cut]) if q > p]
    # ---- an answer
    def prompt(self, messages, tools=None, effort="high"):
        ms = []
        for m in messages:
            m = {k: v for k, v in m.items() if v is not None}
            if isinstance(m.get("content"), list): m["content"] = "".join(p.get("text", "") for p in m["content"] if p.get("type") in ("text", "input_text"))
            m.setdefault("content", "")
            if m.get("tool_calls"): m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(a or "{}") if isinstance(a := c["function"].get("arguments"), str) else a or {}}} for c in m["tool_calls"]]
            ms.append(m)
        return self.tok.encode(self.tok.apply_chat_template(ms, tools=tools or None, tokenize=False, add_generation_prompt=True, reasoning_effort=effort), add_special_tokens=False)
    def answer(self, ids, limit=4096, tools=None, tick=None, block=8, seed=None, shy=None, **how):
        """Yields (kind, text): "think", "text", "tool" (a dict), last "end" with the figures. how: temperature, top_p, top_k, min_p; the model's own values by default."""
        e = self.e; t0 = time.time(); cut = max(len(ids) - 8, len(ids) - 1 - ids[::-1].index(self.start) if self.start in ids else 0) if len(ids) > 8 else 1; cut = max(1, min(cut, len(ids) - 1)); had, state = self.recall(ids[:cut + 1]); e.fit(True, len(ids))
        for a, b in self.parts(ids, len(had), cut):   # what other questions may share is read and saved on its own
            e.read(ids[a:b], state, (lambda i, h: tick((a + (b - a) * (i + 1) / carry.LAYERS) / cut)) if tick else None); self.remember(ids[:b], state, disk=b - a >= self.LONG)
        t1 = time.time(); out = []; kind = "think" if ids[-1] == self.think else "text"; say = Speaker(self.tok); reason = "length"; call = []; first = None
        for b in e.write(ids[cut:], state, cut, limit, self.stop, ids[:cut], block, self.pace, seed, shy, **{**self.how, **how}):
            first = first or time.time(); out.append(b)
            if b in self.stop: reason = "stop"; break
            if kind == "tool":
                if b == self.untool:
                    try: c = qwen3_coder.parse_tool_call(self.tok.decode(call), tools); yield "tool", c
                    except (ValueError, KeyError): yield "text", self.tok.decode([self.tool, *call, b])
                    kind = "text"; call = []
                else: call.append(b)
                continue
            if b in (self.think, self.unthink, self.tool):
                if s := say.rest(): yield kind, s
                kind = {self.think: "think", self.unthink: "text", self.tool: "tool"}[b]; continue
            if s := say(b): yield kind, s
        if s := say.rest(): yield kind if kind != "tool" else "text", s
        if self.untool in out and reason == "stop": reason = "tool"
        full = (ids + out)[:e.length]; self.remember(full, state)
        w = time.time() - (first or t1); yield "end", dict(reason=reason, prompt=len(ids), known=len(had), written=len(out), read_s=round(t1 - t0, 2), first_s=round((first or t1) - t0, 2), per_s=round((len(out) - 1) / w, 1) if w > 0 and len(out) > 1 else None, a_pass=round((len(out) - 1) / max(1, e.passes), 2))

class Speaker:
    """Tokens to text, a letter at a time whole."""
    def __init__(self, tok): self.tok, self.ids, self.said = tok, [], 0
    def __call__(self, b):
        self.ids.append(b); s = self.tok.decode(self.ids)
        if s.endswith("\ufffd"): return ""
        out = s[self.said:]; self.said = len(s)
        if s.endswith("\n") or len(self.ids) > 200: self.ids, self.said = [], 0
        return out
    def rest(self): s = self.tok.decode(self.ids)[self.said:]; self.ids, self.said = [], 0; return s
