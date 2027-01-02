"""One conversation partner on top of the engine: chat template, saved states (nothing is read twice), thoughts, answers and tool calls apart.
Texts whose state is worth keeping lie in ~/.cache/carry-on/states: token numbers and numbers of the model, on this Mac only."""
import copy, hashlib, json, os, re, sys, time
import mlx.core as mx, numpy as np
from mlx_lm.tool_parsers import qwen3_coder
from mlx_vlm.models.cache import ArraysCache
from transformers import AutoTokenizer
import carry

STATES = os.path.expanduser(os.environ.get("STATES", "~/.cache/carry-on/states-" + carry.HOME.rsplit("-", 1)[-1]))

class Saved:
    """The model's state after a text, so that the text need not be read again. What attention keeps only grows as a talk goes on: a shorter text leans on the longer one's
    memory (carry.Memory), so that a bookmark in a long talk costs 65 MB and not a gigabyte."""
    def __init__(self, ids, state): self.ids, self.state = list(ids), copied(state); self.own = sum(x.nbytes for c in self.state if isinstance(c, ArraysCache) for x in c.cache if isinstance(x, mx.array))
    memory = property(lambda s: s.state[3].place)   # the same object: the same memory, in all layers
    shared = property(lambda s: sum(x.nbytes for c in s.state[3::4] for x in c.arrays))
    def starts(self, other): return len(self.ids) < len(other.ids) and other.ids[:len(self.ids)] == self.ids
    def lean(self, other):
        for a, b in zip(self.state[3::4], other.state[3::4]): a.place = b.place
def write(path, arrays, meta):
    """A safetensors file straight from where the numbers lie: mx.save_safetensors first makes a second copy of all of them."""
    kind = {mx.float16: "F16", mx.float32: "F32", mx.int32: "I32", mx.int64: "I64"}; head, at = {"__metadata__": meta}, 0
    for k, x in arrays.items(): head[k] = {"dtype": kind[x.dtype], "shape": x.shape, "data_offsets": [at, at + x.nbytes]}; at += x.nbytes
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h)
        for x in arrays.values():
            a = np.array(x.view(mx.uint16) if x.dtype == mx.float16 else x, copy=False)
            for i in np.ndindex(a.shape[:-2]): f.write(np.ascontiguousarray(a[i]))
def copied(state):   # other objects over the same memory: what is recurrent MLX copies on write, for the rest see carry.Memory
    out = [copy.copy(c) for c in state]
    for d in out:
        if isinstance(d, ArraysCache): d.cache = [x[...] if isinstance(x, mx.array) else x for x in d.cache]
    return out

class Letters:
    """What is added to the logit of a token because of the one before it. Qwen4 drops Chinese and Korean words into Russian sentences, in every engine and with full weights too (tests/cjk_test.py), and goes on in Latin letters in the middle of a Russian word: «тапетумLucidum», «клетокcalled» (studies/slips_open.py).
    `by` goes to tokens with Chinese or Korean letters when the one before has none, and with `whole` to tokens that begin with a Latin letter when the one before ends with two Russian ones: a slip was at most about as likely as the right word, what is meant leads by far more.
    Left alone: «[а-яa-z]», where the letters stand one by one, and pairs that stand in the talk already, as in the name of a file."""
    def __init__(self, vocab, size, by, whole=True):
        bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; sign = {b: chr(b) for b in bs} | {b: chr(256 + k) for k, b in enumerate(x for x in range(256) if x not in bs)}; some = lambda a, b: "[" + "".join(re.escape(sign[x]) for x in range(a, b + 1)) + "]"   # the letters that stand for bytes in the vocabulary
        east, russian = re.compile(some(0xE3, 0xED)).search, re.compile(f"(?:{some(0xD0, 0xD4)}{some(0x80, 0xBF)}){{2}}$").search   # first bytes of U+3000 to U+DFFF; two letters of U+0400 to U+052F
        self.east, self.latin, self.ends = np.zeros(size, np.float32), np.zeros(size, bool), np.zeros(size, bool)
        for t, i in vocab.items():
            if i < size: self.east[i] = by if east(t) else 0; self.latin[i] = t[0].isascii() and t[0].isalpha(); self.ends[i] = bool(russian(t))
        self.after = np.where(self.latin, np.float32(by), self.east) if whole else self.east
    def knowing(self, ids):
        """The rule for a text that begins with ids: last token -> what is added to each token, or None."""
        x = np.asarray(ids, np.int64); free = {}
        for k in np.flatnonzero(self.ends[x[:-1]] & self.latin[x[1:]]): free.setdefault(int(x[k]), []).append(int(x[k + 1]))
        def rule(last):
            if self.east[last]: return None
            if not self.ends[last]: return self.east
            if last not in free: return self.after
            a = self.after.copy(); a[free[last]] = 0; return a
        return rule
class Talk:
    CALM = dict(temperature=.7, top_p=.8, top_k=20)   # what the makers of Qwen4 advise for an answer without thoughts; generation_config.json holds only their values for thinking
    ROOM, DISK, LONG, LITTLE = 4e8, 6e9, 1500, 4096   # bytes for states in memory, beside the newest, and on the disk; shorter texts are not worth a file; so many tokens are soon read again
    def __init__(self, gb=4.0, save=True, pace=0, quick=False, foreign=False, whole=True, home=carry.HOME):
        self.e = e = carry.Engine(home, gb, polite=True); e.home = e.QUICK if quick else e.home; self.pace = pace; self.tok = t = AutoTokenizer.from_pretrained(e.model_path); self.save, self.kept = save, []; i = t.convert_tokens_to_ids
        self.stop = {i("<|im_end|>"), i("<|endoftext|>")}; self.start, self.think, self.unthink, self.tool, self.untool = (i(x) for x in ("<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>")); os.makedirs(STATES, exist_ok=True)
        try: self.how = {k: v for k, v in json.load(open(f"{e.model_path}/generation_config.json")).items() if k in ("temperature", "top_p", "top_k")}
        except OSError: self.how = dict(temperature=1.0, top_p=.95, top_k=20)
        self.shy = None if foreign else Letters(self.tok.get_vocab(), e.cfg.vocab_size, -4.0, whole)
    def shy_for(self, messages):
        """Nothing is held back when the user writes with such letters or speaks of these languages."""
        said = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), ""); return None if re.search("[\u3040-\ud7af]|\\bкита[йяе]|япон|\\bкоре[йяею]|иерогл|chinese|china|japan|korea|mandarin|hanzi|kanji", said, re.I) else self.shy
    def close(self): self.kept = []; self.e.close()
    # ---- saved states
    def leave(self):
        """Before the model leaves the memory: the newest talk goes to the disk, so that nothing of it is read again."""
        if self.kept: k = self.kept[-1]; self.remember(k.ids, k.state, True, True)
        self.close()
    def remember(self, ids, state, disk=False, at_once=False):
        new = Saved(ids, state); self.kept = [k for k in self.kept if k.ids != new.ids]
        for k in self.kept:
            if k.starts(new): k.lean(new)
        self.kept.append(new); self.thin()
        if disk and self.save and len(ids) >= max(self.LONG, self.on_disk(new.ids)[0] + self.LONG if at_once else 2 * self.on_disk(new.ids)[0]):   # a growing talk is written again only when it has doubled
            a = np.array(ids, np.int32); path = f"{STATES}/{hashlib.sha256(a.tobytes()).hexdigest()[:24]}"
            if not os.path.exists(path + ".safetensors"):
                parts = {f"{i}.{j}": x for i, c in enumerate(state) for j, x in enumerate(c.cache if isinstance(c, ArraysCache) else c.state) if x is not None}; plain = {k: x for k, x in parts.items() if not isinstance(x, mx.array)}
                write(path + ".part.safetensors", {k: x for k, x in parts.items() if k not in plain}, {"plain": json.dumps(plain), "model": self.e.model_path}); a.tofile(path + ".ids"); os.rename(path + ".part.safetensors", path + ".safetensors"); self.tidy()
    def thin(self):   # the newest always stays
        while len(self.kept) > 1 and sum(k.own for k in self.kept) + sum({id(k.memory): k.shared for k in self.kept if k.memory is not self.kept[-1].memory}.values()) > self.ROOM: self.kept.pop(0)
    def turn_back(self, best):
        """The talk goes on from the middle of what memory holds. What followed there is given up if it was little or the lesser half of the talk: then nothing is copied. Else both ways stay."""
        n, end = len(best.ids), best.memory.end
        if n < end and (end - n <= self.LITTLE or 2 * n >= end):
            self.kept = [k for k in self.kept if k.memory is not best.memory or len(k.ids) <= n]
            for c in best.state[3::4]: c.place.end = n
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
            if meta.get("model") == self.e.model_path and all(f"{i}.4" in T and T[f"{i}.4"].shape[2] == n // 4 for i in range(3, carry.LAYERS, 4)):
                plain = json.loads(meta["plain"]); state = self.e.fresh(); os.utime(path)
                for i, c in enumerate(state):
                    v = [T.pop(f"{i}.{j}", plain.get(f"{i}.{j}")) for j in range(len(c.cache) if isinstance(c, ArraysCache) else 6)]
                    if isinstance(c, ArraysCache): c.cache = v; mx.eval([x for x in v if isinstance(x, mx.array)])
                    else: c.state = v; del v; c.room(carry.Memory.SPARE); mx.clear_cache()
                best = Saved(ids[:n], state); self.kept.append(best); self.thin()
        if best: self.turn_back(best); return list(best.ids), copied(best.state)
        return [], self.e.fresh()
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
        """The tokens of a talk. A control mark that a file or a question only names (<|im_end|>, <think>) stays plain letters: it goes round the template as a number between two characters that no text has."""
        ms, marks = [], sorted((str(x) for x in self.tok.added_tokens_decoder.values()), key=len, reverse=True); named = re.compile("|".join(map(re.escape, marks)))
        def letters(x, own=()): return named.sub(lambda m: m[0] if m[0] in own else f"\ufdd0{marks.index(m[0])}\ufdd1", x) if isinstance(x, str) else x
        def given(a): a = json.loads(a or "{}") if isinstance(a, str) else a or {}; return {k: letters(v) for k, v in a.items()} if isinstance(a, dict) else a
        for m in messages:
            m = {k: v for k, v in m.items() if v is not None}
            if isinstance(m.get("content"), list): m["content"] = "".join(p.get("text", "") for p in m["content"] if p.get("type") in ("text", "input_text"))
            m.setdefault("content", "")
            m["content"] = letters(m["content"], ("<think>", "</think>") if m.get("role") == "assistant" else ())   # some programs send thoughts back inside the answer
            if m.get("tool_calls"): m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": given(c["function"].get("arguments"))}} for c in m["tool_calls"]]
            ms.append(m)
        parts = re.split("\ufdd0(\\d+)\ufdd1", self.tok.apply_chat_template(ms, tools=tools or None, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)); own = [self.tok.encode(x, add_special_tokens=False) for x in parts[::2]]
        return own[0] + [i for n, x in zip(parts[1::2], own[1:]) for i in self.tok.encode(marks[int(n)], add_special_tokens=False, split_special_tokens=True) + x]
    def answer(self, ids, limit=4096, tools=None, tick=None, block=8, seed=None, shy=None, **how):
        """Yields (kind, text): "think", "text", "tool" (a dict), "call" (how many tokens of one are written), last "end" with the figures. how: temperature, top_p, top_k, min_p; by default thoughts are drawn with the model's own values and the answer after them more calmly."""
        calm = {**(self.how if "temperature" in how else self.CALM), **how}; how = {**self.how, **how} if ids[-1] == self.think else dict(calm); e = self.e; t0 = time.time(); cut = max(len(ids) - 8, len(ids) - 1 - ids[::-1].index(self.start) if self.start in ids else 0) if len(ids) > 8 else 1; cut = max(1, min(cut, len(ids) - 1)); had, state = self.recall(ids[:cut + 1]); e.fit(True, len(ids))
        for left in (2, 1, 0):
            try:
                for a, b in self.parts(ids, len(had), cut):   # what other questions may share is read and saved on its own
                    e.read(ids[a:b], state, (lambda i, h: tick((a + (b - a) * (i + 1) / carry.LAYERS) / cut)) if tick else None); self.remember(ids[:b], state, disk=b - a >= self.LONG)
                break
            except RuntimeError as x:   # macOS takes the GPU away when the screen has to wait for it ("Impacting Interactivity"), seen twice in 660,000 tokens: read again from the last part that was saved
                if "Command buffer execution failed" not in str(x) or not left: raise
                print(f"! the GPU was taken away while reading, once more: {x}", file=sys.stderr, flush=True); state = None; time.sleep(3 - left); had, state = self.recall(ids[:cut + 1])
        t1 = time.time(); out = []; kind = "think" if ids[-1] == self.think else "text"; say = Speaker(self.tok); reason = "length"; call = []; first = None
        for b in e.write(ids[cut:], state, cut, limit, self.stop, ids[:cut], block, self.pace, seed, shy, (self.unthink, calm), **how):
            first = first or time.time(); out.append(b)
            if b in self.stop: reason = "stop"; break
            if kind == "tool":
                if b == self.untool:
                    try: c = qwen3_coder.parse_tool_call(self.tok.decode(call), tools); yield "tool", c
                    except (ValueError, KeyError): yield "text", self.tok.decode([self.tool, *call, b])
                    kind = "text"; call = []
                else:
                    call.append(b)
                    if len(call) % 64 == 0: yield "call", len(call)   # a call goes out whole, a long file takes minutes: who waits is told that it goes on, and may leave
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
