"""where.py TASK TOKENS: where the milliseconds of a pass go, seen from Python."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, collections, numpy as np, dream, core
from transformers import AutoTokenizer
from tasks import TASKS
e = dream.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[sys.argv[1]]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); spent = collections.Counter()
def watch(o, name, key=None):
    f = getattr(o, name)
    def g(*a, **k): t = time.perf_counter(); r = f(*a, **k); spent[key or name] += time.perf_counter() - t; return r
    setattr(o, name, g)
g = e.write(ids[-4:], st, len(ids) - 4, int(sys.argv[2]), (), ids[:-4]); next(g); c = e.core
for n in ("rows", "step", "guess", "embed"): watch(c, n)
lib = c.l
class Lib:
    def __getattr__(s, n): return getattr(lib, n)
c.l = Lib(); c.l.core_step = lib.core_step; c.l.core_guess = lib.core_guess; watch(c.l, "core_step"); watch(c.l, "core_guess"); watch(dream, "pick"); watch(dream, "real"); c.stat[:] = 0; t = time.perf_counter(); n = len(list(g)); w = time.perf_counter() - t; p = e.passes; q = dict(zip(c.STAT, c.stat)); ms = lambda x: 1000 * x / p
print(f"{n / w:.1f} tok/s, {n / p:.2f} tokens a pass, {ms(w):.1f} ms a pass: main step {ms(spent['core_step']):.1f} (encode {q['encode_ms'] / p:.2f}, run {q['run_ms'] / p:.1f}, of it GPU busy or spinning {q['gpu_ms'] / p:.1f}, waits for the SSD {q['wait_ms'] / p:.1f}) | rows of the tables {ms(spent['rows']):.2f} | head {ms(spent['core_guess']):.2f} (GPU {q['head_ms'] / p:.2f}), its embeddings {ms(spent['embed']):.2f} | picking {ms(spent['pick']):.2f} + {ms(spent['real']):.2f} | the rest {ms(w - spent['step'] - spent['guess'] - spent['pick'] - spent['real']):.2f}")
