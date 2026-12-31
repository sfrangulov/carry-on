"""Needs hint.patch in the core (git apply studies/oracle/hint.patch).
hint.py TASK TOKENS RECALL:BUDGET[:clean]...: what would a guess about the next pass be worth? The first run writes down which experts every token asked for; the next ones get that future as hints:
RECALL of what is missing is named, wrong names fill the list up to BUDGET (clean: no wrong ones). 0:0: no hints. The text must stay the same, only the time may change."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import time, numpy as np, carry; from talk import copied; from tasks import TASKS
from transformers import AutoTokenizer
e = carry.Engine(gb=4.0); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); N = int(sys.argv[2]); core = e.core = carry.core_of(e); step = core.step; future, how, rnd = {}, [0, 0, 0], np.random.default_rng(0); base = (np.arange(40) * 256)[:, None, None]
def spy(ids, keep=None):
    at = core.length + (core.keep if keep is None else keep); r, b, clean = how
    if b:
        want = np.unique(np.concatenate([future[at + i] for i in range(len(ids)) if at + i in future] or [np.zeros(0, int)])); miss = want[e.pool.where.reshape(-1)[want] < 0]; good = miss[rnd.random(len(miss)) < r]; rnd.shuffle(good); good = good[:b]; bad = rnd.integers(0, 10240, 4 * b); bad = bad[(e.pool.where.reshape(-1)[bad] < 0) & ~np.isin(bad, want)][:0 if clean else b - len(good)]; v = np.concatenate([good, bad]); rnd.shuffle(v); core.hint(v)
    z = step(ids, keep)
    if not b and r == 0:
        o = core.view("orouter", (40, 8, 256), np.float32)[:, :len(ids)]; top = np.argpartition(-o, 7, axis=2)[..., :8] + base
        for i in range(len(ids)): future[at + i] = top[:, i].reshape(-1)
    return z
core.step = spy; ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[sys.argv[1]]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); tail = e.tail; texts = set(); res = {}
for n in range(2):
    for w in sys.argv[3:]:
        r, b, *c = w.split(":"); how[:] = [float(r), int(b), len(c)]; e.tail = tail; core.stat[:] = 0; t = []; texts.add(tuple([t.append(time.time()) or x for x in e.write(ids[-4:], copied(st), len(ids) - 4, N, (), ids[:-4])])); q = dict(zip(core.STAT, core.stat / e.passes)); res.setdefault(w, []).append((N - 1) / (t[-1] - t[0]))
        print(f"{w:8} {res[w][-1]:5.1f} tok/s, a pass: missed {q['missed']:.0f}, ahead {q['ahead']:.0f}, hinted {q['hinted']:.0f}, taken back {q['unhinted']:.0f}, waiting {q['wait_ms']:.1f} ms in {q['waits']:.0f} layers, GPU {q['gpu_ms']:.1f} ms, {(N - 1) / e.passes:.2f} tokens a pass", flush=True)
print("the same text:", len(texts) == 1, {k: round(max(v), 1) for k, v in res.items()})
