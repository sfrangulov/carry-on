"""ways_test.py: talks that share a beginning and one memory. Each answer must be the same as when every bookmark has a memory of its own: after a small step back (nothing is copied), after a fork far back (both ways stay), after a load from the disk."""
import glob, os, sys, tempfile, time, types; os.environ["STATES"] = tempfile.mkdtemp(); sys.path.insert(0, __file__.rsplit("/", 2)[0])
import mlx.core as mx, numpy as np, talk
text = open(sorted(glob.glob(f"{__file__.rsplit('/', 2)[0]}/.venv/lib/python3*/site-packages/mlx_vlm/models/qwen4_exp/language.py"))[0], encoding="utf-8").read()   # not a file of ours: its length decides what stays in memory
how = dict(limit=16, temperature=0); t = talk.Talk(gb=2, save=True); lap = time.time()
def ids(*said): return t.prompt([{"role": "user" if i % 2 == 0 else "assistant", "content": x} for i, x in enumerate(said)], effort="off")
def say(i): out = list(t.answer(i, **how)); return "".join(x for k, x in out if k == "text"), out[-1][1]
Q = "\nWhat is this? One sentence."; A, B, C, D = text[:9000], text[9000:14000], text[14000:16000], text[17000:38000]; steps = []; recall, parts = t.recall, t.parts
def noted(name, f): return lambda *a: (x := f(*a), steps.append((name, len(x[0]) if name == "recall" else x)))[0]
t.recall, t.parts = noted("recall", recall), noted("parts", parts); first = ids(A + Q); a, _ = say(first)
flat = lambda s: [np.array(x) for c in s for x in (c.cache if isinstance(c, talk.ArraysCache) else c.state) if isinstance(x, mx.array)]; saved = list(t.kept[0].ids), flat(t.kept[0].state)   # what went to the disk before the first question
talks = [("goes on", ids(A + Q, a, B + "\nAnd this?")), ("a small step back", ids(A + Q, a, B + "\nWhich numbers are in it?")), ("the lesser half given up", ids(A + Q, a, C + "\nAnd this?")), ("a long way", ids(A + Q, a, D + "\nAnd this?")), ("a fork far back", ids(A + Q, a, C + "\nWhat is it for?"))]; got = []
def tell(name, i): x, end = say(i); got.append(x); print(f"{name:24} {end['prompt']:5} tokens, knew {end['known']:5}, memories {len({id(k.memory) for k in t.kept})}, states {[len(k.ids) for k in t.kept]}", flush=True)
for name, i in talks: tell(name, i)
two = len({id(k.memory) for k in t.kept}) == 2; talks.append(("the long way goes on", ids(A + Q, a, D + "\nAnd this?", got[3], "Go on."))); tell(*talks[-1]); known = steps[-2][1]
k, was = saved; t.kept = []; had, s = recall(first); now = flat(s)
same = had == k and len(was) == len(now) and all(np.array_equal(x, y) for x, y in zip(was, now)); print(f"from the disk: {len(had)} tokens | same numbers: {same}"); bad = not two or known < 7000 or not same; del s
for f in os.listdir(talk.STATES): os.remove(f"{talk.STATES}/{f}")
def apart(state):   # a bookmark with a memory of its own
    out = shared(state)
    for c in out[3::4]:
        if c.place: c.place = types.SimpleNamespace(**{**vars(c.place), **{k: mx.array(getattr(c.place, k)) + 0 for k in ("k", "v", "ik", "bk")}}); mx.eval(c.arrays)
    return out
def again(i): n = steps.pop(0)[1]; k = next((k for k in t.kept if k.ids == i[:n]), None) if n else None; assert k or not n; return (list(k.ids), apart(k.state)) if n else ([], t.e.fresh())   # the same bookmark and the same cuts as before, so that the rounding is the same
shared, talk.copied, talk.Saved.lean, t.thin, t.save, t.kept, t.recall, t.parts = talk.copied, apart, lambda *a: None, lambda: None, False, [], again, lambda *a: steps.pop(0)[1]; say(first)
for (name, i), was in zip(talks, got): x, end = say(i); bad |= x != was; print(f"{name:24} without sharing, knew {end['known']:5} | same: {x == was}" + ("" if x == was else f"\n  {was!r}\n  {x!r}"), flush=True)
os.rmdir(talk.STATES); print("BROKEN" if bad else "all right", f"{time.time() - lap:.0f} s"); sys.exit(bad)
