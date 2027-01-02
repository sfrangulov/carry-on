"""taken_test.py: macOS may take the GPU away from a program that slows the screen down ("Impacting Interactivity"). In the middle of a reading: is the text read again by itself, with the same answer, and does another error still come through? In the middle of an answer: is the error told, and does the next question work? The errors are put in by hand. About 20 s."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0]); import os, tempfile; os.environ["STATES"] = tempfile.mkdtemp()
import numpy as np; from talk import Talk
t = Talk(gb=2, save=False); text = open(__file__.rsplit("/", 2)[0] + "/README.md").read(); how = dict(temperature=0, limit=24); bad = 0
def ids(a, b): return t.prompt([{"role": "user", "content": text[a:b] + "\n\nWhat is this about? One sentence."}], effort="off")
def say(q, faults=0, words="[METAL] Command buffer execution failed: Impacting Interactivity (0000000e)"):
    left = [faults]
    def tick(p):
        if p > .5 and left[0]: left[0] -= 1; raise RuntimeError(words)
    t.kept.clear(); return "".join(x for k, x in t.answer(q, tick=tick, **how) if k == "text")
def check(name, ok, more=""): global bad; bad += not ok; print("right" if ok else "WRONG", "|", name, more, flush=True)
def fails(f):
    try: f(); return ""
    except RuntimeError as x: return str(x)
q = ids(0, 12000); a = say(q); check("taken once", say(q, 1) == a, repr(a)); check("taken twice", say(q, 2) == a); check("taken for good: told so", "Interactivity" in fails(lambda: say(q, 9))); check("another error is not hidden", fails(lambda: say(q, 1, "something else")) == "something else"); check("the next question after it", say(q) == a)
step, n = t.e.core.step, [0]
def lost(ids, keep=None):   # the third pass gives up, as after a stall of the SSD
    n[0] += 1
    if n[0] == 3: t.e.core.view("lost", (1,), np.uint32)[0] = 1
    return step(ids, keep)
t.e.core.step = lost; check("a pass of the answer is lost: told so", "the GPU" in fails(lambda: say(q))); t.e.core.step = step; check("the next question after a lost pass", say(q) == a)
print("all right" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
