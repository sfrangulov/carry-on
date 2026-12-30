"""lean_test.py: a talk over 16,384 tokens, where the core gives its copy of the attention's memory back after every answer: the next answers must be the same as without that."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import glob, os, subprocess, dream
from talk import copied
from transformers import AutoTokenizer
mb = lambda: int(subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout.split("Footprint: ")[1].split()[0])
e = dream.Engine(gb=2.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(glob.glob(".venv/lib/python3*/site-packages/mlx_vlm/models/qwen4_exp/language.py")[0]).read())[:17000]; st = e.fresh(); e.read(ids[:-4], st); tail = e.tail; core = e.core = dream.core_of(e); real = core.l.core_lean
def talk():
    e.tail = tail; s, text, out, sizes = copied(st), list(ids), [], []
    for k in range(3):   # three answers in a row, each on the state the one before has left
        n = e.length if k else len(ids) - 4; new = list(e.write(text[n:], s, n, 25, (), text[:n])); text += new; out.append(new); sizes.append((core.l.core_room(core.c), mb()))
    return out, sizes
a, x = talk(); core.l.core_lean = lambda c: None; b, y = talk(); core.l.core_lean = real
print("room and footprint after each answer: given back", x, "| kept", y); print("the same three answers:", a == b, "| given back:", all(r == 0 for r, _ in x)); sys.exit(not (a == b and all(r == 0 for r, _ in x)))
