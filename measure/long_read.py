"""long_read.py GB WHILE_READING TURNS: a talk that grows by 5,500 tokens a turn, 60 tokens written after each. WHILE_READING: the size of the pool during the reading, after it the pool is GB again. What do the reading, the change and the writing cost, and does the text stay the same?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import glob, hashlib, subprocess, time, carry
from transformers import AutoTokenizer
gb, small, turns = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); e = carry.Engine(gb=gb); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path)
ids = tok.encode("\n".join(open(f).read() for f in sorted(glob.glob(".venv/lib/python3.13/site-packages/mlx_lm/models/*.py"))[:40])); st = e.fresh(); at = 0; said = []
for k in range(turns):
    t0 = time.time()
    if small < gb: e.resize(small)
    t1 = time.time(); e.read(ids[at:at + 5500], st); at += 5500; t2 = time.time()
    if small < gb: e.resize(gb)
    t3 = time.time(); out = list(e.write(ids[at:at + 4], st, at, 60, (), ids[:at])); t4 = time.time(); said += out
    at = e.length   # the state now holds the written tokens as well; the next piece of the text simply follows them
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5]
    print(f"pool {gb:g}, while reading {small:g} | turn {k + 1}, {at} tokens: down {t1 - t0:.1f} s, reading {t2 - t1:.1f} s = {5500 / (t2 - t1):.0f} tok/s, up {t3 - t2:.1f} s, writing 60 in {t4 - t3:.1f} s = {60 / (t4 - t3):.0f} tok/s | all {t4 - t0:.1f} s | swap {swap}", flush=True)
print("text", hashlib.sha1(str(said).encode()).hexdigest()[:10])
