"""pressure.py GB SECONDS: what macOS says about memory while the engine takes GB for experts and writes for so long: the level of pressure and swap, every second."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import subprocess, threading, time, dream; from tasks import TASKS
from transformers import AutoTokenizer
t0 = time.time(); on = True; log = []
def watch():
    while on: log.append((time.time() - t0, dream.pressure(), subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5])); time.sleep(.5)
threading.Thread(target=watch).start(); e = dream.Engine(gb=float(sys.argv[1])); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); n = 0; speeds = []
try:
    while time.time() - t0 < float(sys.argv[2]):
        for k in ("ru", "code"):
            ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[k] + " " * n}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); t = time.time(); m = len(list(e.write(ids[-4:], st, len(ids) - 4, 300, (), ids[:-4]))); speeds.append(f"{time.time() - t0:.0f} s: {m / (time.time() - t):.0f}"); n += 1
finally: on = False
last = None
for s, p, w in log:
    if p != last or int(s) % 10 == 0 and s % 1 < .5: print(f"{s:5.1f} s  pressure {p}  swap {w}")
    last = p
print("tok/s at", ", ".join(speeds))
