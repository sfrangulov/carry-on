"""neighbours.py [SECONDS]: does the engine leave other programs their graphics memory? Short questions read and answered in turns, as in a talk; meanwhile what macOS counts as graphics memory (allocated, in use) and, at the end, how often a command of another program was thrown out for want of memory.
The pool is known to the GPU twice, once to MLX that reads and once to the core that writes: when both hold it, 4 GB count as 8."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import re, subprocess, threading, time, numpy as np, carry
from transformers import AutoTokenizer
def memory(): t = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True).stdout; return [int(re.search(f'"{k}"=(\\d+)', t)[1]) / 1e9 for k in ("Alloc system memory", "In use system memory")]
long = float(sys.argv[1]) if len(sys.argv) > 1 else 40; seen, stop = [], threading.Event(); start = memory(); e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path)
phase = ["start"]
def watch():
    while not stop.is_set(): seen.append([*memory(), phase[0]]); time.sleep(.02)
loaded = memory(); w = threading.Thread(target=watch); w.start(); began = time.strftime("%Y-%m-%d %H:%M:%S"); t0 = time.time(); reads, writes, n = [], [], 0
while time.time() - t0 < long:
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": f"Explain in a few sentences what the number {n + 7} is known for. " + "It matters to me that you are exact and brief. " * 14}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); s = e.fresh(); a = time.perf_counter(); phase[0] = "reading"; e.read(ids[:-4], s); b = time.perf_counter(); phase[0] = "writing"; out = list(e.write(ids[-4:], s, len(ids) - 4, 60, (), ids[:-4])); c = time.perf_counter(); reads.append((len(ids) - 4) / (b - a)); writes.append(len(out) / (c - b)); n += 1
stop.set(); w.join(); twice = e.core.l.core_strangers(e.core.c); e.close(); time.sleep(1); m = np.array([x[:2] for x in seen]); by = {k: np.array([x[1] for x in seen if x[2] == k]) for k in ("reading", "writing")}; log = subprocess.run(["/usr/bin/log", "show", "--start", began, "--style", "compact", "--predicate", 'eventMessage CONTAINS "kIOGPUCommandBufferCallbackErrorOutOfMemory"'], capture_output=True, text=True).stdout; who = [x for x in re.findall(r" (\S+)\[\d+:", log) if x != "log"]
print(f"graphics memory, GB: {start[0]:.1f} before, {loaded[0]:.1f} loaded, {m[:, 0].max():.1f} at most; in use at most {m[:, 1].max():.1f}, median {np.median(m[:, 1]):.1f}; over 10 GB: " + ", ".join(f"{100 * (v > 10).mean():.0f}% of the looks while {k}" for k, v in by.items()) + f"\n{n} questions: reads {np.median(reads):.0f}, writes {np.median(writes):.1f} tokens a second\npieces of memory known twice: {twice} | thrown out for want of memory: {len(who)} {dict((k, who.count(k)) for k in set(who))}")
