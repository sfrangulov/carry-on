"""with Power() as p: ... ; p.w = mean watts of the GPU, the CPU, the memory and all of the chip (macmon; the SSD is not in it)."""
import json, os, subprocess, threading, time
def others():
    """What else keeps the processor busy: a measurement beside it is worth nothing."""
    me = {os.getpid()}; rows = [l.split(None, 3) for l in os.popen("ps -Ao pid=,ppid=,pcpu=,comm=").read().splitlines()]
    for _ in range(3): me |= {int(r[0]) for r in rows if int(r[1]) in me}
    busy = [(float(r[2].replace(",", ".")), r[3].rsplit("/", 1)[-1]) for r in rows if int(r[0]) not in me]; total = sum(b for b, _ in busy)
    return f" ! others take {total:.0f}% of a core: {max(busy)[1]}" if total > 150 else ""
class Power:
    KEYS = "gpu_power", "cpu_power", "ram_power", "all_power"
    def __enter__(self):
        self.seen = []; self.p = subprocess.Popen(["macmon", "pipe", "-i", "250"], stdout=subprocess.PIPE, text=True); self.noise = []; self.on = True; threading.Thread(target=self.listen, daemon=True).start(); threading.Thread(target=lambda: [self.seen.append((time.time(), json.loads(l))) for l in self.p.stdout], daemon=True).start(); self.t = time.time(); return self
    def listen(self):
        while self.on: self.noise.append(others()); time.sleep(3)
    def start(self): self.t = time.time()
    def __exit__(self, *_):
        self.end = time.time(); self.on = False; self.p.terminate(); self.loud = [x for x in self.noise if x]; s = [x for t, x in self.seen if self.t + .5 < t <= self.end]; self.w = {k: sum(x.get(k, 0) for x in s) / max(1, len(s)) for k in self.KEYS}; self.n = len(s)
    def line(self, tok_s): w = self.w; return f"{w['all_power']:.1f} W (GPU {w['gpu_power']:.1f}, CPU {w['cpu_power']:.1f}, memory {w['ram_power']:.1f}) = {w['all_power'] / tok_s:.2f} J a token{self.loud[0] if len(self.loud) > .15 * len(self.noise) else ''}"
