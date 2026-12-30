"""with Power() as p: ... ; p.w = mean watts of the GPU, the CPU, the memory and all of the chip (macmon; the SSD is not in it)."""
import json, subprocess, threading, time
class Power:
    KEYS = "gpu_power", "cpu_power", "ram_power", "all_power"
    def __enter__(self):
        self.seen = []; self.p = subprocess.Popen(["macmon", "pipe", "-i", "250"], stdout=subprocess.PIPE, text=True); threading.Thread(target=lambda: [self.seen.append((time.time(), json.loads(l))) for l in self.p.stdout], daemon=True).start(); self.t = time.time(); return self
    def start(self): self.t = time.time()
    def __exit__(self, *_):
        self.end = time.time(); self.p.terminate(); s = [x for t, x in self.seen if self.t + .5 < t <= self.end]; self.w = {k: sum(x.get(k, 0) for x in s) / max(1, len(s)) for k in self.KEYS}; self.n = len(s)
    def line(self, tok_s): w = self.w; return f"{w['all_power']:.1f} W (GPU {w['gpu_power']:.1f}, CPU {w['cpu_power']:.1f}, memory {w['ram_power']:.1f}) = {w['all_power'] / tok_s:.2f} J a token"
