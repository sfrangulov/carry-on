"""Fetch only the model's own look-ahead head (mtp.*, 31 tensors, 1.7 GB of bfloat16) out of the three files it lies in, by byte ranges, at a pinned revision."""
import json, os, struct, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
REPO = "Qwen/Qwen4-35B-A3B"; OUT = os.path.expanduser("~/.cache/dream-engine/head-bf16.safetensors"); PART = 32 << 20
ask = lambda url, **h: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python", **h}), timeout=60)
REV = json.load(ask(f"https://huggingface.co/api/models/{REPO}"))["sha"]; base = f"https://huggingface.co/{REPO}/resolve/{REV}/"
def get(f, a, n):
    for k in range(5):
        try:
            b = ask(base + f, Range=f"bytes={a}-{a + n - 1}").read()
            if len(b) == n: return b
        except OSError as e: err = e
    raise SystemExit(f"{f} {a}: not read")
todo, head, at = [], {"__metadata__": {"source": f"{REPO}@{REV}"}}, 0
for n in (31, 32, 33):
    f = f"model-000{n}-of-00033.safetensors"; k = struct.unpack("<Q", get(f, 0, 8))[0]
    for t, v in json.loads(get(f, 8, k)).items():
        if t.startswith("mtp."): a, b = v["data_offsets"]; head[t] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [at, at + b - a]}; todo += [(f, 8 + k + a + i, min(PART, b - a - i), at + i) for i in range(0, b - a, PART)]; at += b - a
h = json.dumps(head).encode(); h += b" " * (-len(h) % 8)
with open(OUT + ".part", "wb") as o: o.write(struct.pack("<Q", len(h)) + h); o.truncate(8 + len(h) + at)
fd = os.open(OUT + ".part", os.O_WRONLY)
def one(p): f, a, n, to = p; assert os.pwrite(fd, get(f, a, n), 8 + len(h) + to) == n
with ThreadPoolExecutor(6) as x: list(x.map(one, todo))
os.close(fd); os.rename(OUT + ".part", OUT); print(REV, os.path.getsize(OUT))
