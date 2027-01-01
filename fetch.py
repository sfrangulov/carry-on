"""fetch.py head | fine | outputs: the few parts of two big models that the engine needs, by byte ranges at pinned revisions, into ~/.cache/carry-on.
head: the model's own look-ahead head (mtp.*, 1.7 GB of bfloat16), which the MLX build leaves out. fine: the layers for which 8 bits pay (0.9 GB), out of a build of 34.6 GB. outputs: the matrices that small.py keeps in 8 bits, in 16 (0.8 GB)."""
import json, os, struct, sys, urllib.request; from small import EIGHT
from concurrent.futures import ThreadPoolExecutor
PARTS = {"head": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", lambda k: k.startswith("mtp."), "head-bf16.safetensors"),
         "fine": ("unsloth/Qwen4-35B-A3B-MLX-4bit", "ee9d210744422f9c29214c69ad16ac2f13e0b115", lambda k: k.startswith("language_model.") and any(x in k for x in ("hyper_connection", ".ple.key_proj", ".ple.value_proj", "embed_tokens")), "fine-8bit.safetensors"),
         "outputs": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", lambda k: k.startswith("model.language_model.layers.") and any(x in k for x in EIGHT), "outputs-bf16.safetensors")}
PIECE = 32 << 20; ask = lambda url, **h: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python", **h}), timeout=60)

def fetch(what):
    repo, rev, wanted, out = PARTS[what]; base = f"https://huggingface.co/{repo}/resolve/{rev}/"; out = os.path.expanduser(f"~/.cache/carry-on/{out}"); os.makedirs(os.path.dirname(out), exist_ok=True)
    def get(f, a, n):
        for _ in range(5):
            try:
                b = ask(base + f, Range=f"bytes={a}-{a + n - 1}").read()
                if len(b) == n: return b
            except OSError: pass
        raise SystemExit(f"{f} {a}: not read")
    where = {k: f for k, f in json.load(ask(base + "model.safetensors.index.json"))["weight_map"].items() if wanted(k)}; todo, head, at = [], {"__metadata__": {"source": f"{repo}@{rev}"}}, 0
    for f in sorted(set(where.values())):
        k = struct.unpack("<Q", get(f, 0, 8))[0]
        for t, v in json.loads(get(f, 8, k)).items():
            if t in where: a, b = v["data_offsets"]; head[t] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [at, at + b - a]}; todo += [(f, 8 + k + a + i, min(PIECE, b - a - i), at + i) for i in range(0, b - a, PIECE)]; at += b - a
    jobs = []   # neighbours come in one request
    for f, a, n, to in sorted(todo):
        if jobs and jobs[-1][0] == f and a + n - jobs[-1][1] <= PIECE and a - jobs[-1][2] < 1 << 20: jobs[-1][2] = a + n; jobs[-1][3].append((a, n, to))
        else: jobs.append([f, a, a + n, [(a, n, to)]])
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8)
    with open(out + ".part", "wb") as o: o.write(struct.pack("<Q", len(h)) + h); o.truncate(8 + len(h) + at)
    fd = os.open(out + ".part", os.O_WRONLY)
    def one(j): f, a, end, inside = j; b = get(f, a, end - a); [os.pwrite(fd, b[x - a:x - a + n], 8 + len(h) + to) for x, n, to in inside]
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, jobs))
    os.close(fd); os.rename(out + ".part", out); print(f"{out}: {len(where)} tensors, {at / 1e9:.2f} GB")

if __name__ == "__main__": [fetch(w) for w in sys.argv[1:] or PARTS]
