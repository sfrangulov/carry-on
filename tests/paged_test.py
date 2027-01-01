"""paged_test.py PACK... [--gb 3] [--write 200]: each pack in a process of its own reads a long text, a short one, writes, reads again and writes again. Prints a fingerprint of the numbers after every step and the pace.
Two packs with the same experts, one in the old pool and one in pages (small.py pages), must have the same fingerprints. --short: the second text has 40 tokens; up to 100 the old pool reads with a kernel of MLX, which rounds otherwise, so from there on only the words can be compared."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import argparse, glob, hashlib, os, subprocess, time
def one(home, gb, n, short):
    import numpy as np, mlx.core as mx, carry; from transformers import AutoTokenizer
    e = carry.Engine(home, gb=gb); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode("\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(f"{carry.HERE}/.venv/lib/python3*/site-packages/mlx_vlm/models/qwen*/language.py")))); h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]; s = e.fresh(); past = []
    def read(part): t = time.perf_counter(); x = e.read(part, s); d = time.perf_counter() - t; past.extend(part); print(f"  reads {len(part):5}  {h(np.array(x.astype(mx.float16).view(mx.uint16)))}  {len(part) / d:6.0f} tokens a second", flush=True)
    def write(last):
        import core; seen = []; step = core.Core.step
        def watched(self, *a, **k): z = step(self, *a, **k); seen.append(h(z)); return z
        core.Core.step = watched; t = time.perf_counter(); out = list(e.write(last, s, len(past), n, (), past)); d = time.perf_counter() - t; core.Core.step = step; past.extend([*last, *out][:e.length - len(past)])
        print(f"  writes {len(out):4}  {hashlib.sha256(str(out).encode()).hexdigest()[:10]} words, {hashlib.sha256(''.join(seen).encode()).hexdigest()[:10]} every forecast  {len(out) / d:6.1f} tokens a second, {len(seen)} passes", flush=True)
    read(ids[:3000]); write(ids[3000:3001]); read(ids[5000:5040 if short else 5130]); write(ids[5046:5048]); e.resize(gb - .8); write(ids[6000:6001]); read(ids[7000:7600]); write(ids[7600:7601]); e.close()
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("packs", nargs="+"); p.add_argument("--gb", type=float, default=3); p.add_argument("--write", type=int, default=200); p.add_argument("--short", action="store_true"); p.add_argument("--one", action="store_true"); a = p.parse_args()
    if a.one: one(a.packs[0], a.gb, a.write, a.short); sys.exit()
    for k in a.packs: print(os.path.basename(k.rstrip("/")), flush=True); subprocess.run([sys.executable, __file__, os.path.expanduser(k), "--gb", str(a.gb), "--write", str(a.write), "--one", *["--short"] * a.short], check=True)
