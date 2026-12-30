"""served.py TOKENS: where the time goes when a talk reads a long text, against the bare read of the same tokens. Twice, in turn."""
import os, sys, time, glob; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import mlx.core as mx, talk; from talk import Talk
t = Talk(4.0); e = t.e; N = int(sys.argv[1]); text = "\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.dirname(os.__file__) + "/*.py"))); all_ = t.tok.encode(text[:N * 12]); log = []
read, keep, disk, recall = e.read, t.remember, talk.mx.save_safetensors, t.recall
def timed(name, f, note=lambda a: ""):
    def g(*a, **k): s = time.time(); r = f(*a, **k); log.append(f"{name}{note(a)} {time.time() - s:.2f} s"); return r
    return g
e.read = timed("read", read, lambda a: f" {len(a[0])}"); t.remember = timed("remember", keep); talk.mx.save_safetensors = timed("save", disk, lambda a: f" {sum(x.nbytes for x in a[1].values()) / 1e6:.0f} MB"); t.recall = timed("recall", recall)
for turn in range(2):
    part = t.tok.decode(all_[turn * N:(turn + 1) * N]); ids = t.prompt([{"role": "system", "content": "You are a careful reader."}, {"role": "user", "content": f"{part}\n\nWhat is this code about? One sentence."}], effort="off")
    log.clear(); s = time.time(); st = e.fresh(); read(ids[:-8], st); v = time.time() - s; print(f"bare   {len(ids)} tokens {v:.2f} s, {len(ids) / v:.0f} tok/s, pool {e.pool.size if hasattr(e.pool, 'size') else '?'}"); del st; mx.clear_cache()
    s = time.time(); end = [x for k, x in t.answer(ids, limit=8, temperature=0) if k == "end"][0]; print(f"served {len(ids)} tokens, first token {end['first_s']} s, reading {end['read_s']} s, {len(ids) / end['read_s']:.0f} tok/s | {'; '.join(log)}", flush=True)
t.close()
