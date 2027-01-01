"""listen.py LAYERS LEARN EXAM [UP_TO]: the original model reads open texts (calib.py); what comes to the experts of the given layers is kept in ~/.cache/carry-on/heard."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *
OUT = os.path.expanduser("~/.cache/carry-on/heard")
def pieces(part, tok, n):
    """The kinds in turns, every piece from one kind."""
    d = json.load(open(os.path.expanduser(f"~/.cache/carry-on/calib/{part}.json"))); by = {}
    for k, t in d: by.setdefault(k, []).extend(tok.encode(t, add_special_tokens=False) + [tok.encode("<|endoftext|>", add_special_tokens=False)[0]])
    c = {k: [x[a:a + CHUNK] for a in range(0, len(x) - CHUNK + 1, CHUNK)] for k, x in by.items()}; out = []; m = max(map(len, c.values())); total = sum(map(len, c.values()))
    for j in range(total): k = max(c, key=lambda k: (len(c[k]) / (len(by[k]) / CHUNK), k)); out.append((k, c[k].pop(0))) if c[k] else None
    return out[:n]
if __name__ == "__main__":
    want = [int(x) for x in sys.argv[1].split(",")]; a, b = int(sys.argv[2]), int(sys.argv[3]); os.makedirs(OUT, exist_ok=True); lab = Lab(); P = pieces("learn", lab.tok, a) + pieces("exam", lab.tok, b); print(len(P), "pieces", {k: [p[0] for p in P].count(k) for k in dict(P)}, flush=True)
    def keep(l, v, seen):
        if l in want: mx.savez(f"{OUT}/{l:02d}.npz", x=mx.concatenate([s[0] for s in seen]), i=mx.concatenate([s[1] for s in seen]).astype(mx.int16), s=mx.concatenate([s[2] for s in seen]), learn=mx.array(a * CHUNK)); print("   kept layer", l, flush=True)
    t = time.time(); lab.run(P, {"original": ("16", original_experts)}, layers=max(want) + 1, watch=keep, say=False); print(f"{time.time() - t:.0f} s")
