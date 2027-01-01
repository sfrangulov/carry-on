"""quarters.py PIECES: where do the trained experts cost most? Common layers of the finer pack, our experts everywhere but in ten layers, which have the trained ones; ten after ten. The price of a layer's experts in time is about the same everywhere, so the layers where they cost least in quality should have them first."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *; from gsq_lab import fits; from listen import pieces
def some(at): return lambda l: fits(l) if l in at else pack_experts(l)
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 14; lab = Lab(); P = pieces("exam", lab.tok, n); new = Mixed(lab, lambda k: True, "new", f"{os.path.dirname(carry.HOME)}/qwen4-35b-a3b-4bit-finer")
    V = {"original": ("16", original_experts), "experts ours": (new, pack_experts), **{f"trained in {a}-{a + 9}": (new, some(range(a, a + 10))) for a in (0, 10, 20, 30)}, "trained": (new, fits)}
    H, ids = lab.run(P, V); out = lab.score(H, ids, P, V); np.savez(f"{ORIG}/../lab/quarters.npz", **{k.replace(" ", "_"): v for k, v in out.items()})
    for k, v in out.items(): print(f"{k:22} KL over all pieces {v[:, 1].mean():.4f}, same first choice {100 * v[:, 2].mean():.1f}%")
