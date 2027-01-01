"""quarters.py PIECES [LAYERS...]: where do the trained experts cost most? Common layers of the finer pack, our experts everywhere but in the layers named (0-29 or 0-9,20-29), which have the trained ones. Without LAYERS: ten after ten, then all. The price of an expert in time is about the same in every layer, so those where the trained ones cost least in quality should have them first (small.py blend)."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *; from gsq_lab import fits; from listen import pieces
def some(at): return lambda l: fits(l) if l in at else pack_experts(l)
def named(t): return {l for r in t.split(",") for l in range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1)}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 14; lab = Lab(); P = pieces("exam", lab.tok, n); new = Mixed(lab, lambda k: True, "new", f"{os.path.dirname(carry.OURS)}/qwen4-35b-a3b-4bit-finer"); sets = sys.argv[2:] or ["0-9", "10-19", "20-29", "30-39", "0-39"]
    V = {"original": ("16", original_experts), "experts ours": (new, pack_experts), **{f"trained in {t}": (new, some(named(t))) for t in sets}}; out = f"{ORIG}/../lab/{'blends' if sys.argv[2:] else 'quarters'}.npz"
    H, ids = lab.run(P, V); np.savez(out, **{k.replace(" ", "_"): v for k, v in lab.score(H, ids, P, V).items()}); os.system(f"{sys.executable} {__file__.rsplit('/', 1)[0]}/by_kind.py {out} {n}")
