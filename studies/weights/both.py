"""both.py PIECES [exam]: two packs as they were built, against the original and the pack of today: common layers with more 8 bits, and our experts or the trained ones."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *; from gsq_lab import fits; from listen import pieces
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; lab = Lab(); exam = "exam" in sys.argv; P = pieces("exam", lab.tok, n) if exam else texts(("ru.txt", "en.txt", "code.txt"), lab.tok, n); new = Mixed(lab, lambda k: True, "new", f"{os.path.dirname(carry.OURS)}/qwen4-35b-a3b-4bit-finer")
    V = {"original": ("16", original_experts), "4 bits, 4 and 8": ("pack", pack_experts), "finer, experts ours": (new, pack_experts), "finer, experts trained": (new, fits)}
    H, ids = lab.run(P, V); out = lab.score(H, ids, P, V); np.savez(f"{ORIG}/../lab/both{"-exam" * exam}.npz", **{k.replace(" ", "_").replace(",", ""): v for k, v in out.items()}); print("GB at most:", round(mx.get_peak_memory() / 1e9, 2))
