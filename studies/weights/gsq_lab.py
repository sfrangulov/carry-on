"""gsq_lab.py PIECES [COMMON...]: the trained experts of ISTA-DASLab (3.14 bits on average) in place of ours (4.5 with the scales), with the original common layers, with those of our pack and with any other set of common layers from ~/.cache/carry-on/lab/COMMON.safetensors.
"trained": as they published them; "trained, 38 ours": layer 38, which they keep in 5 bits, comes from our pack, so that every expert fits the two sizes of the pool."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *
from gsq import gsq_experts
def fits(l): return pack_experts(l) if l == 38 else gsq_experts(l)
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; lab = Lab(); P = texts(("ru.txt", "en.txt", "code.txt"), lab.tok, n); old = f"{ORIG}/../lab"
    V = {"original": ("16", original_experts), "experts trained": ("16", gsq_experts), "experts trained, 38 ours": ("16", fits), "the same, common layers ours": ("pack", fits)}
    for name in sys.argv[2:]: V[f"the same, common layers {name}"] = (Mixed(lab, lambda k: True, name, f"{old}/{name}"), fits)
    H, ids = lab.run(P, V); out = lab.score(H, ids, P, V); np.savez(f"{old}/gsq-{n}.npz", **{k.replace(" ", "_").replace(",", ""): v for k, v in out.items()}); print("GB at most:", round(mx.get_peak_memory() / 1e9, 2))
