"""groups.py PIECES: which of the common layers spoils the forecast most? The original model with one group of its common layers taken from our pack, the experts always original."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *
GROUPS = {"attention and recurrence": ("linear_attn.", "self_attn."), "hyper-connections (8 bits)": ("_hyper_connection.",), "shared expert": (".mlp.shared_expert.",), "router": (".mlp.gate.", "shared_expert_gate"), "n-gram keys and values (8 bits)": (".ple.",)}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2; lab = Lab(); P = texts(("ru.txt", "en.txt", "code.txt"), lab.tok, n)
    V = {"original": ("16", original_experts), **{g: (Mixed(lab, lambda k, w=w: any(x in k for x in w), g), original_experts) for g, w in GROUPS.items()}, "output matrix": (Mixed(lab, lambda k: k.startswith("lm_head"), "out"), original_experts), "all": (Mixed(lab, lambda k: True, "all"), original_experts)}
    H, ids = lab.run(P, V); lab.score(H, ids, P, V); print("GB at most:", round(mx.get_peak_memory() / 1e9, 2))
