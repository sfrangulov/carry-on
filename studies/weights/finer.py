"""finer.py PIECES [ours]: which common layers deserve 8 bits? The trained experts (or ours) with the common layers of our pack, one kind of matrices after another taken from the original instead: 8 bits err 17 times less than 4, which is as good as the original.
Prints the price beside: how many MB more the kind takes in 8 bits; every pass reads them."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lab import *; from gsq_lab import fits
OUT = (".out_proj.", ".o_proj."); SMALL = (".k_proj.", ".v_proj.", "index_qk_proj", "in_proj_a.", "in_proj_b.", "shared_expert.down_proj"); SHARED = ("shared_expert.gate_proj", "shared_expert.up_proj"); WIDE = ("in_proj_qkv", ".q_proj.", "in_proj_z")
KINDS = {"outputs": OUT, "small ones": SMALL, "outputs and small ones": OUT + SMALL, "and the shared expert": OUT + SMALL + SHARED, "only the wide inputs": WIDE}
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3; f = pack_experts if "ours" in sys.argv else fits; lab = Lab(); P = texts(("ru.txt", "en.txt", "code.txt"), lab.tok, n); w = mx.load(f"{carry.HOME}/dense.safetensors")
    for k, v in KINDS.items(): m = [x for x in w if x.endswith(".weight") and any(y in x for y in v) and x[:-6] + "scales" in w]; print(f"{k}: {len(m)} matrices, {sum(w[x].nbytes for x in m) / 1e6:.0f} MB more in 8 bits", flush=True)
    V = {"original": ("16", original_experts), "pack": ("pack", f), **{f"8 bits: {k}": (Mixed(lab, lambda x, v=v: not any(y in x for y in v), k), f) for k, v in KINDS.items()}}; del w
    H, ids = lab.run(P, V); out = lab.score(H, ids, P, V); np.savez(f"{ORIG}/../lab/finer-{'ours' if f is pack_experts else 'trained'}.npz", **{k.replace(" ", "_").replace(":", ""): v for k, v in out.items()}); print("GB at most:", round(mx.get_peak_memory() / 1e9, 2))
