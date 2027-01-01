"""by_kind.py FILE.npz PIECES [FROM]: what lab.score kept, as one table: KL from the original by kind of text, over all pieces, and a packing against the first one named, piece by piece (share of pieces where it is nearer)."""
import sys; sys.path[:0] = [__file__.rsplit("/", 1)[0], __file__.rsplit("/", 3)[0]]
import numpy as np, carry; from listen import pieces; from transformers import AutoTokenizer
z = np.load(sys.argv[1]); k = [p[0] for p in pieces("exam", AutoTokenizer.from_pretrained(f"{carry.OURS}/model"), int(sys.argv[2]) + int((sys.argv + [0])[3]))[int((sys.argv + [0])[3]):]]; kinds = list(dict.fromkeys(k)); first = None; print(f"{'':28}" + "".join(f"{x:>9}" for x in kinds) + "      all  same first choice  loss")
for n in z.files:
    v = z[n]; kl = v[:, 1].mean(-1)
    if kl.max() == 0: print(f"{n:28}" + " " * 9 * len(kinds) + f"{'':9}{'':19}{v[:, 0].mean():6.4f}"); continue
    first = kl if first is None else first; print(f"{n:28}" + "".join(f"{np.mean([a for a, b in zip(kl, k) if b == x]):9.3f}" for x in kinds) + f"{kl.mean():9.4f}{100 * v[:, 2].mean():18.1f}%  {v[:, 0].mean():6.4f}  nearer in {int((kl < first).sum())} of {len(k)}")
