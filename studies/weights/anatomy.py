"""anatomy.py LAYER: what do the 256 experts of a layer have in common? CPU and GPU, the 16-bit weights alone, no text.
1) Are they children of one parent (the same neuron number alike in two experts, a mean expert that stands out)? 2) Has a neuron a twin in another expert? 3) Are all 512 neurons of an expert of one size?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import os, numpy as np, mlx.core as mx
l = int(sys.argv[1]); w = mx.load(os.path.expanduser(f"~/.cache/carry-on/original/experts-{l:02d}.safetensors")); k = f"model.language_model.layers.{l}.mlp.experts."; GU, D = w[k + "gate_up_proj"].astype(mx.float16), w[k + "down_proj"].astype(mx.float16); G, U = GU[:, :512], GU[:, 512:]; D = D.swapaxes(1, 2); mx.eval(G, U, D); print(f"layer {l}: gate {G.shape}, down by neuron {D.shape}")
unit = lambda a: (lambda f: f / mx.linalg.norm(f, axis=-1, keepdims=True))(a.astype(mx.float32))
for name, A in (("gate", G), ("up", U), ("down", D)):
    a, b = unit(A[:128]), unit(A[128:]); same = (a * b).sum(-1); f = A.astype(mx.float32); m = f.mean(0); share = (m * m).sum().item() * 256 / sum((f[i] ** 2).sum().item() for i in range(256)); one = 2048 ** -.5
    print(f"   {name:4}: the same neuron in two experts, cosine {mx.abs(same).mean().item():.4f} (chance {one * .8:.4f}); the mean expert holds {100 * share:.2f}% of the squares (chance {100 / 256:.2f}%)")
rng = np.random.default_rng(0); pick = [(int(e), int(n)) for e, n in zip(rng.integers(0, 256, 512), rng.integers(0, 512, 512))]
for name, A in (("gate", G), ("up", U), ("down", D)):
    q = unit(mx.stack([A[e, n] for e, n in pick])); best = np.zeros(len(pick))
    for e in range(256): c = np.array(mx.abs(q @ unit(A[e]).T)); c[[i for i, p in enumerate(pick) if p[0] == e]] = 0; best = np.maximum(best, c.max(1))
    print(f"   {name:4}: the closest neuron of any other expert: cosine median {np.median(best):.3f}, 99% {np.quantile(best, .99):.3f}, over 0.5: {100 * (best > .5).mean():.1f}%")
norm = lambda a: np.array(mx.linalg.norm(a.astype(mx.float32), axis=-1)); size = norm(G) * norm(U) * norm(D); s = np.sort(size, 1)[:, ::-1]; c = (s ** 2).cumsum(1) / (s ** 2).sum(1, keepdims=True); print("   size of the neurons of an expert (gate x up x down): the largest half holds", f"{100 * c[:, 255].mean():.1f}% of the squares, the largest quarter {100 * c[:, 127].mean():.1f}%, the smallest quarter {100 * (1 - c[:, 383]).mean():.1f}%")
n = norm(D).mean(1); print("   experts by the size of down: smallest", np.round(np.sort(n)[:4], 2), "largest", np.round(np.sort(n)[-4:], 2))
for name, A in (("gate", G), ("up", U), ("down", D)): x = A.astype(mx.float32); d = np.array((x * x).mean((0, 1))); print(f"   {name}: the heaviest of the 2048 inputs holds {d.max() / d.mean():.1f} times the average, the ten heaviest {100 * np.sort(d)[-10:].sum() / d.sum():.1f}%", np.argsort(-d)[:5])
