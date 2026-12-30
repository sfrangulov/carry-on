"""pool_loss.py FILE.npy...: the change of loss over all texts of home_test.py; neighbouring tokens go together, 40 at a time, because their errors do."""
import sys, numpy as np
A = np.concatenate([np.load(f) for f in sys.argv[2:]], axis=1)
for d, x in zip(sys.argv[1].split(","), A): b = x[:len(x) // 40 * 40].reshape(-1, 40).mean(1); print(f"d {d}: loss {x.mean():+.4f} +- {b.std() / len(b) ** .5:.4f} over {len(x)} tokens")
