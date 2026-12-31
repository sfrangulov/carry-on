"""Which experts does Qwen4 ask for? trace.py OUT TEXT TOKENS RESULT.npy: read a text and save the 8 experts of every token in every layer.
The choice depends only on the text so far, so reading a text asks for the same experts as writing it."""
import sys, time, numpy as np, mlx.core as mx, carry
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
log = []; base = Qwen4ExpSparseMoeBlock.__mro__[1]; e = carry.Engine(sys.argv[1]); tok, before, _ = carry.words(e)
moe = e.shells[0].mlp; names = [k for k in moe]; sw = type(moe.switch_mlp); call = sw.__call__
def spy(self, x, indices, *a, **k): log.append(np.array(indices.astype(mx.uint8)).reshape(-1, 8)); return call(self, x, indices, *a, **k)
sw.__call__ = spy
ids = tok.encode(open(sys.argv[2], encoding="utf-8").read(), add_special_tokens=False)[:int(sys.argv[3])]; t = time.time(); e.ride([(ids, e.fresh())])
per = len(log) // e.n; out = np.stack([np.concatenate(log[i * per:(i + 1) * per]) for i in range(e.n)], 1); np.save(sys.argv[4], out); print(out.shape, f"{time.time() - t:.0f} s")
