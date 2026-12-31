"""weights_test.py TEXT CHUNKS: how well do these weights foresee a text written by people? The same count as llama-perplexity: pieces of 1,024 tokens, the second half of each is scored."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, carry
from transformers import AutoTokenizer
e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); x = tok.encode(open(sys.argv[1], encoding="utf-8").read(), add_special_tokens=False); n = min(int(sys.argv[2]), len(x) // 1024); L = []
for c in range(n):
    y = x[1024 * c:1024 * (c + 1)]; s = e.fresh(); e.read(y[:512], s)
    for i in range(512, 1023, 64):
        part = y[i:min(i + 64, 1023)]; z = np.array(e.logits(e.step(part, s))).astype(np.float64); z -= z.max(-1, keepdims=True); L += list(-(z[np.arange(len(part)), y[i + 1:i + 1 + len(part)]] - np.log(np.exp(z).sum(-1))))
print("so far after each piece:", [round(float(np.exp(np.mean(L[:511 * (c + 1)]))), 3) for c in range(n)])
print(f"{sys.argv[1].rsplit('/', 1)[-1]}: {len(L)} tokens scored, loss {np.mean(L):.4f} +- {np.std(L) / len(L) ** .5:.4f}, perplexity {np.exp(np.mean(L)):.3f}")
