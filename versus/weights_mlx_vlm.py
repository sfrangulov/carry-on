"""weights_mlx_vlm.py TEXT CHUNKS: studies/weights_test.py with mlx-vlm's own code and expert offload, nothing of ours: are the figures those of the weights or of our engine?"""
import os, sys, signal; signal.alarm(int(os.environ.get("LIMIT", 280)))
import mlx.core as mx, numpy as np
from mlx_vlm import load
from mlx_vlm.models import cache as C
D = os.path.expanduser("~/.cache/carry-on/rivals/moe_offload_ple"); model, proc = load(D, expert_cache_gb=4.0); tok = getattr(proc, "tokenizer", proc); x = tok.encode(open(sys.argv[1], encoding="utf-8").read(), add_special_tokens=False); L = []; lm = model.language_model
for c in range(min(int(sys.argv[2]), len(x) // 1024)):
    y = x[1024 * c:1024 * (c + 1)]; s = C.make_prompt_cache(lm); own = []
    for i in range(0, 1023, 128):
        part = y[i:min(i + 128, 1023)]; r = lm(mx.array([part]), cache=s); z = np.array((r.logits if hasattr(r, "logits") else r)[0].astype(mx.float32)).astype(np.float64); z -= z.max(-1, keepdims=True); own += list(-(z[np.arange(len(part)), y[i + 1:i + 1 + len(part)]] - np.log(np.exp(z).sum(-1)))); mx.clear_cache()
    L += own[512:]; print(f"piece {c + 1}: loss {np.mean(own[512:]):.4f}, so far {np.mean(L):.4f}, perplexity {np.exp(np.mean(L)):.3f}", flush=True)
