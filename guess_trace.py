"""guess_trace.py TASK TOKENS OUT: write a text and save, for every token and layer, the router's scores seen 1, 2, 3 and 4 layers early and the true ones."""
import sys, numpy as np, dream, core, bench
from transformers import AutoTokenizer
task, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; e = dream.Engine(gb=4, draft=None); tok = AutoTokenizer.from_pretrained(e.model_path)
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": bench.TASKS[task]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
st = e.fresh(); h, _ = e.read(ids, st); c = core.Core(e); c.guess((8, 8, 8, 8), (0, -1, -2, -2)); c.begin(st, len(ids)); b = int(np.argmax(np.array(e.logits(h))[-1])); R = np.zeros((N, 40, 5, 256), np.float16)
for k in range(N):
    b = int(core.real(c.step([b])[0]).argmax()); R[k, :, :4] = c.view("oguess", (40, 4, 8 * 256), np.float32).reshape(40, -1)[:, :1024].reshape(40, 4, 256); R[k, :, 4] = c.view("orouter", (40, 8 * 256), np.float32)[:, :256]
np.save(out, R); n = 20
top = np.sort(np.argpartition(-R[n:, :, 4], 7, -1)[..., :8], -1)
for d in range(4):     # how much a guess is worth by its distance under the eighth score
    z = R[n:, :40 - d, d].astype(np.float32); true = np.zeros(z.shape, bool); np.put_along_axis(true, top[:, d:], True, -1); m = z - np.sort(z, -1)[..., -8:-7]; line = []
    for lo, hi in ((2, 99), (1, 2), (.5, 1), (0, .5), (-.25, 0), (-.5, -.25), (-1, -.5), (-2, -1)): q = (m >= lo) & (m < hi); line.append(f"{lo}: {true[q].mean():.2f} ({q.sum() / len(z) / (40 - d):.1f})")
    print(task, f"{d + 1} early | chance that it is needed, by margin (how many a layer):", "  ".join(line))
