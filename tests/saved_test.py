"""Bookmarks that lean on a longer text's memory: the same bits as a state of their own, and the same answer after them."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import mlx.core as mx, numpy as np, talk
t = talk.Talk(gb=3, save=False); text = open(__file__.rsplit("/", 2)[0] + "/README.md").read(); flat = lambda s: [np.array(x.astype(mx.float32) if x.dtype == mx.float16 else x) for c in s for x in (c.cache if isinstance(c, talk.ArraysCache) else c.state) if isinstance(x, mx.array)]
ms = [{"role": "user", "content": text + "\n\nWhat is this about? One sentence."}]; ids = t.prompt(ms, effort="off"); how = dict(limit=40, temperature=0); say = lambda i: "".join(x for k, x in t.answer(i, **how) if k == "text")
one = say(ids); n = [len(k.ids) for k in t.kept]; first = t.kept[0]; before = flat(first.state); more = ids + t.tok.encode(one + "<|im_end|>\n<|im_start|>user\n" + text[:3000] + "\nAnd what is this part about?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); two = say(more)
after = flat(first.state); print("lengths kept", [len(k.ids) for k in t.kept], "| leans on the newest:", first.shared is t.kept[-1].shared, "| same bits:", all(np.array_equal(a, b) for a, b in zip(before, after)), f"| own {first.own / 1e6:.0f} MB, shared {first.shared[0] / 1e6:.0f} MB")
print("the first answer again, from the bookmark:", say(ids) == one, "| the second again:", say(more) == two)
