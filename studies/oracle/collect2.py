"""collect2.py OUT TOKENS FEATURES [KINDS]: as collect.py, over open sets of talks in the model's own chat format (~/.cache/dream-engine/oracle-texts, see SOURCES.md).
FEATURES, by commas: none; hidden: the last row before the words; streams: the four streams it comes from; 4, 14...: what enters the router of that layer. Every one a file of its own, so that training can map it."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import ast, glob, gzip, json, os, random, time, numpy as np, mlx.core as mx, pyarrow.parquet as pq, dream
from transformers import AutoTokenizer
out, N, feats = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","); only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None; P = 4096; T = os.path.expanduser("~/.cache/dream-engine/oracle-texts"); os.makedirs(out, exist_ok=True)
def chats():
    rnd = random.Random(0); res = {k: [] for k in ("ru", "en", "code", "tools")}
    for r in pq.read_table(f"{T}/GrandMaster-PRO-MAX/data/test-00000-of-00001.parquet", columns=["conversation", "answer_lang"]).to_pylist():
        if r["answer_lang"] == "ru":
            c = r["conversation"]; c = c if isinstance(c, list) else ast.literal_eval(c); res["ru"].append([{"role": m["role"], "content": m["content"]} for m in c])
    for l in gzip.open(f"{T}/oasst2/2023-11-05_oasst2_ready.trees.jsonl.gz", "rt"):
        m = json.loads(l)["prompt"]; talk = []
        while m: talk.append({"role": "user" if m["role"] == "prompter" else "assistant", "content": m["text"]}); lang = m["lang"]; m = max(m["replies"], key=lambda x: -(x.get("rank") or 0), default=None)
        if len(talk) > 1 and lang in ("ru", "en"): res[lang].append(talk[:len(talk) // 2 * 2])
    for r in next(pq.ParquetFile(f"{T}/OpenCodeInstruct/data/train-00000-of-00050.parquet").iter_batches(3000, columns=["input", "output"])).to_pylist(): res["code"].append([{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}])
    raw = open(f"{T}/glaive-function-calling-v2/glaive-function-calling-v2.json").read(12_000_000); raw = json.loads(raw[:raw.rindex("},")] + "}]")
    for r in raw:
        talk = [{"role": "system", "content": r["system"].removeprefix("SYSTEM: ")}]
        for part in r["chat"].replace("<|endoftext|>", "").split("\n\n\n"):
            for tag, role in (("USER: ", "user"), ("ASSISTANT: ", "assistant"), ("FUNCTION RESPONSE: ", "tool")):
                if part.strip().startswith(tag): talk.append({"role": role, "content": part.strip()[len(tag):]})
        if len(talk) > 2 and talk[1]["role"] == "user": res["tools"].append(talk)
    for v in res.values(): rnd.shuffle(v)
    return res
if __name__ == "__main__":
    e = dream.Engine(gb=2.0); tok = AutoTokenizer.from_pretrained(e.model_path); got, keep, routes, x = 0, e.pool.keep, {}, {}; mid = [int(f) for f in feats if f.isdigit()]
    e.pool.keep = lambda layer, s: (routes.__setitem__(layer, np.sort(s, 1).astype(np.uint8)), keep(layer, s))[1]
    class Spy(dream.nn.Module):
        def __init__(s, g, i): super().__init__(); s.g, s.i = g, i
        def __call__(s, v): x.setdefault(s.i, []).append(v.reshape(-1, 2048)); return s.g(v)
    for i in mid: e.layers[i].mlp.gate = Spy(e.layers[i].mlp.gate, i)
    def pieces():
        its = {}
        for k, talks in chats().items():
            if only and k not in only: continue
            def it(talks=talks):
                buf = []
                for t in talks:
                    try: buf += tok.encode(tok.apply_chat_template(t, tokenize=False, enable_thinking=False), add_special_tokens=False)
                    except Exception: continue   # roles in an order the template refuses
                    while len(buf) >= P: yield buf[:P]; buf = buf[P:]
            its[k] = it()
        n = 0
        while its:
            for k in list(its):
                ids = next(its[k], None)
                if ids is None: del its[k]
                else: yield k, n, ids; n += 1
    for k, n, ids in pieces():
        if got >= N: break
        f = f"{out}/{n:04d}-{k}"; got += P
        if os.path.exists(f + ".npz"): continue
        x.clear(); last = {}; t = time.time(); e.read(ids, e.fresh(), lambda i, h: last.update(h=h) if i == 39 else None); h = last["h"]; have = {str(i): mx.concatenate(x[i]) for i in mid}
        if "streams" in feats: have["streams"] = h[0]
        if "hidden" in feats: have["hidden"] = mx.concatenate([e.mixer(h[:, a:a + 512]) for a in range(0, P, 512)], axis=1)[0]
        for name, v in have.items(): np.save(f"{f}.{name}.npy", np.array(v.astype(mx.float16).view(mx.uint16)))
        np.savez(f + ".part.npz", ids=np.array(ids, np.int32), routes=np.stack([routes[i] for i in range(40)], 1)); os.rename(f + ".part.npz", f + ".npz"); print(n, k, f"{P / (time.time() - t):.0f} tok/s", flush=True)
