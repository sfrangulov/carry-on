"""original.py: the 16-bit weights of Qwen4-35B-A3B that the study needs, by byte ranges at a pinned revision (Apache 2.0), into ~/.cache/carry-on/original: a file for the experts of each layer (1.6 GB each, 64 GB in all), then all other layers of the language model. Without the n-gram table (41 GB) and the eyes. Goes on where it was broken off."""
import sys, os, time; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import fetch
REPO = fetch.PARTS["head"][:2]; HOME = os.path.expanduser("~/.cache/carry-on/original"); FIRST = (20, 4, 35)
if __name__ == "__main__":
    os.makedirs(HOME, exist_ok=True)
    for l in (*FIRST, *(l for l in range(40) if l not in FIRST)): fetch.PARTS[f"{l:02d}"] = (*REPO, lambda k, l=l: k.startswith(f"model.language_model.layers.{l}.mlp.experts."), f"original/experts-{l:02d}.safetensors")
    fetch.PARTS["dense"] = (*REPO, lambda k: k.startswith(("model.language_model.", "lm_head.")) and ".mlp.experts." not in k and "ngram_embedding" not in k, "original/dense.safetensors")
    for w in [f"{l:02d}" for l in FIRST] + ["dense"] + [f"{l:02d}" for l in range(40) if l not in FIRST]:
        if not os.path.exists(os.path.expanduser(f"~/.cache/carry-on/{fetch.PARTS[w][3]}")): t = time.time(); fetch.fetch(w); print(f"   {time.time() - t:.0f} s", flush=True)
