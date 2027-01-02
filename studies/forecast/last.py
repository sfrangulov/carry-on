"""last.py: two more chances on texts that the model wrote itself. unasked: the forecast also brings experts that nobody has asked for. mixed: pieces of the model's own texts among those to learn from, judged on other questions."""
import sys, os, glob, shutil, numpy as np, mlx.core as mx
from ceiling import *
MS = lambda m, base: .165 * m[0] + .10 * max(0, m[0] + m[1] - base)   # a wait, a read more than the rule makes (studies/oracle, hint.py)
if sys.argv[1] == "unasked":
    from train import Forecast, judge
    net = Forecast("hidden", 192, .4); net.load_weights(f"{D}/forecast-hidden-192-.4.npz"); net.eval(); mx.eval(net.parameters()); own = pieces(D + "-own"); S = [judge(net, f) for f in own]; b = np.mean([run(f)[0] for f in own]); print(f"rule {b:.2f} waits, {MS((b, 0), b):.2f} ms of waiting")
    with ThreadPoolExecutor(6) as ex:
        for ahead, margin in ((0, 0), (2, 1), (4, .5), (4, 1), (4, 2), (8, .5), (8, 1), (16, .5)): m = np.mean(list(ex.map(lambda x: run(x[0], score=x[1], ahead=ahead, margin=margin), zip(own, S))), 0); print(f"unasked at most {ahead}, margin {margin}: waits {m[0]:.2f}, unasked {m[1]:.2f}, in vain {m[3]:.2f}, {MS(m, b):.2f} ms", flush=True)
else:   # a folder of links: learned from = the old ones + the model's own 0..11, judged on 12..19 (without Russian: its questions repeat)
    M = D + "-mixed"; shutil.rmtree(M, ignore_errors=True); os.makedirs(M); old, own = pieces(), pieces(D + "-own"); own = [f for f in own if kind_of(f) != "ownru"]
    for n, f in enumerate(own[:9] + old[:-24] + own[9:]): [os.symlink(x, f"{M}/{n:04d}-{kind_of(f)}{x[len(f) - 4:]}") for x in (f, f[:-4] + ".hidden.npy")]
    print(len(own) - 9, "pieces to judge:", [kind_of(f) for f in own[9:]], "| rule", round(np.mean([run(f)[0] for f in own[9:]]), 2), "| future", round(np.mean([run(f, future=1)[0] for f in own[9:]]), 2))
