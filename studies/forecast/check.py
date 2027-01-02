"""check.py [rule | VARIANT EVERY...]: is the result real? rule: the replay in C++ against a slow one in plain Python. VARIANT: the forecast read late by some tokens, and made only every so many tokens; a forecast that peeped would fall apart at once."""
import sys, os, numpy as np
from ceiling import run, pieces, kind_of, KIND, SLOTS, ENGINE, D
def slow(f, n, rule=ENGINE, score=None, warm=512, gb=4):
    r = np.load(f)["routes"][:n].astype(int); hl, w = (np.array(x, np.float32) for x in rule); q = 2.0 ** (-1 / hl); use = np.zeros((len(hl), 10240), np.float32); held, waits = set(), 0
    for t in range(n):
        now = {l * 256 + e for l in range(40) for e in r[t, l]}; waits += len(now - held) if t >= warm else 0; held |= now; use *= q[:, None].astype(np.float32); use[:, list(now)] += 1; v = w @ use if score is None else score[t]
        for c in range(3):
            mine = [e for e in held if KIND[e // 256] == c]; over = len(mine) - SLOTS[gb][c]
            if over > 0: held -= set(sorted((e for e in mine if e not in now), key=lambda e: v[e])[:over])
    return waits / (n - warm)
if __name__ == "__main__":
    fs = pieces()[-24:]
    if sys.argv[1] == "rule":
        for f in fs[:2]:
            r = np.ascontiguousarray(np.load(f)["routes"][:1200]); s = np.random.default_rng(0).random((1200, 10240), np.float32)
            print(kind_of(f), "rule: fast", round(run(r)[0], 3), "slow", round(slow(f, 1200), 3), "| scores at random: fast", round(run(r, score=s)[0], 3), "slow", round(slow(f, 1200, score=s), 3))
    else:
        import mlx.core as mx; from train import Forecast, judge
        net = Forecast(sys.argv[1]); net.load_weights(f"{D}/forecast-{sys.argv[1]}.npz"); net.eval(); mx.eval(net.parameters()); S = {f: judge(net, f) for f in fs[:8]}
        for late in (0, 1, 2, 4, 8, 32): print("late by", late, np.mean([run(f, score=np.ascontiguousarray(np.concatenate([np.repeat(s[:1], late, 0), s[:len(s) - late]])))[0] for f, s in S.items()]).round(2), flush=True)
        for k in map(int, sys.argv[2:]): print("made every", k, np.mean([run(f, score=np.ascontiguousarray(s[::k]), every=k)[0] for f, s in S.items()]).round(2), flush=True)
        print("pool of 3 and 6 GB:", *(np.mean([run(f, score=s, gb=g)[0] for f, s in S.items()]).round(2) for g in (3, 6)), "| the rule there:", *(np.mean([run(f, gb=g)[0] for f in S]).round(2) for g in (3, 4, 6)))
