# Can a forecast of the next hundred tokens keep better experts in the pool? 2027-01-02

The idea comes from [moe-expert-forecast](https://github.com/grdi1/moe-expert-forecast) (MIT): a small network reads the history of every expert and the model's own hidden row and says how often each expert will be needed over the next hundred tokens or so; the pool follows the forecast. There it gave 8% over a tuned rule. Here it is tried in a simulation, the engine is not touched.

What differs here: there a missing expert is computed by the processor and a swap is a decision of its own. Here the GPU reads experts only from the pool, so every missing one is brought in anyway. A forecast can help in two ways: **who leaves** and **who is brought before being asked for**.

## The bar, set before the first run

Pack `gsq`, pool of 4 GB (3,164 slots in three sizes, 31% of the experts). Judged on pieces of text that the network has not seen, four kinds: Russian, English, code, tool calls.

The network is compared with the best simple rule found with the same pieces to learn from, not only with the engine's present one (uses in the last 2, 20 and 200 tokens). The idea goes on to the engine only if all three hold:

1. experts waited for per token fall by at least 10% on average;
2. no kind of text gets worse;
3. the speed expected from it, by the measured speeds of pools of 3, 4 and 6 GB, rises by at least 5% after the network's own time.

The ceiling comes first: if a rule that knows the future does not reach 5%, nothing is trained.

## What came out

Traces: 160 pieces of 4,096 tokens (`../oracle/collect2.py`), 136 to learn from, 24 to judge; then 20 pieces of texts that the model wrote itself (`own.py`: answers to IFEval, HumanEval, tasks in Russian), which nothing was learned from. The replay (`sim.cpp`) gives the same counts as a slow one in plain Python (`check.py rule`).

Experts waited for per token, pool of 4 GB:

| Who chooses what leaves | The 24 pieces | The model's own texts |
|---|---|---|
| the engine's rule, 2/20/200 | 34.3 | 27.2 |
| the best of 90 other simple rules | 33.8 | 27.4 |
| weights by layer and a constant for each expert, learned | 32.6 | 26.9 |
| a network that sees the history of all experts | 27.2 | 25.6 |
| the same and the model's hidden row | 26.9 | 25.5 |
| the same and signs of a change of topic | 27.0 | 25.6 |
| the future known | 16.0 | 13.2 |

- On pieces from the sets it has learned from the forecast saves 21%. On the model's own texts, which are what the engine writes, 6%. So the network has partly learned the sets, not the model.
- With nine pieces of own texts added to the 136 it saves 17% on other questions of the same three benchmarks (28.4 to 23.6, only 6 pieces). Texts of the right kind matter more than the network: the author of the idea found the same.
- The hidden row adds 1% to the history, a change of topic nothing.
- Experts brought unasked save little: at best 24.8 waits for 1.9 unasked reads a token.
- The forecast may be 2 tokens late or made every 4th token and loses 1%, so it could run beside the GPU.
- Trained for 150 s instead of 20 the network gets worse: it learns the texts by heart. It now stops by pieces of its own.

Speed, estimated from pools of 3, 4 and 6 GB (0.15 to 0.19 ms a wait, 18.5 ms a token) and before the network's own time: +7% on the sets, +1.6% on own texts, +4% with own texts in the training, +19% if the future were known.

**Against the bar:** the first two conditions hold on the 24 pieces; on the model's own texts the first does not. The third holds only on the sets. The engine stays as it is. What could change this: a network taught on some hundreds of thousands of tokens that the model itself has written for its user, judged on later ones.

To repeat (an hour, 5 GB of disk): the texts of `../oracle/collect2.py` in `~/.cache/carry-on/oracle-texts`, then

```
D=~/.cache/carry-on/lab/forecast; mkdir -p $D
clang++ -O3 -march=native -std=c++20 -shared -fPIC -o $D/sim.dylib studies/forecast/sim.cpp
.venv/bin/python studies/forecast/kinds.py
.venv/bin/python studies/oracle/collect2.py $D 655360 hidden
.venv/bin/python studies/forecast/own.py $D-own && cp $D/sim.dylib $D/kinds.npz $D-own
cd studies/forecast; ../../.venv/bin/python base.py; ../../.venv/bin/python train.py $D 45 plain history:192:.4 hidden:192:.4 turn:192:.4
../../.venv/bin/python last.py unasked; ../../.venv/bin/python last.py mixed && cp $D/sim.dylib $D-mixed && JUDGE=6 ../../.venv/bin/python train.py $D-mixed 45 hidden:192:.4
```

Open sets, fetched on 2027-01-02: Vikhrmodels/GrandMaster-PRO-MAX @ de9cc765d834, OpenAssistant/oasst2 @ 179dd21fc551, glaiveai/glaive-function-calling-v2 @ e7f4b6456019 (all Apache 2.0), nvidia/OpenCodeInstruct @ 8f3ba5bafe4d (CC BY 4.0), part 0 of 50.
