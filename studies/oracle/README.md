# Can a small network know the experts ahead? 2026-12-31

While the GPU works on a pass the SSD has little to do. If the names of the next experts were known, it could fetch them for free. Two networks were trained for that. Neither pays, so the engine does without them.

**1. The oracle: which experts will the next token ask for?** Learned from 67 pieces of 4,096 tokens (answers, a book, library code, Russian and English talks, tasks in code, tool calls), judged on pieces it had not seen, only by experts that the pool does not hold.

- Named 40 experts it catches about 26% of the missing ones, named 80 about 35%, at best 49% (one text). Hidden rows of the model, the four streams or the last four tokens add nothing within the same training time: the last token and the last experts say it all.
- More texts help (0.33 to 0.40 on 80 names from 19 thousand to 76 thousand tokens), but see the ceiling below.

**The ceiling, measured in the engine** (`hint.py`, task `ru`, 160 tokens, 4 GB, mains power, two runs each, the text always the same). The future was written down by a first run and given back as hints:

| Hints | tok/s |
|---|---|
| none | 40.9 and 43.6; 40.0 and 44.9 |
| every missing expert, no wrong names | 53.7 and 53.1 |
| half of the missing ones, no wrong names | 46.6 and 46.2 |
| 30% of them among 20 names | 44.6 and 44.3 |
| 30% of them among 40 names | 42.0 and 42.0 |
| 40% of them among 80 names | 38.0 and 38.1 |

The first run without hints is always slower: the pool still holds what reading left there. So even a guess that is never wrong gives about 22%, and one as good as the network gives nothing: the reads it wastes cost what the right ones bring.

**2. The doorkeeper: who should leave the pool?** With 2,260 slots the engine's rule (uses in the last 2, 20 and 200 tokens) reads 47.0 experts a token; a rule that knows the future 23.8. Learned from the same texts: weights by layer 45.9, with a network of 128 numbers 46.5. Other half-lives by hand: 47.9 to 50.2. Two per cent are not worth the code.

Files: `collect.py`, `collect2.py` (data), `train.py`, `train2.py`, `train3.py` (oracle), `leave.py`, `porter.py` (doorkeeper), `hint.py` with `hint.patch` (ceiling).
