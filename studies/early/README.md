# The first two layers brought before the text comes, 2027-01-01

While an agent's command runs the SSD is idle. The experts of layers 0 and 1 could already be put where reading wants them (`early.py`). By calculation that saves at most 0.11 s of a turn.

One turn: 80 tokens written, a pause of 0.6 s, new tokens read, 50 tokens written. 4 GB pool, M2 Pro. Both ways in turns, the best of 3 for each piece of text, then the mean over the pieces (3 pieces, for 40 tokens 2). The results are the same to the bit.

| New tokens | Reading as now | Reading with the early load | The 50 tokens after it, now and early |
|---|---|---|---|
| 40 | 0.93 s | 0.98 s | 1.58 and 1.53 s |
| 300 | 1.55 s | 1.61 s | 1.59 and 1.64 s |
| 1,000 | 2.67 s | 2.48 s | 1.66 and 1.58 s |

Other programs were at work on this Mac, so single readings of 300 tokens took from 1.5 to 5.3 s. The differences above are smaller than that spread.

What does not depend on the noise: the early load throws 512 experts out of the pool. A message of up to 100 tokens is read from the pool and needs part of them back, 176 more reads from the SSD for 40 tokens. It also reads up to 0.9 GB after every answer, needed or not.

Not used: no gain that can be seen, a cost that is certain.
