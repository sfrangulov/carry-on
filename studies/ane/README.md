# The Neural Engine beside the GPU, 2026-12-31

One product of the model, 2,048 by 8,192 for 512 tokens, through Core ML 9.0 on an M2 Pro while the GPU was busy with the model (`ane.py`). The GPU alone needs 3.5 ms for it.

| Weights | Asked to run on | Best, ms | Power of the Neural Engine |
|---|---|---|---|
| 16 bits | Neural Engine | 4.4 | 2.1 W |
| 16 bits | CPU | 5.2 | 0 |
| 4 bits in blocks of 64 | Neural Engine | 5.0 | 0: Core ML gave the work to the CPU |
| 4 bits in blocks of 64 | CPU | 4.9 | 0 |

So it can work beside the GPU, with weights of 16 bits at four times the memory. One run, not a quiet Mac.

## 8 bits, 2027-01-01

The first run had left out 8 bits with one scale for an output row, the form that oMLX uses for this model (pull request 6808). The Neural Engine does take it. The Mac was busy with other work, so the times are upper limits. 12,288 outputs are both products at the door of a recurrent layer, qkv and z.

| Weights | Asked to run on | 8,192 outputs: best, median | 12,288 outputs: best, median | Ran on the Neural Engine |
|---|---|---|---|---|
| 16 bits | Neural Engine | 4.6, 6.3 ms | 6.0, 8.1 ms | yes |
| 8 bits, a scale per row | Neural Engine | 4.0, 4.4 ms | 6.2, 8.1 ms | yes, 0.8 to 3.1 W |
| 4 bits in blocks of 64 | Neural Engine | 5.3, 6.2 ms | 7.6, 8.9 ms | no, the CPU |

A layer takes about 19.5 ms for 512 tokens while a prompt is read, so there is room.

**Does the GPU slow down beside it?** (`beside.py`, 2,048 tokens read, 4 times each, in turns.) Not at the share of the time that reading would ask for.

| Neural Engine at work | Reading, best | Its product | Power of the Neural Engine |
|---|---|---|---|
| no | 4.12 s | | 0 |
| 40% of the time | 4.08 s | 7.0 ms | 0.9 W |
| without a pause | 4.32 s | 7.3 ms | 2.5 W |

**What do 8 bits do to the quality?** (`quality.py`, the GPU reads with such weights, 2,499 tokens, compared with float32.) Little on these two texts. No tasks were run. The oMLX notes report broken ordering and format tasks for a 27B model when part of qkv went to the Neural Engine.

| Text | Weights at the door | KL mean | Same first choice | Loss against float32 |
|---|---|---|---|---|
| C++ code | 4 bits, as now | 0.0114 | 95.5% | -0.0024 +- 0.0035 |
| | 8 bits: z | 0.0114 | 95.6% | -0.0052 +- 0.0035 |
| | 8 bits: qkv and z | 0.0144 | 94.9% | -0.0006 +- 0.0039 |
| Russian | 4 bits, as now | 0.0228 | 94.3% | +0.0137 +- 0.0052 |
| | 8 bits: z | 0.0225 | 93.7% | +0.0088 +- 0.0055 |
| | 8 bits: qkv and z | 0.0234 | 93.7% | +0.0064 +- 0.0056 |

**How much is there to win?** (`bound.py`, 4,096 tokens, 3 times each, in turns.) The results of these products are kept and handed over ready, as the Neural Engine would do at best. Reading takes 6.63 s in place of 7.98 s: 1.20 times quicker, the same bits. Handing the numbers over between the GPU and the Neural Engine is not in it, so the real gain would be smaller.

Not built: at most 1.2 times quicker for 0.75 GB of memory, an interface of Apple's that the engine does not need today and results that are not the same. Worth another look on a Mac with memory to spare.
