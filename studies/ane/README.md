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

A layer takes about 19.5 ms for 512 tokens while a prompt is read, so there is room. Open: how much the GPU slows down beside it, what 8 bits do to the quality, about 1 GB of memory.
