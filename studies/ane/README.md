# The Neural Engine beside the GPU, 2026-12-31

One product of the model, 2,048 by 8,192 for 512 tokens, through Core ML 9.0 on an M2 Pro while the GPU was busy with the model (`ane.py`). The GPU alone needs 3.5 ms for it.

| Weights | Asked to run on | Best, ms | Power of the Neural Engine |
|---|---|---|---|
| 16 bits | Neural Engine | 4.4 | 2.1 W |
| 16 bits | CPU | 5.2 | 0 |
| 4 bits in blocks of 64 | Neural Engine | 5.0 | 0: Core ML gave the work to the CPU |
| 4 bits in blocks of 64 | CPU | 4.9 | 0 |

So it can work beside the GPU, but only with weights of 16 bits, four times the memory. Memory is what this engine is short of. Not used. One run, not a quiet Mac: good enough to say no, not to quote.
