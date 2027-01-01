# Our own kernels for reading, 2027-01-01

Can a prompt be processed quicker without changing a bit? M2 Pro, MLX 0.33.0. What is used lies in `rows.py`.

**Where the time goes.** For 2,048 tokens the experts of a layer take 28 ms at 3.65 TFLOPS. Rows that all go to one expert reach about 4.1 to 4.6 (`rates.py`). The rest is lost on short rows of tiles, on sorting and copying the tokens and on reading them again for every strip of weights.

**The experts** (`one.py`, one layer of a real text, table of tiles included).

| Tokens at once | MLX | Ours | Times | Same bits |
|---|---|---|---|---|
| 101 | 6.4 ms | 2.9 ms | 2.2 | 92.2%: MLX takes another kernel for so few rows |
| 300 | 6.3 ms | 5.3 ms | 1.18 | 100% |
| 512 | 9.1 ms | 7.7 ms | 1.17 | 100% |
| 1,000 | 15.4 ms | 13.4 ms | 1.15 | 100% |
| 2,048 | 28.2 ms | 24.3 ms | 1.16 | 100% |

**The four streams** (`streams.py`, 512 tokens, twice a layer). Mixing them in one pass: 2.37 to 2.10 ms, the same bits once every step is rounded as MLX rounds it. A kernel for adding the branch gave nothing.

**The whole** (`whole.py`, 4,096 tokens, 4 times each in turns, the same bits every time).

| Kernels | Best | Tokens per second | Times |
|---|---|---|---|
| MLX | 7.49 s | 547 | 1 |
| ours for the experts | 7.16 s | 572 | 1.05 |
| ours for the experts and the mixing | 7.06 s | 580 | 1.06 |

The peak of memory is 0.15 GB lower: the tokens are no longer copied.

**What did not work.**

- Tiles of 40, 48 and 64 rows: no better than 32 on real text.
- Two to eight simdgroups that share the rows: slower than one that fetches them itself.
- Weights unpacked by each lane on its own, without threadgroup memory: slower.
- The same kernel for the ordinary products (qkv, z, out, shared expert): MLX is 1.1 to 1.2 times quicker there.
- Loops the compiler does not unroll put the blocks into memory: 3 to 5 times slower than MLX. Without the empty barriers between the loads it stayed at 0.6 of MLX's speed.

**What is left.** The ordinary products already run at 4.5 to 4.8 TFLOPS. Most of a layer is such products, so other kernels can add little more.
