# What the weights themselves can give

Question: the model is ready and nobody will train it again on this Mac. Can its weights be packed so that the answers come closer to the original, or so that less has to be read from the SSD?

The judge is the original model in 16 bits, which runs here layer by layer (`lab.py`). Every packing reads the same texts beside it. KL says how far its forecast of the next token is from the original's: 0 is the same forecast. Three pieces of text per language, so a difference of a few percent means nothing.

## Results

| Pack | KL, Russian | English | code |
|---|---|---|---|
| in use until now: experts in 4 bits, common layers in 4 and 8 | 0.180 | 0.140 | 0.065 |
| `finer`: the same experts, 170 more small matrices in 8 bits, 0.2 GB more | 0.133 | 0.091 | 0.042 |
| `gsq`: trained experts of ISTA-DASLab, a third smaller, with the common layers of `finer` | 0.208 | 0.131 | 0.069 |
| trained experts with the old common layers | 0.260 | 0.169 | 0.085 |

Two things follow.

**The common layers cost more than the experts.** With the original common layers our experts alone give 0.090, 0.049 and 0.023. Every token passes through all the common layers but through only 8 experts of 256. The matrices a layer speaks with pay best: 168 MB in 8 bits bring most of the gain (`finer.py`).

**Experts in 2 and 3 bits are usable when they were trained for it.** Those of ISTA-DASLab (GSQ and RCO, arXiv 2604.18556 and 2605.00649, Apache 2.0) take 1.23 MB in place of 1.77. In the same 4 GB lie 3,164 experts in place of 2,260. A token of code needs 40 MB from the SSD in place of 94. Together with the finer common layers they are about as close to the original as the pack in use until now.

The layers of these experts have different sizes, so the pool is one block of memory in pages of 4,096 bytes with slots of three sizes (`carry.Pages`). The kernels read 2, 3 and 4 bits from it (`core/small.metal`). With the same experts the new pool gives the same bits as the old one (`tests/paged_test.py`).

## What gave nothing

| Idea | What came out |
|---|---|
| Common layers fitted to mend what the experts before them have spoilt (`common.py mend`) | 0.247, 0.175 and 0.097 in place of 0.261, 0.174 and 0.098: nearly nothing |
| The widest input matrices in 8 bits | 461 MB for less than the 168 MB of the outputs give |
| The shared expert in 8 bits on top of the rest | 42 MB, no gain beyond the spread |

## The files

| File | What it does |
|---|---|
| `original.py` | fetches the 16-bit weights, 64 GB, by byte ranges at a pinned revision |
| `calib.py` | fetches open texts: some to learn from, others to judge by; none of the benchmarks |
| `lab.py` | the original and any packing side by side |
| `how_packed.py`, `anatomy.py`, `groups.py` | how the experts were packed, what they have in common, which common layers spoil most |
| `listen.py`, `repack.py`, `try_layer.py`, `common.py` | other ways of packing to the same 4 bits |
| `gsq.py`, `gsq_lab.py` | the trained experts as plain numbers and their place in the lab |
| `finer.py`, `both.py`, `quarters.py` | which common layers deserve 8 bits; the two packs as built; in which layers the trained experts cost most |
| `small.mm`, `small_test.py` | the kernels for 2 and 3 bits: speed and right numbers |

The packs are built by `small.py` in the main folder. The 64 GB are needed only for the study, not for the packs.
