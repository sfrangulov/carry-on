# What the weights themselves can give

Question: the model is ready and nobody will train it again on this Mac. Can its weights be packed so that the answers come closer to the original, or so that less has to be read from the SSD?

The judge is the original model in 16 bits, which runs here layer by layer (`lab.py`). Every packing reads the same texts beside it. KL says how far its forecast of the next token is from the original's: 0 is the same forecast. The exam is 28 pieces of open text of 1,024 tokens: Kazakh, Russian, English, thoughts, instructions, code and calls of tools, three to five pieces of each.

## Results

**Table 1.** Distance from the original, KL, 28 pieces. The last column compares each pack with the one in use until now, piece by piece: under 1 is nearer to the original (geometric mean, 95% interval by resampling the pieces)

| Pack | Kazakh | Russian | English | thoughts | instructions | code | tools | all | against the pack until now |
|---|---|---|---|---|---|---|---|---|---|
| `4bit-fine`, in use until now: experts in 4 bits, common layers in 4 and 8 | 0.168 | 0.192 | 0.127 | 0.260 | 0.104 | 0.079 | 0.754 | 0.223 | 1 |
| `4bit-finer`: the same experts, 170 more small matrices in 8 bits, 0.2 GB more | 0.119 | 0.131 | 0.081 | 0.221 | 0.065 | 0.052 | 0.619 | 0.169 | 0.69 (0.65 to 0.72) |
| `gsq`: trained experts of ISTA-DASLab, a third smaller, with the common layers of `4bit-finer` | 0.227 | 0.209 | 0.128 | 0.259 | 0.103 | 0.101 | 0.776 | 0.242 | 1.07 (0.99 to 1.16) |
| blend: trained experts in layers 10 to 29, ours in the others, the same common layers | 0.150 | 0.171 | 0.104 | 0.226 | 0.092 | 0.077 | 0.660 | 0.196 | 0.86 (0.81 to 0.91) |

The first 14 pieces served to choose the layers of the blend, the other 14 were looked at only afterwards. Both halves give the same ratios to within 0.01.

Three things follow.

**The common layers cost more than the experts.** On the three texts of the first round the 4-bit experts alone, with the original common layers, gave 0.090 in Russian, 0.049 in English and 0.023 in code; the whole pack 0.180, 0.140 and 0.065. Every token passes through all the common layers but through only 8 experts of 256. The matrices a layer speaks with pay best: 168 MB in 8 bits bring most of the gain (`finer.py`).

**Experts in 2 and 3 bits are usable when they were trained for it.** Those of ISTA-DASLab (GSQ and RCO, arXiv 2604.18556 and 2605.00649, Apache 2.0) take 1.23 MB in place of 1.77. In the same 4 GB lie 3,164 experts in place of 2,260. A token of code needs 40 MB from the SSD in place of 94. They are weaker in Kazakh (by a third, on every piece) and in code. With the finer common layers the whole pack is about as near to the original as the one in use until now.

**The first and the last layers want the better experts.** Table 2 puts the trained experts into ten layers at a time. In the first ten and the last ten they cost about twice as much as in the middle.

**Table 2.** Trained experts in some layers only, ours in the rest, common layers of `4bit-finer`, the first 14 pieces

| Trained experts in layers | KL, all pieces | Same first choice as the original |
|---|---|---|
| none | 0.184 | 87.7% |
| 0 to 9 | 0.206 | 87.1% |
| 10 to 19 | 0.193 | 87.6% |
| 20 to 29 | 0.193 | 87.4% |
| 30 to 39 | 0.204 | 86.5% |
| 10 to 29 | 0.212 | 86.9% |
| 0 to 19 | 0.227 | 86.5% |
| 0 to 29 | 0.248 | 86.0% |
| all | 0.262 | 85.2% |

The layers of the trained experts have different sizes, so the pool is one block of memory in pages of 4,096 bytes with slots of three sizes (`carry.Pages`). The kernels read 2, 3 and 4 bits from it (`core/small.metal`). With the same experts the new pool gives the same bits as the old one (`tests/paged_test.py`).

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
| `finer.py`, `both.py`, `quarters.py`, `by_kind.py` | which common layers deserve 8 bits; the packs as built; in which layers the trained experts cost most; the tables by kind of text |
| `small.mm`, `small_test.py` | the kernels for 2 and 3 bits: speed and right numbers |

The packs are built by `small.py` in the main folder. The 64 GB are needed only for the study, not for the packs.
