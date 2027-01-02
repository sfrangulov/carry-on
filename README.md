# Carry-on: running the Qwen4-35B-A3B language model on a computer with 16 GB of memory

S. Frangulov. Idea: S. Frangulov and Claude (Anthropic). Version of 2 January 2027. Code: [github.com/sfrangulov/carry-on](https://github.com/sfrangulov/carry-on), MIT licence. DOI: [10.5281/zenodo.25845997](https://doi.org/10.5281/zenodo.25845997). По-русски: [README.ru.md](README.ru.md).

*Installation and use are described in [Appendix A](#appendix-a-installation-and-use), the way to repeat the measurements in [Appendix B](#appendix-b-repeating-the-measurements).*

## Abstract

This work studies how mixture-of-experts language models can run on personal computers whose memory is smaller than the weights of the model. The aim is to run Qwen4-35B-A3B (32.2 GB in 4 bits) on an Apple M2 Pro with 16 GB of unified memory without skipping experts or changing the result of the computation. A dedicated engine is proposed. Frequently used experts stay in a pool of limited size, the others are read from the SSD during the pass. The GPU receives one sequence of commands for the whole pass and keeps computing while data arrive. Speculative decoding speeds up generation further. With a 4 GB pool and experts in 4 bits the engine takes 6.0 GB of memory and generates 36 to 46 tokens per second. With published experts trained for 2 and 3 bits [22, 23] it takes 6.2 GB and generates 51 to 60. On the same computer llama.cpp reached 7 to 9 tokens per second. For any pool size and any order of loading the results are identical to the bit. On 1,514 questions of five benchmarks, two of them in Russian, the pack with trained experts solved 1.5 percentage points more than the one with 4-bit experts (95% interval -0.2 to +3.1), so a loss of more than half a point is unlikely. Its forecasts are about as near to those of the 16-bit original, in Kazakh a third farther. All measurements were made on one computer.

**Keywords:** large language models, mixture of experts, limited memory, weight offloading to SSD, speculative decoding, quantization, Apple Silicon, Metal.

## 1. Introduction

### 1.1. Problem

In mixture-of-experts models [1] only a small part of the weights takes part in the computation of each token. Qwen4-35B-A3B [2] has 40 layers of 256 experts, 10,240 experts in all. One token uses 8 experts in each layer, 320 in total. In 4 bits these take 0.57 GB of 18.1 GB. A personal computer can handle this amount of computation, but the full set of weights does not fit in 16 GB.

Reading the required experts from storage is not enough by itself. At the measured SSD speed of 6.6 GB/s reading 0.57 GB takes about 86 ms, which limits generation to 12 tokens per second before any computation is counted. The number of reads therefore has to be reduced and the remaining reads have to overlap with computation.

### 1.2. Existing solutions

Running models larger than main memory by loading weights from flash memory on demand is studied in [3]. Among open engines, llama.cpp [4] (the CPU computes the experts, some of them are kept in a cache) and mlx-vlm [5] (the `moe_offload` mode) offer similar features. Both were measured on the computer used here and generate fewer than 10 tokens per second (Section 3.2).

Several works published in 2026 are close to this one. An extension of the Strata engine [15] (DGX Spark, 128 GB) reads missing experts from the SSD directly into memory that the GPU can access. Meanwhile the GPU computes the experts already in memory and the answers do not change. DeepInfer-Mac [16] works in a similar way on Apple Silicon. The streamlx engine [18] for Apple Silicon overlaps reading with computation and preserves the answers of the original model. The overlap was also added to oMLX [19]. Edge0 [17] runs a 35B-class model from the SSD, some of its experiments were made on an M2 with 16 GB. It replaces the usual choice of experts by a trained predictor, so its answers differ from those of the original model. The speed of these engines was not measured in this work.

To start reading early, engines usually predict which experts the next layer will choose by applying the router of that layer to the current state [15, 20]. In [21] the predicted experts are also computed in place of the chosen ones. In Carry-on the GPU computes the next layer itself without the missing expert and then discards the result (Section 2.3, item 3). This technique was not found in the works listed, but the review does not claim to be complete. The two ways of prediction were not compared.

### 1.3. Aim and contributions

The aim is a generation speed sufficient for dialogue and for a software agent, with exact computation and with memory left for other programs. The main results are:

1. An engine architecture in which reading experts from the SSD overlaps with GPU computation within one sequence of commands (Section 2.3).
2. A comparison with two open engines on one computer, a verification of exactness and measurements on long contexts (Sections 3.1–3.6).
3. An estimate of how the quantization of separate groups of layers affects perplexity and task benchmarks (Sections 3.4 and 3.5).
4. A list of techniques that were tested and brought no gain (Section 3.7).
5. A pool and kernels for experts of 2, 3 and 4 bits side by side and a comparison of several packs with the 16-bit original (Section 3.9).

## 2. Materials and methods

### 2.1. Model

The text part of Qwen4-35B-A3B is studied: 40 layers, hidden size 2,048, a vocabulary of 248,320 tokens. 30 layers use a recurrent mechanism of linear complexity, 10 layers use sparse attention. The model includes an n-gram table and a multi-token prediction module (MTP, see [6]). Table 1 shows where the weights are kept.

**Table 1.** Placement of the weights

| Component | Size | Location |
|---|---|---|
| Experts in 4 bits, 10,240 of 1.77 MB | 18.1 GB | SSD, a part in a pool of 1.4 to 8 GB |
| or trained experts in 2 and 3 bits, 1.23 MB on average (Section 3.9) | 12.6 GB | the same |
| N-gram table | 11.5 GB | SSD, 16 rows are read per token |
| Common layers | 1.5 GB, with the trained experts 1.7 GB | memory |
| MTP module, 64 of 256 experts | 0.14 GB | memory |

### 2.2. Hardware and software

Apple M2 Pro (12 CPU cores, 19 GPU cores), 16 GB of unified memory, macOS 26.7.1 (27.3.1 for Section 3.9), mains power. Python 3.13, MLX 0.33.0, mlx-vlm 0.8.6, transformers 5.27.1, llama.cpp 1.2.0. Power was measured with macmon and covers the whole chip without the SSD.

### 2.3. Generation

Below, a *pass* is one computation of the model for a group of 1 to 8 tokens. A *miss* is a request for an expert that is not in the pool. Generation is done by a Metal core of about 600 lines.

1. **Pool of experts.** The pool keeps the experts requested most often during the last 2, 20 and 200 tokens. The SSD writes directly into memory that the GPU can read, without an intermediate copy. MLX and the generating core use one and the same Metal buffer for it. Two buffers over the same memory are counted twice by the graphics driver: 12.7 GB in place of 7.4, which left the windows of other programs short of graphics memory.
2. **One sequence of commands per pass.** Control does not return to the CPU between layers. The GPU writes down the numbers of the experts it needs and waits for a flag in shared memory. The commands of the next pass are prepared during the current one.
3. **Overlap of reading and computation.** While a missing expert is being read, the GPU computes the other experts of the layer. It then computes one following layer in advance without the missing expert to learn which experts will be needed next. This preliminary result is discarded and does not affect the answer.
4. **Reading threads that stay active.** Reading an expert takes 0.5 ms, waking a thread another 0.2 ms. Three reading threads therefore do not sleep during generation.
5. **Speculative decoding** [7]. The MTP module proposes up to two tokens if their estimated probability is at least 0.5. Proposals also come from continuations that followed the same three tokens earlier in the text. The main model verifies every proposal, so the distribution of the answers does not change.
6. **Coupled random choice.** At a non-zero temperature the MTP module and the main model use the same random number, fixed for each position of the text. Proposals are accepted more often and the distribution remains that of the main model.
7. **Weights read once per pass.** Four neighbouring tokens make 32 requests for experts per layer, on average for 19 different experts. The weights of each expert are read from memory once for all tokens.
8. **float16 in place of bfloat16.** The M2 Pro has no hardware support for bfloat16. The scales of the experts can be represented in float16 without loss.

### 2.4. Processing of the prompt

The prompt is processed by MLX with additional kernels. Layers are loaded from the SSD one after another while the previous layer is computed: first the experts chosen by the router, then the others in order of importance. Attention and recurrent layers work on 512 tokens at a time, experts on 2,048. The experts have a kernel of their own (`rows.py`): it takes 32 tokens of one expert at a time where MLX takes 16, reads them without copying and computes both input matrices of the expert together with the activation. The results are the same to the bit. In sparse attention every token refers to 512 blocks of 4 tokens. Eight heads with common keys and values are computed together. Texts longer than 8,192 tokens are processed in parts of that size. The rows of the n-gram table, 16 per token, are read by separate system calls in 32 threads: in a mapped file the threads wait for each other at every page.

The state of a conversation is held in memory once and shared by MLX and the generating core. For long texts it is saved to disk, so only new text is processed when a conversation continues.

### 2.5. Quantization

The original build uses 4 bits for all layers except the router. In the working version the hyper-connections, the token embeddings and the keys and values of the n-gram table use 8 bits. These layers come from the Unsloth build [8]. The groups were chosen by perplexity on two texts and verified on three others (Section 3.4). This pack is called `4bit-fine` below. Since 2 January 2027 the default is the pack `gsq`, in which the experts are replaced by those of ISTA-DASLab, trained for 2 and 3 bits [22, 23]. 170 more small matrices of the common layers use 8 bits there (Section 3.9).

### 2.6. Choice of the token

The reasoning of the model is generated at temperature 1.0, top_p 0.95 and top_k 20, the answer after it at 0.7, 0.8 and 20. The authors of the model recommend these values.

Qwen4 inserts Chinese and Korean words into Russian text. This is reported for 16-bit weights in other engines as well [9]. In the chat and the server the logit of a token with such characters is lowered by 4 if the previous token has none. The rule does not apply when the question is in one of these languages or concerns them.

The model also goes on in Latin letters in the middle of a Russian word («клетокcalled»). A token that begins with a Latin letter is therefore lowered by 4 in the same way if the previous token ends with two Russian letters. Letters that stand one by one, as in the regular expression `[а-яa-z]`, are left alone and so are pairs that already stand in the conversation. On 30 questions written after the rule, three answers to each, the number of words with mixed letters fell from 22 in 13,483 words to 12 in 13,516. Seven answers were mended and none got worse (`studies/slips_open.py`). The bar set beforehand, half as many such words, was missed by one word. The rule is on all the same because no answer got worse and the speed did not change. The `--no-whole-words` option switches it off. Words that begin in Latin letters are not caught. A temperature of 0.3 or min_p 0.1 did not help: 23 answers of 160 had mixed words with either and with the usual values.

The `--foreign` option switches the first rule off. All measurements of speed and quality were made without them.

### 2.7. Approximate mode

In the `--quick` mode a missing expert is skipped if the square root of the sum of the squared mixture weights skipped in the layer does not exceed 0.09. The answer then depends on the contents of the pool. The mode is therefore not considered equivalent to the exact one, is off by default and is reported separately.

### 2.8. Measurement procedure

**Speed.** Deterministic choice of the token, no reasoning, answers of 200 tokens. The engines ran one at a time. Runs during which other processes used more than 1.5 CPU cores were discarded and repeated. Spec-Bench [10] was used in addition: 65 questions of 13 kinds, answers of 128 tokens, two runs.

**Exactness.** Bitwise comparison under different loading conditions and the Kullback-Leibler divergence (KL) between the distribution of the next token and the one computed with the same weights in float32.

**Perplexity.** The text is divided into fragments of 1,024 tokens and the second half of each is scored. Lower is better.

**Tasks.** HumanEval [11] (164 tasks), the first 100 questions of GSM8K [12] and the first 200 prompts of IFEval [13]. Deterministic choice of the token, no reasoning. 95% Wilson confidence intervals are given. Variants were compared on the same tasks with the exact McNemar test. The IFEval judge has a random component. Its seed is fixed, another seed shifts a count by one or two. Two benchmarks in Russian were added for Section 3.9: MGSM [24], all 250 questions of school maths translated by people; Global-MMLU [25], 800 questions on 35 subjects with four answers to choose from. In the second the model is asked for one letter. Where it began to reason instead (11 to 16% of the questions), it was asked again with the answer begun for it.

**Closeness to the original.** The 16-bit model runs layer by layer beside the quantized ones on the same texts (`studies/weights`). KL between the distributions of the next token is averaged over pieces of 1,024 tokens of open text in Kazakh, Russian and English, of thoughts, instructions, code and tool calls.

## 3. Results

### 3.1. Exactness

**Table 2.** Verification of exactness

| Check | Result |
|---|---|
| Passes of 1 to 8 tokens, experts loaded in time or late, 0, 1 and 2 layers computed in advance | identical to the bit |
| Pool of 3 and 5 GB, size changed during an answer | identical to the bit |
| Generation of 100 tokens, KL from float32 | 0.018 for the core, 0.015 for MLX |
| Loss on 900 tokens of text and of code, core minus MLX | -0.003 +- 0.009 and -0.006 +- 0.004 |
| Processing of 2,499 tokens of code, KL from float32 | 0.0053, for bfloat16 0.0111 |

The value after +- is the standard error. The core and MLX choose the same next token in 93–97% of cases. The differences are explained by the precision of float16: compared with float32 both are of similar accuracy.

### 3.2. Speed and energy

**Table 3.** Generation speed, tokens per second

| Engine | Russian text | Code | Edit of code | After a prompt of 6,165 tokens | Energy, J per token | Memory |
|---|---|---|---|---|---|---|
| Carry-on, 4 GB pool (default) | 43.5 | 38.2 | 39.2 | 31.2 | 0.42–0.89 | 5.8 GB |
| Carry-on, 6 GB pool | 52.8 | 50.6 | 59.8 | 39.4 | 0.35–0.75 | 7.8 GB |
| Carry-on, 8 GB pool | 56.6 | 58.9 | 76.9 | 46.3 | 0.31–0.49 | 9.7 GB |
| llama.cpp (`--cpu-moe --no-repack --moe-cache-mib 3815`) | 8.8 | 7.5 | 6.6 | 7.9 | 0.59–0.76 | 4.5 GB, 6.4 GB with file pages |
| mlx-vlm, `moe_offload`, 4 GB | 7.6 | 5.5 | 4.6 | no data | 1.26–1.98 | 7.1 GB |

With comparable memory Carry-on is 4 to 6 times faster than llama.cpp. For mlx-vlm the n-gram table was moved to disk because it runs out of memory otherwise. Its speed on the long prompt could not be measured without disturbance. The other engines were run once and only with a cache of about 4 GB. The table was obtained with the original weights. The new weights did not change the speed: 42.8 and 43.0 tokens per second before, 44.6 and 42.7 after on Russian text, 35.0 and 34.9 before, 36.1 and 36.0 after on code. Memory grew by 0.17 GB.

**Table 4.** Spec-Bench, tokens per second

| Mode | Run 1 | Run 2 | Range over the kinds of questions |
|---|---|---|---|
| Exact, 8 GB | 54.3 | 55.1 | 48–66 |
| Exact, 4 GB | 33.5 | 33.6 | 27–41 |
| Approximate, 4 GB | 38.4 | 38.9 | 34–45 |

In the exact mode all 65 answers were identical character by character in both runs and with both pool sizes. In the approximate mode 14 of 65 answers were the same in two runs. The first token of an answer to a short question appears after about 1.3 s.

### 3.3. Contribution of separate techniques

The values of Table 5 were obtained at different stages of development. They show the order of magnitude of each effect and cannot be added up.

**Table 5.** Effect of separate decisions

| Decision | Quantity | Before | After |
|---|---|---|---|
| Requests over 2, 20 and 200 tokens in place of least recently used eviction | reads from the SSD | 100% | 85% |
| Commands prepared during the previous pass | CPU work per pass | 0.95 ms | 0.06 ms |
| One layer computed in advance | Russian text, tokens per second | 39.3 | 44.3 |
| | code, tokens per second | 28.4 | 34.5 |
| | energy per token, Russian text | 0.49 J | 0.56 J |
| Weights read once and loops unrolled | pass of 4 tokens | 36 ms | 29 ms |
| MTP chooses among 65,536 frequent tokens in place of the whole vocabulary | one proposal | 2.5 ms | 1.0 ms |
| Coupled random choice | speed at a non-zero temperature | 100% | 102–108% |
| New procedure for choosing a token | choice of one token | 1.5 ms | 0.3 ms |
| float16 in place of bfloat16 | time of products with expert matrices | 100% | 69% |
| 8 attention heads computed together | attention layer after 61,000 tokens | 76 ms | 15 ms |
| One copy of the conversation state | memory at 61,000 tokens, 2 GB pool | 8.1 GB | 6.0 GB |
| Processing in parts of 8,192 tokens | memory at 61,000 tokens | 8.9 GB | 6.8 GB |
| Own kernels for the experts and for the mixing of the four streams in processing | 4,096 tokens of code, tokens per second | 547 | 580 |
| Rows of the n-gram table read by `pread` in place of a mapped file | 2,048 tokens of a text not read before, tokens per second | 498 | 553 |
| Of the index keys of single tokens only those of the unfinished block of 4 are kept | conversation state, bytes per token | 23,680 | 21,120 |

Enlarging the pool from 4 to 8 GB reduces the number of misses about threefold. A 10 GB pool was slower than 8 GB because the operating system ran short of memory.

### 3.4. Quantization and perplexity

**Table 6.** Perplexity

| Text | Purpose | 4 bits | Mixed 4 and 8 bits | Unsloth UD-IQ4_XS in llama.cpp |
|---|---|---|---|---|
| Russian, article on Baikal, 6 fragments | choice of layers | 7.21 | 5.96 | 5.72 |
| Python, 6 fragments | choice of layers | 1.607 | 1.477 | 1.450 |
| Russian, article on tea, 5 fragments | verification | 9.20 | 7.38 | |
| English, article on lighthouses, 5 fragments | verification | 8.14 | 6.84 | |
| Python, 5 fragments | verification | 1.826 | 1.591 | |
| Russian, article on tea, fixed revision, 5 fragments | repetition | 11.33 | 9.17 | |
| English, article on lighthouses, fixed revision, 4 fragments | repetition | 9.93 | 8.19 | |

On the verification texts perplexity fell by 13–20%. The repetition uses the same articles at fixed revisions, which `studies/weights_texts.py` downloads. Their text was extracted in another way, so the absolute values differ, while the drop is close: 19% and 18%. The result on Python was reproduced exactly. With the original weights the independent implementation in mlx-vlm gave 8.18 on three fragments of the first text and Carry-on 8.33. The high perplexity therefore comes from the weights and not from an error in the engine.

**Table 7.** Separate groups of layers moved to 8 bits, Russian text, 3 fragments, initial value 8.33

| Group of layers | Perplexity | Additional memory |
|---|---|---|
| Hyper-connections | 6.91 | 0.17 GB |
| Attention and recurrent layers | 7.55 | 0.65 GB |
| Keys and values of the n-gram table | 8.21 | 0.01 GB |
| Output matrix | 8.22 | 0.25 GB |
| Token embeddings | 8.24 | none, read from disk |
| Router without compression | 8.36 | 0.02 GB |
| Shared expert | 8.48 | 0.06 GB |
| All groups | 6.66 | 1.17 GB |

Most of the gain comes from the hyper-connections. Moving all groups would improve the first text of Table 6 only from 5.96 to 5.87 for another 1 GB of memory.

The share of Russian words that mix Cyrillic and Latin letters changed together with perplexity. At temperature 0.7 there were 3 such words in 3,580 with the original weights and 0 in 2,517 with the new ones, at 1.0 there were 3 in 2,244 and 2 in 2,458. The counts are small and the difference is not statistically confirmed. Users of other engines report such words too [14].

### 3.5. Task benchmarks

**Table 8.** Tasks solved, 95% confidence interval in brackets

| Benchmark | Exact mode, 4 bits | Exact mode, 4 and 8 bits | Approximate mode, 4 bits |
|---|---|---|---|
| HumanEval | 153 of 164, 93.3% (88.4–96.2) | 154 of 164, 93.9% (89.1–96.7) | 149 of 164, 90.9% (85.5–94.4) |
| GSM8K | 96 of 100 (90.2–98.4) | 96 of 100 (90.2–98.4) | 97 of 100 (91.5–99.0) |
| IFEval | 141 of 200, 70.5% (63.8–76.4) | 150 of 200, 75.0% (68.6–80.5) | 147 of 200, 73.5% (67.0–79.1) |

**Quantization.** On HumanEval the new weights corrected 6 answers and spoiled 5 (p = 1.00), on GSM8K they corrected 3 and spoiled 3 (p = 1.00), on IFEval they corrected 24 and spoiled 15 (p = 0.20). The gain of 4.5 percentage points on IFEval is in the expected direction but not significant with this sample.

**Approximate mode.** On HumanEval it was compared with an earlier version of the exact mode (152 of 164): 1 answer corrected, 4 spoiled (p = 0.38). On GSM8K 2 answers were corrected and 1 spoiled (p = 1.00), on IFEval 19 were corrected and 13 spoiled (p = 0.38). There are no significant differences, but the samples are too small to conclude that the modes are equivalent.

### 3.6. Agent work and long contexts

In the first experiment the model, reached through the server, fixed two errors in a small project and added a new method. Instructions and tool descriptions took 5,300 tokens, reasoning was on, hidden tests judged the result.

**Table 9.** Agent task, one run each

| Quantity | Carry-on, 4 GB | Carry-on, 8 GB | Approximate, 4 GB | llama.cpp |
|---|---|---|---|---|
| Task solved | yes | yes | yes | yes |
| Time | 75 s | 53 s | 61 s | 236 s |
| Turns | 8 | 7 | 8 | 5 |
| Tokens generated | 1,634 | 1,598 | 1,549 | 701 |
| Generation speed, tokens per second | 27.0 | 39.0 | 31.6 | 6.1 |

In the Carry-on runs the instructions had been processed earlier. Processing them again would take about 13 s. In llama.cpp the processing of prompts took 120 s and other programs were at work at the end of the run.

In the pi agent two small tasks were solved with a 4 GB pool and a low level of reasoning. With the original weights 4 of 5 runs succeeded in 153 s on average (82 to 220). With the new weights both runs succeeded in 139 and 86 s.

**Table 10.** A conversation growing by about 5,500 tokens per turn. Processing and generation in tokens per second

| Length, tokens | Turn, 4 GB | Processing and generation | Turn, 8 GB | Processing and generation |
|---|---|---|---|---|
| 5,900 | 16.3 s | 479 and 24 | 17.0 s | 437 and 36 |
| 11,100 | 12.9 s | 475 and 25 | 15.1 s | 390 and 33 |
| 16,300 | 12.4 s | 493 and 24 | 14.7 s | 405 and 29 |
| 22,500 | 15.8 s | 458 and 21 | 18.2 s | 383 and 25 |
| 28,900 | no data | no data | 18.5 s | 402 and 20 |

A larger pool gives no advantage to an agent that reads much and generates little.

**Table 11.** Search for six invented facts placed in code at a depth of 2 to 97%

| Length, tokens | Pool | Found | Processing, tokens per second | Generation, tokens per second | Peak memory |
|---|---|---|---|---|---|
| 12,000 | 4 GB | 6 of 6 | 466 | no data | 6.7 GB |
| 115,000 | 3 GB | 6 of 6 | 416 | 23 and 28 | 8.5 GB |
| 128,000 | 4 GB | 6 of 6 | 347 | 25 and 32 | 10 GB |

To leave memory for the context a server with an 8 GB pool reduces it as the conversation grows: to 6 GB after 6,000 tokens, to 4 GB after 24,000 and to 3 GB after 70,000.

### 3.7. Techniques without a gain

**Table 12.** Negative results

| Technique | Observation |
|---|---|
| A neural network that predicts the next experts (`studies/oracle`) | predicts 26% of the misses with 40 candidates. Perfect prediction would speed up generation by 22%, prediction of the accuracy reached gives no gain |
| Experts predicted two layers ahead by a linear map | 20–35% of the predictions are right, most reads are wasted |
| A learned eviction rule | 2% fewer reads. Eviction with knowledge of future requests would halve them |
| An eviction rule with a forecast of the next hundred tokens: a network that sees the history of all experts and the model's hidden state (`studies/forecast`, a replay with the pack `gsq`) | 21% fewer waits for the SSD on texts from the sets it was trained on, 6% on texts written by the model itself. Expected speed-up on the latter: below 2% |
| 14 other eviction rules for pools of 4, 6 and 8 GB | a gain of 1% at most |
| Two layers computed in advance in place of one | 1–2% faster, 7–9% more energy |
| A missing expert replaced by a similar one or by its simplified copy (`tests/home_test.py`, `studies/portrait.py`) | 1.3 to 1.6 times faster, but no closer to the exact answer than skipping the expert |
| Threshold of 0.2 in place of 0.09 in the approximate mode | 54 tokens per second, visible changes in Russian answers |
| Neural Engine (`studies/ane`) | takes weights of 16 bits and of 8 bits with one scale per row, hands 4 bits in blocks over to the CPU. With 8 bits it works beside the GPU without slowing it down. Not used: prompt processing would become at most 1.2 times faster (measured with the results handed over ready), for 0.75 GB more memory and slightly different results |
| Products over more rows at once, half-precision registers, fewer barriers | no gain, short passes are bound by memory bandwidth |
| Weights unpacked to 16 bits for processing the prompt | products 5–15% faster for four times the memory |
| An expert read in parts | the reading time stays at 0.5 ms |
| The first two layers brought from the SSD while the agent's command still runs (`studies/early`) | no gain beyond the measurement spread for 300 and 1,000 new tokens. A short message needs 176 more reads from the SSD |
| The recurrent layer in steps of 64 tokens (`studies/leap`) | correct, but 4.5 ms in place of 1.9 ms for 512 tokens |
| A separate draft network, DFlash2, 0.8 GB | no better than the search for repetitions in the text |
| Drafts from past sessions, 21.8 million tokens (`studies/archive`) | 1.26 tokens per pass in place of 1.22 on text, 1.76 in place of 1.72 on code |
| The model checks and corrects its own code (`solve.py`) | HumanEval 154 in place of 152, the difference is not proven |
| A smaller pool while the prompt is processed (`measure/long_read.py`) | 460 tokens per second in place of 330, but restoring the pool takes 5 s per turn |
| A pool that grows automatically | macOS counts memory freed by compression as free. The engine took 11 GB and caused swapping |
| Control code moved from Python to Rust | at most 2 of 29 ms per token were spent outside the GPU and the SSD, most of it was removed by other means. Now Python takes 0.5 of 35 ms per pass without proposals and 1.9 of 62 ms with them (`measure/outside.py`) |
| Common layers fitted to make up for the errors of the trained experts (`studies/weights/common.py`) | distance from the 16-bit original 0.247, 0.175 and 0.097 in Russian, English and code in place of 0.261, 0.174 and 0.098 |
| The Neutrino-2 model (4.8 GB) as the agent | 5 of 5 runs succeeded in 87 s on average, but long lists repeat without end |

### 3.8. Change of topic

The pool chooses experts by their use in the last tokens, so right after a change of topic these counts are out of date. To estimate the loss, 13 pieces of 200 tokens from different files were given to the core one after another: code in Python and Metal, Russian and English text, 12 changes in all. The pool held 4 GB, every pass one token, without speculative decoding. Separately the engine was asked six short questions in a row. There the prompt is read before the answer begins and reading fills the pool with the experts of the new text.

**Table 13.** Share of experts found in the pool after a change of topic, 4 GB

| Tokens after the change | Another file, same language (3 changes) | Another topic or language (9 changes) | Time per token, all 12 changes | New question (6 questions) |
|---|---|---|---|---|
| 1–5 | 70% | 61% | 44 ms | 75% |
| 6–10 | 80% | 71% | 38 ms | 79% |
| 11–20 | 85% | 76% | 34 ms | 79% |
| 21–50 | 87% | 81% | 32 ms | 80% |
| 51–100 | 87% | 82% | 31 ms | 82% |
| 101–200 | 84% | 83% | 32 ms | not measured |

A change of topic adds about 0.13 s in total to the first 50 tokens. During the first 20 tokens after a move to another topic or language about 1,800 experts are loaded from the SSD, while the pool holds 2,260, so its contents are soon renewed. In three runs the shares differed by at most 0.1 percentage points. The times are those of the third run. The effect of a change of topic with speculative decoding was not measured.

### 3.9. Experts trained for 2 and 3 bits

ISTA-DASLab published a build of the same model in which every weight of the experts was chosen by training for its few bits (GSQ [22]) and the bits were shared out between the layers under a limit on the total size (RCO [23]). 39 of 40 layers of these experts are used here in 2 and 3 bits. Layer 38, which that build keeps in more bits, has the 4-bit experts of the other packs. No number was changed, only the order in memory. An expert takes 1.23 MB on average in place of 1.77, so a 4 GB pool holds 3,164 experts in place of 2,260 and each miss reads less. The layers have experts of different sizes, therefore the pool is divided into pages of 4,096 bytes with places of up to three sizes.

The common layers were improved at the same time: 170 more small matrices, mostly those that write the result of a layer, use 8 bits (0.2 GB more memory). Four packs were compared. `4bit-fine` is the one of Sections 2.5 and 3.5, `4bit-finer` has the same experts and the improved common layers, `gsq` the trained experts and the improved common layers. In the blend the first and last ten layers have the 4-bit experts and the others the trained ones.

**Table 14.** Speed in tokens per second and energy with a 4 GB pool. Median of the runs, in turns on an idle computer

| Pack | Runs | Russian text | Code | Edit of code | Energy, J per token | Memory |
|---|---|---|---|---|---|---|
| `4bit-fine` | 6 | 45.5 | 37.7 | 36.0 | 0.48–0.64 | 6.0 GB |
| `4bit-finer` | 4 | 43.2 | 37.7 | 34.8 | 0.49–0.61 | 6.2 GB |
| blend | 2 | 48.4 | 40.6 | 43.7 | 0.50–0.54 | 6.2 GB |
| `gsq` | 4 | 52.1 | 51.2 | 59.9 | 0.42–0.53 | 6.2 GB |

Now and then the SSD itself delivers half its usual speed for 5 to 14 seconds. It does so without the engine too: in five minutes of plain reading it fell from 6.6 to 3.2 GB/s twice (`studies/ssd/steady.c`). Neither its temperature nor writes by other programs explain it, the cause was not found. Two of the 16 runs of Table 14 fell into such a moment, an edit of code with `4bit-fine` (23.3) and one with `4bit-finer` (25.3). The fewer reads a pack needs, the less it loses.

Prompts are processed equally fast: 8,000 tokens at 512 to 532 tokens per second with every pack. In a conversation that grew to 34,800 tokens `gsq` generated 35 to 40 tokens per second and `4bit-fine` 29 to 31. Memory rose from 6.4 to 7.5 GB and from 6.2 to 7.2 GB. With 60,000 tokens of code `gsq` found six of six facts (as in Table 11) and took 9.3 GB at most.

A server with `gsq` worked for 30 minutes without a break (`tests/soak_test.py`): 186 rounds of a new text of 6,000 to 16,000 characters, a second question on it, a long answer broken off by the client and a short question. No answer was lost and the short question was answered correctly every time. The process held 6.88 GB in the first third of the time and 6.90 GB in the last.

**Table 15.** Speed and size of the pool, tokens per second on Russian text, code and an edit of code, one run

| Pool | `4bit-fine` | `gsq` |
|---|---|---|
| 2 GB | 32, 19, 19 | 40, 36, 35 |
| 3 GB | 40, 32, 29 | 45, 45, 48 |
| 4 GB | 46, 38, 35 | 52, 51, 60 |
| 6 GB | 55, 49, 55 | 58, 60, 76 |

With trained experts a 2 GB pool is about as fast on code as a 4 GB pool with 4-bit experts.

**Table 16.** Distance from the forecasts of the 16-bit original, KL, 28 pieces of 1,024 tokens. Last column: distance divided by that of `4bit-fine` on the same piece, geometric mean and 95% interval by resampling the pieces

| Pack | Kazakh | Russian | English | Thoughts | Instructions | Code | Tool calls | All | Same first choice as the original | Against `4bit-fine` |
|---|---|---|---|---|---|---|---|---|---|---|
| `4bit-fine` | 0.168 | 0.192 | 0.127 | 0.260 | 0.104 | 0.079 | 0.754 | 0.223 | 85.9% | 1 |
| `4bit-finer` | 0.119 | 0.131 | 0.081 | 0.221 | 0.065 | 0.052 | 0.619 | 0.169 | 87.7% | 0.69 (0.65 to 0.72) |
| blend | 0.150 | 0.171 | 0.104 | 0.226 | 0.092 | 0.077 | 0.660 | 0.196 | 86.9% | 0.86 (0.81 to 0.91) |
| `gsq` | 0.227 | 0.209 | 0.128 | 0.259 | 0.103 | 0.101 | 0.776 | 0.242 | 85.4% | 1.07 (0.99 to 1.16) |

The layers of the blend were chosen on 14 of these pieces. On the other 14 alone the ratios are the same: 0.68 for `4bit-finer`, 0.86 for the blend, 1.07 for `gsq`. `gsq` is as near to the original as `4bit-fine` in English, thoughts and instructions. In Kazakh it is farther by a third, on all five pieces. In code it is farther too. In Russian it is nearer on two pieces of five and farther on three. In the first and last ten layers the trained experts cost about twice as much as in the middle, which is why the blend keeps the 4-bit experts there (`studies/weights`).

**Table 17.** Questions solved by both packs, compared pair by pair (exact McNemar test)

| Benchmark | `4bit-fine` | `gsq` | Corrected and spoiled by `gsq` | p |
|---|---|---|---|---|
| HumanEval, 164 programs | 154 | 150 | 3 and 7 | 0.34 |
| GSM8K, 100 problems | 96 | 99 | 3 and 0 | 0.25 |
| IFEval, 200 instructions | 150 | 162 | 23 and 11 | 0.06 |
| Global-MMLU in Russian, 800 questions [25] | 597 | 608 | 61 and 50 | 0.34 |
| MGSM in Russian, 250 problems [24] | 232 | 232 | 5 and 5 | 1.00 |
| All, 1,514 questions | 1,229 | 1,251 | 95 and 73 | 0.10 |

The difference over all questions is 1.5 percentage points in favour of `gsq` (95% interval -0.2 to +3.1). The three English benchmarks were run with `gsq` once more after a correction in the kernels; the first run had given 151, 98 and 157. `4bit-finer` was run on the first four benchmarks and solved 1,008 questions of 1,264 against 997 of `4bit-fine` (p = 0.36). Improved common layers therefore bring the forecasts nearer to the original without a visible effect on these tasks.

**Table 18.** Agent work in pi, two small tasks with hidden tests, a low level of reasoning, 10 runs of each task with each pack in turns

| Quantity | `4bit-fine` | `gsq` |
|---|---|---|
| Runs solved | 16 of 20 | 19 of 20 |
| Time of a run, mean and median | 77 and 62.5 s | 66 and 56.5 s |

The difference in solved runs is not significant (Fisher's exact test, p = 0.34).

## 4. Discussion

### 4.1. Interpretation

The gain in speed comes mostly from less idle time. A pass of one token keeps the GPU busy for 16.5 ms, a pass of two for 20 ms. The rest is spent waiting for experts, so the speed depends strongly on the pool size. A change of topic slows down only the first tokens after it (Section 3.8). Six different questions in a row with an 8 GB pool ran at 40 to 54 tokens per second. Edits of code, where repetitions are more frequent, reached 77.

The experiments with expert prediction showed that the upper bound of a gain is worth estimating before development. A simulation with perfect predictions gave a bound of 22%, which made further training of the network pointless.

Bitwise agreement and closeness to float32 confirm that the computation is correct but say nothing about the quality of the weights. The flaws of the original quantization were found only by comparison with another build. At the same time the 13–20% drop in perplexity led to no proven gain on task benchmarks. On HumanEval and GSM8K the original weights already solve 93–96%, so these benchmarks hardly separate the variants. On IFEval, where the original weights solve 70.5%, the new ones solved 4.5 percentage points more. With the observed share of diverging answers about 750 prompts are needed to detect such a difference reliably (80% power, 5% level), almost four times the sample used and more than the 541 prompts of the whole benchmark. These three benchmarks are in English. Section 3.9 adds two in Russian.

Close forecasts and solved tasks are different measures. The pack `4bit-finer` is nearer to the original than `4bit-fine` on all 28 pieces of text, yet the gain in solved questions is not proven. The benchmarks used here hardly notice differences of this size. So equal results of `gsq` on them do not show that it is equal everywhere. Kazakh, where it is farther from the original, was not tested on tasks.

### 4.2. Limitations

1. **One computer.** All measurements were made on one M2 Pro with 16 GB. Other Apple Silicon models were not tested.
2. **Number of runs.** The other engines, the agent task and the experiments with long contexts were run once each. Their variance was not estimated.
3. **Comparison of engines.** llama.cpp uses another 4-bit build of the same model, UD-IQ4_XS, with a slightly lower perplexity. No comparison was made with an 8 GB pool. The speed of streamlx, oMLX, Edge0 and DeepInfer-Mac, which are built in a similar way, was not measured on this computer.
4. **Mixed versions of the weights.** Tables 3, 4, 9, 10, 11 and 13 were obtained with experts in 4 bits. For the default pack with trained experts speed, benchmarks, agent work and long contexts were measured again (Section 3.9), Spec-Bench and the change of topic were not.
5. **Reference model.** In Sections 3.1 to 3.8 the same quantized weights in float32 served as the reference. The 16-bit original was used only in Section 3.9 and only for forecasts on 28 pieces of text. The benchmarks were not run on it.
6. **Sample size.** Separate benchmarks of 100 to 250 tasks cannot reliably reveal differences of a few percentage points. The six facts of Table 11 show that the context is preserved, not how well the model reasons over it.
7. **Functionality.** One model, text only, one request at a time. Contexts over 128,000 tokens were not tested.
8. **Memory.** With an 8 GB pool the engine takes 9.7 GB and macOS moves idle programs to the swap file.

## 5. Conclusion

A mixture-of-experts model whose weights are twice the size of memory can run exactly on a personal computer with 16 GB at 36 to 77 tokens per second, with a 4 GB pool and experts trained for 2 and 3 bits at 51 to 60. This required a pool of experts based on the frequency of requests, one sequence of GPU commands that overlaps with reads from the SSD and speculative decoding. The engine works with contexts of up to 128,000 tokens and is usable for a local software agent.

Directions for further work:

- measurements on other computers and repeated runs of the other engines;
- harder benchmarks that separate the packs;
- experts trained for few bits with more text in languages such as Kazakh;
- 8 bits for the n-gram table, which needs additional space only on the SSD;
- several answers generated at once with the weights read once for all;
- an end to reasoning when the answer no longer changes;
- processing of prompts without MLX, which would save 0.28 GB at most.

## Contributions and use of AI

The idea of this work belongs to S. Frangulov and Claude (Opus 5.6, Anthropic). S. Frangulov set the task and the requirements: an engine of its own, exact computation, moderate heat, repeatable measurements and public benchmarks. S. Frangulov also proposed to focus the search on deliberately absurd ideas, made the decisions and is responsible for the content of the work. Claude, working in Claude Code, proposed the techniques, wrote the code, ran the measurements and prepared the text. Codex (OpenAI) edited the Russian version.

Scientific publishers and archives do not accept AI as an author. The author line therefore names S. Frangulov only and the contribution of Claude is described in this section.

## Availability of code and data

The code is published under the MIT licence (`LICENSE`). The weights of the model are not part of the repository, Appendix A tells how to fetch them. The sources of weights, benchmarks and texts with their versions and licences are listed in `SOURCES.md`. Raw results are in `results/` and `versus/results-DAY.txt`.

## References

1. Shazeer N., Mirhoseini A., Maziarz K. et al. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. 2017. [arXiv:1701.06538](https://arxiv.org/abs/1701.06538).
2. Qwen4-35B-A3B, model card. [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
3. Alizadeh K., Mirzadeh I., Belenko D. et al. LLM in a flash: Efficient Large Language Model Inference with Limited Memory. 2023. [arXiv:2312.11514](https://arxiv.org/abs/2312.11514).
4. llama.cpp. [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
5. mlx-vlm. [github.com/Blaizzy/mlx-vlm](https://github.com/Blaizzy/mlx-vlm).
6. DeepSeek-AI. DeepSeek-V3 Technical Report. 2024. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437).
7. Leviathan Y., Kalman M., Matias Y. Fast Inference from Transformers via Speculative Decoding. 2022. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
8. Unsloth. Qwen4-35B-A3B-MLX-4bit. [huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit).
9. Discussion 45 on the model card of Qwen4-35B-A3B. [huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45).
10. Xia H., Yang Z., Dong Q. et al. Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding. 2024. [arXiv:2401.07851](https://arxiv.org/abs/2401.07851).
11. Chen M., Tworek J., Jun H. et al. Evaluating Large Language Models Trained on Code. 2021. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374).
12. Cobbe K., Kosaraju V., Bavarian M. et al. Training Verifiers to Solve Math Word Problems. 2021. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
13. Zhou J., Lu T., Mishra S. et al. Instruction-Following Evaluation for Large Language Models. 2023. [arXiv:2311.07911](https://arxiv.org/abs/2311.07911).
14. Issue 15 in the Qwen4 repository. [github.com/QwenLM/Qwen4/issues/15](https://github.com/QwenLM/Qwen4/issues/15).
15. Nishiuchi H., Ohta T. Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation. 2026. [arXiv:2612.15161](https://arxiv.org/abs/2612.15161).
16. Li H., Fang T., Ma R. DeepInfer-Mac: Running a 750B-Class MoE on a 24 GB Laptop. 2026. [arXiv:2610.36564](https://arxiv.org/abs/2610.36564).
17. Lin Y., Wang Y., Cai R. et al. The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction. 2026. [arXiv:2609.18063](https://arxiv.org/abs/2609.18063).
18. streamlx. [github.com/srcterm/streamlx](https://github.com/srcterm/streamlx).
19. oMLX, pull request 4037. [github.com/jundot/omlx/pull/4037](https://github.com/jundot/omlx/pull/4037).
20. Eliseev A., Mazur D. Fast Inference of Mixture-of-Experts Language Models with Offloading. 2023. [arXiv:2312.17238](https://arxiv.org/abs/2312.17238).
21. Madan V., Singhania P., Bhatele A. et al. Speculating Experts Accelerates Inference for Mixture-of-Experts. 2026. [arXiv:2603.19289](https://arxiv.org/abs/2603.19289).
22. Dadgarnia A., Tabesh S., Nikdan M. et al. GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling. 2026. [arXiv:2604.18556](https://arxiv.org/abs/2604.18556). Weights: [huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF).
23. Helcig M., Alistarh D. Model Compression with Exact Budget Constraints via Riemannian Manifolds. 2026. [arXiv:2605.00649](https://arxiv.org/abs/2605.00649).
24. Shi F., Suzgun M., Freitag M. et al. Language Models are Multilingual Chain-of-Thought Reasoners. 2022. [arXiv:2210.03057](https://arxiv.org/abs/2210.03057).
25. Singh S., Romanou A., Fourrier C. et al. Global MMLU: Understanding and Addressing Cultural and Linguistic Biases in Multilingual Evaluation. 2024. [arXiv:2412.03304](https://arxiv.org/abs/2412.03304).

## Appendix A. Installation and use

### A.1. Installation

Needed: a Mac with Apple silicon and 16 GB, 100 GB of free disk on the way (27 GB stay once the rest is deleted), [uv](https://docs.astral.sh/uv/), the command line tools of Xcode (`xcode-select --install`).

```
git clone https://github.com/sfrangulov/carry-on && cd carry-on
./install.sh
./carry-on chat
```

`install.sh` fetches 52 GB at pinned revisions, builds the pack and asks the model one question. It goes on where it stopped and ends with a list of what can be deleted. Tried on 2 January 2027 with macOS 27.3.1 from an empty home folder: about 15 minutes of downloads, then 2 minutes of work. The pack came out the same to the byte as the one used for Section 3.9. It answered after everything on the list had been deleted.

| Step | What is done |
|---|---|
| 1 | Python 3.13 and the libraries at pinned versions |
| 2 | The model in 4 bits (32.2 GB) and the trained experts of ISTA-DASLab (16.6 GB) |
| 3 | Small parts of other builds, 3.4 GB (`fetch.py`): the look-ahead head, the layers for which 8 bits pay and the matrices that are turned to 8 bits here |
| 4 | The pack: every expert a piece of its own, the n-gram table by rows (`carry.py`, `small.py`) |
| 5 | One question to the model |

The core builds itself with clang at the first start. On the way four packs arise in `~/.cache/carry-on`. They share equal parts by hard links, so each can be deleted without harm to the others:

| Pack | Experts | Common layers |
|---|---|---|
| `qwen4-35b-a3b-gsq`, the default | trained, 2 and 3 bits | 4 and 8 bits |
| `qwen4-35b-a3b-4bit-finer` | 4 bits | the same |
| `qwen4-35b-a3b-4bit-fine` | 4 bits | 170 matrices fewer in 8 bits |
| `qwen4-35b-a3b-4bit-half` | 4 bits | 4 bits |

`PACK=FOLDER ./carry-on chat` starts the engine with another pack. Those who write in Kazakh or would rather stay nearer to the original can mix the two kinds of experts. That costs speed, a fifth of it on code (Section 3.9):

```
C=~/.cache/carry-on/qwen4-35b-a3b
.venv/bin/python small.py blend $C-gsq $C-4bit-finer $C-blend 0-9,30-39
PACK=$C-blend ./carry-on chat
```

Whose the parts are and on what terms: `SOURCES.md`.

### A.2. Running

```
./carry-on chat              # in the terminal: /file, /think, /new, /quit
./carry-on serve             # OpenAI chat API at http://127.0.0.1:8765/v1
```

| Option | Meaning |
|---|---|
| `--gb 4` | memory for experts at most, the rest takes 2 GB more. 8 is the quickest, for a Mac with little else open. When macOS stays short of memory for 12 seconds the engine gives a quarter back, in a critical moment more, down to 2 GB; it takes the memory again between two answers. The text does not depend on it |
| `--pace 15` | not more tokens a second than this: under 8 watts in place of about 20, a cool Mac |
| `--quick` | **not the exact model**: an expert with a small say that is not in memory is left out instead of waited for. See Section 2.7 |
| `--idle 15` | after so many minutes without work the model leaves the memory; back in 2.4 s |
| `--no-think` | answers without thoughts |
| `--foreign` | Chinese and Korean words are not held back in other texts, see Section 2.6 |
| `--no-whole-words` | Latin letters that go on with a Russian word are not held back, see Section 2.6 |
| `--no-save` | nothing is written to the disk |

Long texts read once are kept in `~/.cache/carry-on/states-NAME`, a folder for each pack, `states-gsq` for the default one (token numbers and the model's state, up to 6 GB, on this Mac only): the text can be restored from them, so use `--no-save` for private papers. The server listens on this Mac only and refuses pages from other sites.

### A.3. Work with the pi agent

The [pi](https://pi.dev) coding agent talks to the server as to any OpenAI API (`brew install pi-coding-agent`, tried with 1.12.0). It has to know the server: copy `pi-models.json` to `~/.pi/agent/models.json`, or add its provider `carry-on` to yours. Then

    ./carry-on serve &
    pi --model carry-on/qwen4-35b-a3b --thinking low

**pi asks for no permission**, it does whatever you may do. On the author's Macs `my pi` does all of this: it starts the server when none runs and opens pi in the folder it is called from (`--fast` for 8 GB, `--sandbox` keeps pi in the folder without internet, `--status`, `--stop`; code in the private repository `my`).

Level of thinking: low. With high the model solved the trial task too, but took over 4 minutes; with low 139 seconds in the last run. The level stands in the first line of what the model reads, so a change in the middle of a talk makes it read all of it again.

## Appendix B. Repeating the measurements

All of it runs without a network once the data is there. One GPU job at a time, nothing else at work, mains power; `measure/quiet.py` waits for a quiet Mac.

```
zsh tests/fetch_benches.sh                       # the public benchmarks at the revisions used here
.venv/bin/python studies/weights_texts.py        # the texts for the weights
```

| Question | Command |
|---|---|
| Comparison with other engines | `zsh versus/all.sh`: needs `llama-server` and `macmon` from Homebrew and the weights of the other engines, an hour or more |
| Speed of Carry-on, some minutes | `.venv/bin/python versus/ours.py 4 200 ru,code,edit` |
| Processing with our kernels and with MLX's, about a minute | `.venv/bin/python studies/read_kernels/whole.py` |
| The n-gram table read through a mapped file and by `pread`, about a minute | `.venv/bin/python measure/table.py`, after `studies/weights/calib.py` |
| Change of topic, about two minutes | `.venv/bin/python measure/topic_change.py 4` |
| Spec-Bench | `.venv/bin/python versus/spec_bench.py exact 128 5 8` |
| Quality on tasks | `zsh versus/night2.sh quality`, one to two hours; `zsh versus/night_fine.sh 1 8` waits for the night and gives way to whoever uses the server |
| Packs on the same questions, in pairs | `PACK=FOLDER TAG=-NAME .venv/bin/python tests/public.py mmlu_ru exact 800` for each (also `mgsm_ru`, `gsm8k`, `ifeval`; the Russian ones after `tests/fetch_russian.py`), `tests/humaneval.py`, then `tests/pairs.py OLD NEW` |
| Packs against the 16-bit original, 65 GB to fetch | `studies/weights/original.py`, `studies/weights/calib.py`, then `studies/weights/both.py 14 exam` and `14 fresh` |
| Words with mixed letters in Russian answers, about ten minutes a pack | `.venv/bin/python studies/slips_open.py OUT.jsonl NAME 4`, then `studies/slips_count.py OUT.jsonl` |
| Slow runs now and then: is it the SSD? | `.venv/bin/python measure/stall.py 8 4 ru,code,edit`, `studies/ssd/steady.c`, `studies/ssd/temperature.m` |
| Graphics memory and work beside other programs | `.venv/bin/python measure/neighbours.py 60`, `.venv/bin/python tests/soak_test.py 10` |
| Quality of the weights | `PACK=FOLDER .venv/bin/python studies/weights_test.py ~/.cache/carry-on/texts/ru.txt 5` |
| Is the core right? | `tests/core_test.py`, `tests/block_test.py`, `tests/paged_test.py`, `tests/quality.py FILE`, `tests/truth_test.py` |
| Is the state right? | `tests/once_test.py`, `tests/ways_test.py`, `tests/saved_test.py`, `tests/broken_test.py`, `tests/resize_test.py`, `tests/let_go_test.py` |
| Is the server right? | `./carry-on serve &`, then `tests/api_test.py`, `tests/rough_test.py`; `tests/leave_test.py` starts its own; `tests/silence_test.py` needs no model and checks that a long tool call is never silent for minutes (pi hangs up after 300 s); `tests/room_test.py` needs none either and checks that the pool always has room for the experts of a text |
| Is the choice of a token right? | `tests/pick_test.py`, `tests/dice_test.py`, `tests/calm_test.py`, `tests/marks_test.py`, `tests/shy_test.py`, `tests/glue_test.py` |
| Agent work | `tests/agent_test.py`, `tests/pi_test.py low`, `tests/long_test.py 4 5500`, `tests/deep_test.py 115000` |

Every script says in its first lines what it asks and what its words mean. What came out lies in `results/` and `versus/results-DAY.txt`.

## Appendix C. History of development

**Table C.1.** Stages of development. Speed on Russian text and code, tokens per second, 4 GB pool unless stated otherwise

| Time | Change | Generation | Prompt processing |
|---|---|---|---|
| 30 December, afternoon | Layers loaded from the SSD one after another. A document of 12,000 tokens processed in 3.1 GB of memory | 0.3 | 237 |
| Evening | Pool of experts, Metal core, one layer computed in advance | 34 and 27 | 280 |
| | float16 in place of bfloat16 | 37 and 27 | 320 |
| | Chat, server, saved states, checks of exactness | | |
| Night | MTP module, commands prepared ahead, new implementation of sparse attention | 41 and 35 | 576 |
| | Weights read once per pass, loops unrolled, up to two MTP proposals | 43 and 38 | |
| | 8 GB pool | 57 and 59 | |
| 31 December, morning | The pi agent connected, faster choice of a token, the rule for Chinese and Korean words | | |
| Midday | One copy of the conversation state, 128,000 tokens tested | | 347–483 on long texts |
| Afternoon | Mixed quantization of 4 and 8 bits | no change | |
| 1 January, evening | Experts in 2 and 3 bits in a pool of pages, 170 more matrices in 8 bits. Graphics memory counted once | 53 and 52 | 524 |
| 2 January, morning | The rule for Latin letters inside Russian words, installation by one script | no change | |

## Appendix D. Contents of the repository

`fetch.py` the parts from the network; `install.sh` all of the installation; `carry.py` weights, pool, reading, writing loop; `small.py` packs with smaller experts; `look.py` sparse attention and `rows.py` experts for reading; `core/` and `core.py` the Metal core; `talk.py` chat template, saved states, tools; `serve.py` chat and server; `solve.py` the model checks its own code. `tests/` exactness, quality, server; `measure/` speed and energy; `versus/` other engines and Spec-Bench (`versus/all.sh`, `versus/night.sh`); `studies/` experiments of the way here, some need older commits; `results/` what came out. `SOURCES.md`: what is not ours and on what terms. `LICENSE`: MIT, for our own code.
