# Dream engine: Qwen4-35B-A3B on a 16 GB M2 Pro

The full model in the same 4 bits as on a Mac with 48 GB and more, no experts skipped, in 5.8 GB of memory instead of about 35. Our own engine: MLX with kernels of ours reads the text, a Metal core of about 600 lines writes the answer.

## Start

```
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python dream.py pack MODEL ~/.cache/dream-engine/qwen4-35b-a3b-4bit-half     # once, a minute, 30 GB
.venv/bin/python studies/fetch_head.py                                                  # once, 1.7 GB: the look-ahead head, which the MLX build leaves out
.venv/bin/python dream.py head ~/.cache/dream-engine/head-bf16.safetensors             # once, 143 MB of it stay
./dream chat                 # in the terminal: /file, /think, /new, /quit
./dream serve                # OpenAI chat API at http://127.0.0.1:8765/v1
```

MODEL is the folder of `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` at 6a3a6ed. The head comes from `Qwen/Qwen4-35B-A3B` at c93e56b; without it everything works, only slower. The core builds itself with clang at the first start (Xcode command line tools).

| Option | Meaning |
|---|---|
| `--gb 4` | memory for experts at most, the rest takes 1.8 GB more. 6 writes quicker. While macOS is short of memory the engine goes down to 3 or 2 GB, also in the middle of an answer, and never takes more than this. The text does not depend on it |
| `--quick` | **not the exact model**: an expert with a small say that is not in memory is left out instead of waited for. See "Quick mode" |
| `--pace 15` | not more tokens a second than this: less power, a cooler Mac |
| `--idle 15` | after so many minutes without work the model leaves the memory; back in 2.4 s |
| `--no-think` | answers without thoughts |
| `--no-save` | nothing is written to the disk |

Long texts read once are kept in `~/.cache/dream-engine/states-half` (token numbers and the model's state, up to 6 GB, on this Mac only): the text can be restored from them, so use `--no-save` for private papers. The server listens on this Mac only and refuses pages from other sites.

## Results, 2026-12-30

The same questions, greedy, thoughts off, 4 GB of memory for experts, one engine at a time, only undisturbed runs. Power is the whole chip by macmon, without the SSD.

| Engine | Russian prose | Code | J a token | Own memory |
|---|---|---|---|---|
| **This engine** | 36.8 tok/s | 26.9 | 0.55 to 0.66 | 5.6 GB |
| llama.cpp 1.2.0, its best way (`--cpu-moe --no-repack --moe-cache-mib 3815`) | 10.9 | 7.1 | 0.74 to 0.80 | 4.4 to 4.6 GB and pages of the file |
| llama.cpp by default | 0.9 | | | all memory taken |
| mlx-vlm 0.8.6 `moe_offload`, the n-gram table moved to the disk by us (without that it runs out of memory) | 7.8 | 5.4 | 1.3 to 1.8 | 7.1 GB |

`versus/all.sh` measures all of this again and repeats every run that other programs disturbed; its figures lie in `versus/results-DAY.txt`.

Quality is judged against the same weights computed in float32. KL is the distance between the distributions of the next token.

| Check | Result |
|---|---|
| Blocks of 1 to 8 tokens, with experts late or in time | the same bits, over 1,000 tokens |
| Loss on real texts, 1,500 tokens each, core against MLX | prose +0.006 +- 0.008, code -0.011 +- 0.003 (the core is no worse) |
| Reading, 2,499 tokens of code, KL from float32 | 0.0053; in bfloat16, as the model is published, 0.0111 |
| Writing, 100 tokens, KL from float32 | core 0.032, MLX 0.037; the same first choice 0.91 and 0.90 |
| A document of 10,000 tokens through the server | 3 of 3 answers right; the first after 32 s, the next after 1.8 s, after a restart 6 s |
| Server: tools, stream, stop strings, a client that leaves, two at once, sleep and return | all pass |

## Long agent work

A real task through the server (`tests/agent_test.py`): 5,300 tokens of instructions and tools, a small project with two bugs, a new method to add, thoughts on. The model looks round, edits and runs the tests by itself; hidden tests judge it.

| | This engine | llama.cpp, its best way |
|---|---|---|
| Result | solved, hidden tests pass, no bad calls | solved, hidden tests pass, no bad calls |
| Time | 89 s, 6 turns | 236 s, 5 turns |
| Waiting for first words, in all | 25 s for 5,912 tokens | 120 s for 5,898 tokens |
| Writing | 1,431 tokens at 23.8 tok/s | 701 tokens at 6.1 tok/s |

One run each; other programs were at work beside the second one, at least at its end. In its first minute, reading alone, llama.cpp did 103 to 109 tokens a second.

A talk that grows by about 5,500 tokens a turn (`tests/long_test.py 11 5500`):

| Length of the talk | Reading the new part | Writing a call of 38 tokens | Memory |
|---|---|---|---|
| 5,900 | 389 tok/s | 23.8 tok/s | 6.4 GB |
| 22,500 | 315 | 16.9 | 7.8 GB |
| 39,300 | 309 | 17.0 | 8.0 GB |
| 61,000 | 211 | 13.3 | 8.9 GB |

Answers of 160 tokens at 44,000 to 50,000 tokens came at 20 to 22 tok/s. Longer talks were not tried. Only what is new in a turn is read; bookmarks at the borders of messages share the attention's memory, 65 MB each. A growing talk goes to the disk only when it has doubled.

## How it works

Writing:

1. **A pool of experts.** One piece of memory holds the experts used most in the last 2, 20 and 200 tokens. The SSD writes straight into it, the GPU reads straight from it, nothing is copied. 15% fewer reads than "last used stays".
2. **One command for a whole pass.** The GPU does not go back to the processor between layers. It writes down which experts it wants and waits on a flag in shared memory until they are there. The commands of the next pass are written while the GPU still works on this one: 0.06 ms of preparation in place of 0.95.
3. **Running ahead.** While the SSD brings an expert, the GPU goes on without it for up to two layers, only to learn what they will want. That names 9 of 10 later misses. The draft result is thrown away, the real one stays the same to the bit.
4. **The model's own look-ahead head.** Qwen4 comes with a small head that guesses the token after the next one; the MLX build leaves it out. Ours is in 4 bits with 64 of its 256 experts, 143 MB. It is right 81 times of 100, costs 2.5 ms, and a pass of two tokens keeps the GPU busy for 21 ms against 17 for one. Every guess is checked by the model itself, so the text does not change.
5. **The text as its own draft.** When the last three tokens have stood in the text before, what followed them then is proposed again and checked in one pass. Good for edits of code.
6. **float16 in place of bfloat16.** An M2 has no bfloat16 in hardware. All scales of the experts fit float16 without loss and the products run 1.45 times quicker, with 11 bits in place of 8.

Reading:

7. **The text stands still, the model rides past it.** Layer after layer comes from the SSD while the one before is computed. The router's wishes go first, the rest follows by worth while there is time, and what the pool holds is copied from there. A piece of 300 tokens, usual for an agent, needs half the experts of a layer and takes half the time of bringing all.
8. **Sparse attention that reads its keys once.** Every token looks at its own 512 blocks of 4 tokens. Eight heads share keys and values, so one threadgroup serves all eight where they lie: 15 ms in place of 76 after 61,000 tokens, and hardly slower in a long talk than in a short one.
9. **Wide pieces for the experts.** Attention and recurrence go by 512 tokens, the experts by 2,048: a quarter less time for them. The GPU always has the next piece in its queue.

## Quick mode

`--quick` leaves the chair of a missing expert empty when its say in the layer is small (the root of the sum of the squared shares left out stays below 0.09). The answers are then those of a slightly different model, and they depend on what happens to lie in memory. That is why it is off by default and why its figures stand on lines of their own.

| HumanEval, 164 small functions with hidden tests, greedy, thoughts off | Exact | `--quick` |
|---|---|---|
| Solved | 152 | 149 |
| Against exact | | won 1, lost 4 (sign test p = 0.38) |
| The same text as exact | 164 | 114 |
| Speed in this test | 30.6 tok/s | 34.3 tok/s |

So the loss is not proven and neither is equal quality. `tests/humaneval.py` repeats it, the answers lie in `results/humaneval.jsonl`.

## What did not pay

| Idea | Why it was dropped |
|---|---|
| Naming experts from the text of the last token | finds 20 to 26% of the misses, most reads for nothing |
| Naming them two layers ahead by a learned linear map | finds 25 to 35% of the likely misses |
| Guessing a layer ahead all the time | 1% quicker for twice the reads; only while waiting it pays (3) |
| Running ahead four layers in place of two | no quicker |
| Eviction learned from traces | 1 to 4% fewer reads than our rule. Knowing the future would halve them |
| A neighbour in place of a missing expert, or a small "portrait" of it | no closer to the exact answer than an empty chair |
| Splitting an expert's read into parts | the SSD needs 0.5 ms for one expert either way |
| Unpacking weights to 16 bits for reading | 5 to 15% a product for four times the memory |
| A draft from past sessions, a draft network (DFlash2) | no better than (5) on our tasks |
| Rust for the Python part | at most 2 of 29 ms a token were outside the GPU and the SSD, and most of that is gone (2) |

## Limits

- 60 to 100 tokens a second are not reached for new text. A pass of two tokens costs 21 ms on the GPU and 14 to 25 ms of waiting for the SSD.
- Reading is bound by the GPU. Pieces under about 1,000 tokens are bound by the SSD as well.
- One question at a time; others wait. Text only, no pictures. One model: the shaders know its sizes.
- The rivals were run by us once on four questions each. llama.cpp uses another 4-bit packing (UD-IQ4_XS) of the same model.

## Later

- In a long talk the attention's memory lies twice, in MLX and in the core: 1.4 GB too much at 61,000 tokens.
- Experts for reading straight from the core, without MLX.

## Files

`dream.py` weights, pool, reading, writing loop; `look.py` sparse attention for reading; `core/` and `core.py` the Metal core; `talk.py` chat template, saved states, tools; `serve.py` chat and server. `tests/` exactness, quality, server; `measure/` speed; `versus/` rivals and power (`versus/all.sh` runs everything); `studies/` experiments of the way here, some need older commits.
