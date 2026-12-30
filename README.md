# Dream engine: Qwen4-35B-A3B on a 16 GB M2 Pro

The full model in the same 4 bits as on a Mac with 48 GB and more, no experts skipped, in 5.6 GB of memory instead of about 35. Our own engine: MLX reads the text, a Metal core of about 500 lines writes the answer.

## Start

```
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python dream.py pack MODEL ~/.cache/dream-engine/qwen4-35b-a3b-4bit-half     # once, a minute, 30 GB
./dream chat                 # in the terminal: /file, /think, /new, /quit
./dream serve                # OpenAI chat API at http://127.0.0.1:8765/v1
```

MODEL is the folder of `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` at 6a3a6ed. The core builds itself with clang at the first start (Xcode command line tools).

| Option | Meaning |
|---|---|
| `--gb 4` | memory for experts; the rest takes 1.6 GB more. 6 writes quicker |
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

Answers of 160 tokens at 44,000 to 50,000 tokens came at 20 to 22 tok/s. Longer talks were not tried. Only what is new in a turn is read; bookmarks at the borders of messages share the attention's memory, 65 MB each, and a growing talk goes to the disk only when it has doubled.

## How it works

1. **A pool of experts.** One piece of memory holds the experts used most in the last 2, 20 and 200 tokens. The SSD writes straight into it, the GPU reads straight from it, nothing is copied. 15% fewer reads than "last used stays".
2. **One command for a whole pass.** The GPU does not go back to the processor between layers. It writes down which experts it wants and waits on a flag in shared memory until they are there.
3. **Running ahead.** While the SSD brings an expert, the GPU goes on without it, only to learn what the next layer will want. That names 9 of 10 later misses. The draft result is thrown away, the real one stays the same to the bit. Code is written 24 to 30% quicker.
4. **float16 in place of bfloat16.** An M2 has no bfloat16 in hardware. All scales of the experts fit float16 without loss and the products run 1.45 times quicker, with 11 bits in place of 8.
5. **The text as its own draft.** When the last three tokens have stood in the text before, what followed them is proposed again and checked in one pass. Edits of code gain about a quarter, other texts lose nothing. It does as well as a draft network of 0.8 GB, which is gone.
6. **Reading: the text stands still, the model rides past it.** Layer after layer comes from the SSD while the one before is computed.

## What did not pay

| Idea | Why it was dropped |
|---|---|
| Naming experts from the text of the last token | finds 20 to 26% of the misses, most reads for nothing |
| Guessing a layer ahead all the time | 1% quicker for twice the reads; only while waiting it pays (3) |
| Splitting an expert's read into parts | the SSD needs 0.5 ms for one expert either way |
| A draft from past sessions | 1.2 to 1.8 tokens a pass |
| DFlash2 draft network | no better than (5) on our tasks |
| Rust for the Python part | at most 2 of 29 ms a token are outside the GPU and the SSD |

## Limits

- 60 to 100 tokens a second are not reached. A pass costs 16 ms on the GPU and 9 to 20 ms of waiting for the SSD.
- Reading is bound by the GPU: about 330 to 400 tokens a second.
- One question at a time; others wait. Text only, no pictures. One model: the shaders know its sizes.
- The rivals were run by us once on three questions each. llama.cpp uses another 4-bit packing (UD-IQ4_XS) of the same model.

## Later

- About 2 ms a token (7%) are left outside the GPU and the SSD: preparing the next command while the GPU works, the table's rows in C++.
- In a long talk the attention's memory lies twice, in MLX and in the core: 1.4 GB too much at 61,000 tokens. Reading slows there by almost half.
- Give memory back when macOS runs short.

## Files

`dream.py` weights, pool, reading, writing loop; `core/` and `core.py` the Metal core; `talk.py` chat template, saved states, tools; `serve.py` chat and server. `tests/` exactness, quality, server; `measure/` speed; `versus/` rivals and power (`versus/all.sh` runs everything); `studies/` experiments of the way here, some need older commits.
