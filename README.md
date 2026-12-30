# Dream engine: Qwen4-35B-A3B on a 16 GB M2 Pro

Goal: the same 4-bit weights as on the bigger Mac, no experts skipped, 25 tokens/s and more without running hot.
Idea: a small draft proposes a block, the full model checks it in short bursts; at night the draft learns from the day's tasks.

State on 2026-12-30: **reading works on the real model** (`dream.py`), answers from it are right; writing fast is the next piece. Model: lmstudio-community/Qwen4-35B-A3B-MLX-4bit at 6a3a6ed, repacked by layers into `~/.cache/dream-engine` (30 GB).

| Check | Result | Files |
|---|---|---|
| SSD, random reads of one expert (1.77 MB) | 6.6 GB/s from 4 threads on | `ssd/random_read.c` |
| GPU + memory power, a load that reads as much memory as the model | flat out 24 W; 25 tok/s one by one 5.4 W; in blocks of 4 with 3 accepted 3 W | `heat/`, two runs each |
| **Conveyor**: the document stays, the model rides past it layer by layer (random weights, mlx-vlm's Qwen4 layers) | 10,000 tokens in 37.5 to 38.6 s, 2.4 to 2.9 GB of memory; 2,000 in 7.9 s with 1.7 GB; waits for the SSD 0.1 s; equal to the bit to reading in chunks (8 layers, 4,096 tokens). The goal was 30 s in 2 GB: missed | `conveyor/` |
| **Real model** read the first 12,016 tokens of the public handbook | 50.6 s, 237 tok/s, waited for the SSD 0.1 s, 3.1 GB at the peak; saved state 350 MB | `dream.py read` |
| Six answers at once from the saved state, right answers fixed before the run | with the document 3 of 3 right, without it 3 of 3 "don't know"; 33 s for 10 rides of the model, 3.7 GB at the peak | `answers-2026-12-30.txt` |
| Draft copied from past sessions, no neural net | no use: tokens per pass 1.22 to 1.26 in prose, 1.72 to 1.76 in code | `archive/` |
| Draft trained on the model's own agent work | 3.41 to 5.58 tokens a pass on agent turns, chat 2.73 to 2.79 | reported by dari-ai/Qwen4-35B-A3B-DFlash2-Agent, not checked here |

Limits: the power load does less arithmetic than the model and leaves out the SSD and the draft. The archive holds texts of Claude, not of Qwen4.
Others on 16 GB Macs, their own figures: 25 tok/s (M4) and 22.5 (M2 Pro, reading at 21 tok/s) are both the 2-bit UD-IQ2_XXS with 9 to 11.6 GB taken.
Not known yet: expert cache hits of Qwen4, tokens accepted on the user's own tasks, real speed.

## To compare before any claim

Same weights, same 4 bits, same memory, same tasks, on this Mac:

- mlx-vlm `moe_offload`: a ready mode of the library our maths comes from. It also keeps the experts used last in memory and reads the rest from the SSD. In the code ours differs in reading a text layer by layer and in the SSD writing straight into shared memory. Not run here yet.
- llama.cpp with the model mapped from the disk.
