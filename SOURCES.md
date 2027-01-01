# What is not ours and on what terms

Checked at the source on 2026-12-31, what the trained experts and `studies/weights` use on 2027-01-01 (GitHub and Hugging Face APIs, licence files).

| What | Where it is used | Licence | To agree with somebody? |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B` at c93e56b (weights of the look-ahead head) | head.safetensors, made from it by us | Apache-2.0 | No. Published weights made from it need the licence text and a note of what was changed |
| `lmstudio-community/Qwen4-35B-A3B-MLX-4bit` at 6a3a6ed | the model, repacked by us | Apache-2.0 | No, the same |
| `unsloth/Qwen4-35B-A3B-MLX-4bit` at ee9d210 (only the parts that `fetch.py` takes) | hyper-connections, token embeddings, keys and values of the n-gram table in 8 bits, scales turned to float16 by us | Apache-2.0 | No, the same |
| `Qwen/Qwen4-35B-A3B` at c93e56b (the 16-bit language model; for the pack only the 170 matrices that `fetch.py outputs` takes) | those matrices in 8 bits, made by us; the rest only to judge by | Apache-2.0 | No, the same |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at 5b8788d, file Q3_K | trained experts in 2 and 3 bits, put in another order by us without changing a number | Apache-2.0 | No, the same. Good manners: name the authors and their papers (arXiv 2604.18556, 2605.00649) |
| `unsloth/Qwen4-35B-A3B-GGUF` | only to compare with llama.cpp | Apache-2.0 | No |
| mlx, mlx-lm, mlx-vlm | the engine runs on them; `Norm`, `select` and `branch` in `carry.py` follow mlx-vlm's formulas | MIT | No. Keep their copyright notice with the code |
| transformers | tokenizer; its source files as texts for training | Apache-2.0 | No |
| Wikipedia, articles «Чай» and Lighthouse at fixed revisions | texts to judge the weights by; not in the repository | CC BY-SA 4.0 | No |
| numpy | arrays | BSD-3-Clause and parts under others | No |
| macmon | power in the measurements | MIT | No |
| llama.cpp | rival in the comparison | MIT | No |
| coremltools | trials with the Neural Engine | BSD-3-Clause | No |
| HumanEval (OpenAI) | quality test; the model's answers to it as texts for training | MIT | No |
| Spec-Bench at fd2c1cd | speed on 13 kinds of questions | Apache-2.0 | No |
| GSM8K (OpenAI) at 3101c7d | quality test, school maths | MIT | No |
| IFEval (Google) at b58316b, with its judging code | quality test, following instructions | Apache-2.0 | No |
| MGSM in Russian, `juletxara/mgsm` at b2f13d4 | quality test, GSM8K questions translated by people; not in the repository | CC BY-SA 4.0 | No. If the questions are passed on: name the authors, same licence |
| Global-MMLU in Russian, `CohereLabs/Global-MMLU` at 0e619db | quality test, knowledge; not in the repository | Apache-2.0 | No |
| OpenAssistant oasst2, GrandMaster-PRO-MAX, glaive-function-calling-v2 | texts for the study of a network that names experts ahead (`studies/oracle`). In the engine only a count: which 65,536 tokens are the most frequent (`core/head_words.npy`, by `studies/head_words.py`); no text of theirs | Apache-2.0 | Not now. Answers in the last two were written by other companies' models: ask before anything trained on them is published |
| nvidia/OpenCodeInstruct | the same study | CC-BY-4.0 | Not now. NVIDIA must be named if something made from it is published |
| HuggingFaceFW/fineweb at 9bb295d, fineweb-2 at af9c133 | plain texts to judge the weights by (`studies/weights/calib.py`); not in the repository | ODC-BY | No. Name the source if the texts are passed on |
| HuggingFaceH4/ultrachat_200k at 8049631 | the same, talk | MIT | No |
| Nan-Do/code-search-net-python at 39db918, NousResearch/hermes-function-calling-v1 at dae3e1d, open-thoughts/OpenThoughts-114k at bd093c3 | the same: code, tools, thoughts | Apache-2.0 | No |
| claude-code-handbook-ru | test document, text for training | CC0, the user's own | No |

Nothing here needs an agreement so far. The engine's own code is under the MIT licence (`LICENSE`). It does not cover the model's weights, which `README.md` tells how to fetch, nor the questions and texts of others named above.
