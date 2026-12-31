# Carry-on: Qwen4-35B-A3B in the hand luggage of a 16 GB Mac

*По-русски: [README.ru.md](README.ru.md)*

An engine of our own that runs a model of 35 billion parameters, which asks for about 35 GB of memory, on an M2 Pro with 16 GB. It holds 6 GB. No expert is skipped, after the installation it needs no network. Built on 30 and 31 December 2026.

## In short

**The idea.** Qwen4-35B-A3B is a mixture of experts: for one token it uses 320 of its 10,240 experts, 0.57 GB of 18. So the experts used most stay in memory and the SSD brings the others in time. Its n-gram table (11.5 GB) stays on the SSD too, 16 short rows are read for a token. What is left, 1.5 GB of common layers, is always in memory.

**What does the work.** MLX with kernels of ours reads the text. A Metal core of about 600 lines writes the answer. Around them are a chat, a server that speaks the OpenAI chat API and the coding agent pi.

**What came out**, on the same Mac, tokens a second:

| | Russian prose | Code | Edit of code | Memory |
|---|---|---|---|---|
| Carry-on, 8 GB for experts | 57 | 59 | 77 | 9.7 GB |
| Carry-on, 4 GB for experts, the default | 43 | 36 to 38 | 39 | 6.0 GB |
| llama.cpp, its best way | 9 | 8 | 7 | 4.5 to 6.4 GB |

**What it is not.** Not a general engine: one model, text only, one question at a time, Apple silicon only and tried on one Mac.

## Install

Needed: a Mac with Apple silicon and 16 GB, 70 GB of free disk (32 stay), [uv](https://docs.astral.sh/uv/), the command line tools of Xcode (`xcode-select --install`). Tried from an empty folder on 2026-12-31 with macOS 26.7.1, only the model of step 2 was already on the disk. The common layers, the embeddings, the head and one layer of experts came out the same to the byte as in the pack in use, the server answered.

```
git clone https://github.com/sfrangulov/carry-on && cd carry-on

# 1. Python and the libraries, at pinned versions: some seconds
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. The model, 32.2 GB
.venv/bin/hf download lmstudio-community/Qwen4-35B-A3B-MLX-4bit --revision 6a3a6ed7b4200b658fb10b690d869272e93cb598
#    it prints the folder of the model: put it in place of MODEL below

# 3. Two small parts of other builds, 1.7 and 0.9 GB: the look-ahead head and the layers for which 8 bits pay
.venv/bin/python fetch.py head fine

# 4. The pack: every expert a piece of its own, the n-gram table by rows. Some minutes, 30 GB
C=~/.cache/carry-on
.venv/bin/python carry.py pack MODEL $C/qwen4-35b-a3b-4bit-half
PACK=$C/qwen4-35b-a3b-4bit-half .venv/bin/python carry.py head $C/head-bf16.safetensors
.venv/bin/python carry.py fine $C/qwen4-35b-a3b-4bit-half $C/fine-8bit.safetensors

# 5. Does it work?
./carry-on chat
```

The core builds itself with clang at the first start. The engine uses the pack `qwen4-35b-a3b-4bit-fine`; it shares the experts with the first one by hard links, so both together take 34 GB. `PACK=FOLDER` starts the engine with another pack.

After that these can be deleted: the model of step 2, `head-bf16.safetensors`, `fine-8bit.safetensors` and the folder `qwen4-35b-a3b-4bit-half`. The pack holds the tokenizer and the settings too.

Without the head everything works, only slower. Whose the parts are and on what terms: `SOURCES.md`.

## Use

```
./carry-on chat              # in the terminal: /file, /think, /new, /quit
./carry-on serve             # OpenAI chat API at http://127.0.0.1:8765/v1
```

| Option | Meaning |
|---|---|
| `--gb 4` | memory for experts at most, the rest takes 2 GB more. 8 is the quickest, for a Mac with little else open. When macOS stays short of memory for 12 seconds the engine gives a quarter back, in a critical moment more, down to 2 GB; it takes the memory again between two answers. The text does not depend on it |
| `--pace 15` | not more tokens a second than this: under 8 watts in place of about 20, a cool Mac |
| `--quick` | **not the exact model**: an expert with a small say that is not in memory is left out instead of waited for. See "Quick mode" |
| `--idle 15` | after so many minutes without work the model leaves the memory; back in 2.4 s |
| `--no-think` | answers without thoughts |
| `--foreign` | Chinese and Korean words are not held back in other texts, see "Foreign words" |
| `--no-save` | nothing is written to the disk |

Long texts read once are kept in `~/.cache/carry-on/states-fine` (token numbers and the model's state, up to 6 GB, on this Mac only): the text can be restored from them, so use `--no-save` for private papers. The server listens on this Mac only and refuses pages from other sites.

### As an agent in pi

The [pi](https://pi.dev) coding agent talks to the server as to any OpenAI API (`brew install pi-coding-agent`, tried with 1.12.0). It has to know the server: copy `pi-models.json` to `~/.pi/agent/models.json`, or add its provider `carry-on` to yours. Then

    ./carry-on serve &
    pi --model carry-on/qwen4-35b-a3b --thinking low

**pi asks for no permission**, it does whatever you may do. On the author's Macs `my pi` does all of this: it starts the server when none runs and opens pi in the folder it is called from (`--fast` for 8 GB, `--sandbox` keeps pi in the folder without internet, `--status`, `--stop`; code in the private repository `my`).

Level of thinking: low. With high the model solved the trial task too, but took over 4 minutes; with low 139 seconds in the last run. The level stands in the first line of what the model reads, so a change in the middle of a talk makes it read all of it again.

## How it works

Writing:

1. **A pool of experts.** One piece of memory holds the experts used most in the last 2, 20 and 200 tokens. The SSD writes straight into it, the GPU reads straight from it, nothing is copied. 15% fewer reads than "last used stays".
2. **One command for a whole pass.** The GPU does not go back to the processor between layers. It writes down which experts it wants and waits on a flag in shared memory until they are there. The commands of the next pass are written while the GPU still works on this one: 0.06 ms of preparation in place of 0.95.
3. **No idle waiting.** While the SSD brings an expert, the GPU computes the others of that layer for good. Then it goes on without the late one for one layer, only to learn what that layer will want; this draft is thrown away and the real result stays the same to the bit. With `--pace` up to 20, where there is time, the draft is off: it costs energy.
4. **Readers that stay awake.** The SSD needs 0.5 ms for an expert, waking a sleeping thread another 0.2. Three threads stay awake while the engine writes and go to sleep 20 ms after it.
5. **The model's own look-ahead head.** Qwen4 comes with a small head that guesses the token after the next one; the MLX build leaves it out. Ours is in 4 bits with 64 of its 256 experts, 143 MB. It chooses among the 65,536 most frequent tokens only: 1.0 ms a guess in place of 2.5, right as often as before. It proposes up to two tokens when it is at least half sure. Every guess is checked by the model itself, so the text does not change.
6. **An expert is read once for all tokens of a pass.** Four neighbouring tokens ask for 32 experts, only 19 of them different. Together with inner loops the compiler had left rolled up, a pass of four tokens fell from 36 ms on the GPU to 29, one of two from 22 to 20.
7. **The text as its own draft.** When the last three tokens have stood in the text before, what followed them then is proposed again and checked in one pass. Good for edits of code.
8. **One throw of the dice for both.** With a temperature the head and the model draw with the same random number, known for every place in the text beforehand. Guesses come true more often and the answers keep exactly the model's distribution: 2 to 8% quicker. The same `seed` gives the same text. Choosing a token out of 248,320 takes 0.3 ms; until 2026-12-31 it took 1.5, about 4.6 ms a pass. The speeds in this file are greedy and never had that loss, but every talk with a temperature did, pi among them: the change made it 3.8% quicker with 4 GB and 6.8% with 8 (`measure/choose.py`, a Russian and a code question, two seeds).
9. **float16 in place of bfloat16.** An M2 has no bfloat16 in hardware. All scales of the experts fit float16 without loss and the products run 1.45 times quicker, with 11 bits in place of 8.

Reading:

10. **The text stands still, the model rides past it.** Layer after layer comes from the SSD while the one before is computed. The router's wishes go first, the rest follows by worth while there is time. What the pool holds is copied from there. A piece of 300 tokens, usual for an agent, needs half the experts of a layer and takes half the time of bringing all.
11. **Sparse attention that reads its keys once.** Every token looks at its own 512 blocks of 4 tokens. Eight heads share keys and values, so one threadgroup serves all eight where they lie: 15 ms in place of 76 after 61,000 tokens. It is hardly slower in a long talk than in a short one.
12. **Wide pieces for the experts.** Attention and recurrence go by 512 tokens, the experts by 2,048: a quarter less time for them. The GPU always has the next piece in its queue.
13. **A talk lies in memory once.** MLX adds to it while it reads, the core goes on in the same place while it writes, bookmarks are only a length over it (`Memory` in `carry.py`). Before, each answer began and ended with a copy. Whoever goes on from the middle of a talk gets a place of their own, or, if little is lost, takes the place of what followed. With 61,000 tokens and 2 GB for experts the engine holds 6.0 GB while writing in place of 8.1. All numbers are the same to the bit (`tests/once_test.py`, `tests/ways_test.py`).
14. **A long text in rides of 8,192 tokens.** The streams of a text take 16 KB a token and stood in memory twice. The cuts fall where the pieces of a whole text have theirs, so nothing changes in the numbers: 61,000 tokens at once need 6.8 GB in place of 8.9 and come at 483 tokens a second in place of 443.

## Weights, 2026-12-31

Until this day the engine ran the usual MLX build: 4 bits for everything but the router. It computed these weights rightly, but the weights themselves were poor. Perplexity, pieces of 1,024 tokens, the second half of each is scored (`studies/weights_test.py`), smaller is better:

| Text | 4 bits everywhere | The same weights, mlx-vlm's own code | **Now** | Unsloth UD-IQ4_XS in llama.cpp |
|---|---|---|---|---|
| Russian, article on Baikal, 6 pieces | 7.21 | 8.18 after 3 pieces, where ours had 8.33 | **5.96** | 5.72 |
| Python, 6 pieces | 1.607 | | **1.477** | 1.450 |
| Russian, article on tea, 5 pieces | 9.20 | | **7.38** | |
| English, article on lighthouses, 5 pieces | 8.14 | | **6.84** | |
| Python, another file, 5 pieces | 1.826 | | **1.591** | |

The first two texts served to choose the layers, the last three only to check the choice. For a repetition `studies/weights_texts.py` brings the last three at fixed revisions. The figures above were taken on the same articles as another program had cut them out, so expect a small difference. The measurement has not been repeated on the fixed revisions yet. Each group of layers alone in 8 bits, Russian, 3 pieces (`studies/finer_test.py`):

| Group | Perplexity, 8.33 without | More memory |
|---|---|---|
| Hyper-connections | 6.91 | 0.17 GB |
| Attention and recurrence | 7.55 | 0.65 GB |
| Keys and values of the n-gram table | 8.21 | 0.01 GB |
| Output matrix | 8.22 | 0.25 GB |
| Token embeddings | 8.24 | none, they are read from the disk |
| Router unpacked | 8.36 | 0.02 GB |
| Shared expert | 8.48 | 0.06 GB |
| All of them | 6.66 | 1.17 GB |

So the hyper-connections, the embeddings and the n-gram keys and values are in 8 bits now. All groups together would bring 5.87 in place of 5.96 on the first text for 1 GB more. The experts stay as they were; Unsloth keeps a third of each in 5 bits, which was not tried here.

The speed is the same, two runs each in turns: Russian 42.8 and 43.0 tokens a second before, 44.6 and 42.7 after; code 35.0 and 34.9 before, 36.1 and 36.0 after. The engine holds 5.96 GB in place of 5.79. With the old pack the changed engine gives the same bits as before (19 fingerprints of `tests/once_test.py`).

## How a token is chosen

Thoughts are drawn at temperature 1.0, top_p 0.95, top_k 20, the answer after them at 0.7, 0.8, 20. These are the values the makers of Qwen4 advise for the two cases; `generation_config.json` holds only the first. Until 2026-12-31 the engine used it for both. What a program asks for holds for thoughts and answer alike (`tests/calm_test.py`).

Broken words in Russian answers, six tasks with four draws each (`studies/slips_draw.py`, `studies/slips_count.py`). Counted are words that mix the two alphabets:

| Temperature, top_p | Old weights | New weights |
|---|---|---|
| 1.0, 0.95 | 3 in 2,244 Russian words | 2 in 2,458 |
| 0.7, 0.80 | 3 in 3,580 | 0 in 2,517 |
| 0.4, 0.80 | 1 in 3,084 | 0 in 2,147 |

The counts are small: they point the same way as the perplexity but prove little by themselves. The old weights had up to eight draws a task at 0.7 and 0.4. Mixed words are known of Qwen4 in other engines too ([issue 15](https://github.com/QwenLM/Qwen4/issues/15)), so they will not vanish wholly. A word that is broken once is copied in later turns of the same talk: start a new one.

A file or a question may name the model's control marks, `<|im_end|>` for one. They reach the model as plain letters and do not end the turn (`tests/marks_test.py`).

## Foreign words

Qwen4 drops Chinese and Korean words into Russian sentences: «Хочешь, я挖ну глубже». This is the model, not the engine: others count it with full 16-bit weights in vLLM and SGLang too ([discussion 45](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/45)). At the places where they slipped into real answers the core and MLX give them the same odds (`tests/cjk_test.py`, the last 3,000 tokens of the talk). In the whole talk of 14,500 tokens they stood first, second and sixth among the candidates, from the state kept over many turns as from a fresh reading (`studies/cjk_talk.py`).

The chat and the server hold these words back: a token with such letters gets 4 less in its logit when the one before it has none. In three Russian answers, 790 tokens at temperature 1, 1.9 slips were to be expected in 1,000 places, with the rule 0.00 (`tests/shy_test.py`). Chinese, Japanese and Korean that was asked for came out the same in 4 of 5 greedy answers; in the fifth a gloss changed, so the rule is off when the question speaks of these languages or is written in them. Here the answers leave the model's exact odds; `--foreign` brings them back. English words in the middle of a Russian sentence are not caught. The speed and quality figures in this file were taken without the rule.

## Quick mode

`--quick` leaves the chair of a missing expert empty when its say in the layer is small (the root of the sum of the squared shares left out stays below 0.09). It writes about 15% quicker at 4 GB. The answers are then those of a slightly different model and depend on what happens to lie in memory: of 65 answers only 14 were the same in two rounds. The tests below show no loss, but they are too small to prove there is none. That is why it is off by default and why its figures stand apart.

## Speed, 2026-12-31

M2 Pro, 16 GB, mains power. Greedy, thoughts off, answers of 200 tokens, one engine at a time, runs that other programs disturbed were done again (`versus/all.sh`, figures in `versus/results-DAY.txt`). Tokens a second:

| Engine | Russian prose | Code | Edit of code | After 6,165 tokens | J a token | Own memory |
|---|---|---|---|---|---|---|
| **Exact, `--gb 8`** | 56.6 | 58.9 | 76.9 | 46.3 | 0.31 to 0.49 | 9.7 GB |
| **Exact, `--gb 6`** | 52.8 | 50.6 | 59.8 | 39.4 | 0.35 to 0.75 | 7.8 GB |
| **Exact, `--gb 4`, the default** | 43.5 | 38.2 | 39.2 | 31.2 | 0.42 to 0.89 | 5.8 GB |
| llama.cpp 1.2.0, its best way (`--cpu-moe --no-repack --moe-cache-mib 3815`) | 8.8 | 7.5 | 6.6 | 7.9 | 0.59 to 0.76 | 4.5 GB, 6.4 with pages of the file |
| mlx-vlm 0.8.6 `moe_offload`, 4 GB, the n-gram table moved to the disk by us (without that it runs out of memory) | 7.6 | 5.5 | 4.6 | always disturbed | 1.26 to 1.98 | 7.1 GB |

Measured with the old weights; with the new ones the speed is the same and the memory 0.17 GB more. Power is the whole chip by macmon, without the SSD. The rivals were run once, at 4 GB; with 8 GB they were not tried.

Spec-Bench, 65 questions of 13 kinds, answers of 128 tokens, two rounds (`versus/spec_bench.py`):

| | Round 1 | Round 2 | Kinds of questions, slowest to quickest |
|---|---|---|---|
| Exact, `--gb 8` | 54.3 | 55.1 | 48 (coding) to 66 (extraction) |
| Exact, `--gb 4` | 33.5 | 33.6 | 27 (roleplay) to 41 (extraction) |
| `--quick`, `--gb 4` | 38.4 | 38.9 | 34 (rag) to 45 (extraction) |

In the exact mode all 65 answers were the same to the letter in both rounds and with 4 and 8 GB. The first token of a short question comes after about 1.3 s.

**8 GB is for a Mac that has little else to do.** The engine then holds 9.7 GB of 16, macOS moves idle programs to the swap file. A long talk needs memory of its own. Beyond about 10 GB in all reading falls to a third, so in talks over 6,000 tokens the server gives the experts 6 GB, over 24,000 tokens 4 GB, over 70,000 tokens 3 GB. A minute after the talk they have their 8 GB back. The column "After 6,165 tokens" was measured without this rule. 10 GB was tried and is slower than 8.

## Quality, 2026-12-31

The figures of this chapter, of Spec-Bench and of the long talks were taken with the old weights.

Two questions: does the engine compute the model rightly? Does the model still solve tasks?

| Exactness | Result |
|---|---|
| Passes of 1 to 8 tokens, experts late or in time, run ahead 0 to 2 layers | the same bits |
| Pool of 3 or 5 GB, changed in the middle of an answer | the same bits |
| Writing, 100 tokens, KL from the same weights in float32 | core 0.018, MLX 0.015; the same first choice 0.93 and 0.91 |
| Core against MLX, 900 tokens of text and of code | loss -0.003 +- 0.009 and -0.006 +- 0.004: no worse |
| Reading, 2,499 tokens of code, KL from float32 | 0.0053; in bfloat16, as the model is published, 0.0111 |

KL is the distance between the distributions of the next token. Float16 itself is noisy in this model: the core and MLX name the same next token 93 to 97 times of 100, so two right engines give different texts of the same worth.

| Tasks, greedy, thoughts off | Exact | `--quick` |
|---|---|---|
| HumanEval, 164 functions with hidden tests | 153 | 149, measured before the last changes, when exact had 152 |
| GSM8K, first 100 questions, school maths | 96 | 97 |
| IFEval, first 200 prompts, did all it was told, judged by Google's code | 140 | 146 |

On IFEval the first hundred prompts spoke for `--quick` (78 to 71), the second hundred for the exact mode (69 to 68). So neither mode is shown to be better. The judge guesses languages at random now and then, a count can differ by one.

The bigger Mac was not at hand: the comparison is with the same weights computed by MLX and in float32 on this Mac, not with answers from there.

## Long agent work

A real task through the server (`tests/agent_test.py`): 5,300 tokens of instructions and tools, a small project with two bugs, a new method to add, thoughts on, 4 GB. The model looks round, edits and runs the tests by itself; hidden tests judge it.

| | Exact, `--gb 4` | Exact, `--gb 8` | `--quick`, `--gb 4` | llama.cpp, its best way |
|---|---|---|---|---|
| Result | solved, no bad calls | solved, no bad calls | solved, no bad calls | solved, no bad calls |
| Time | 75 s, 8 turns | 53 s, 7 turns | 61 s, 8 turns | 236 s, 5 turns |
| Writing | 1,634 tokens at 27.0 tok/s | 1,598 at 39.0 | 1,549 at 31.6 | 701 at 6.1 |

One run each. Ours had the instructions saved from an earlier run; read afresh they take about 13 seconds. llama.cpp read them in that time: 120 of its seconds are reading. Other programs were at work at its end.

A talk that grows by about 5,500 tokens a turn (`tests/long_test.py`); a turn is reading the new part and writing a call of 38 tokens:

| Length of the talk | A turn, `--gb 4` | Reading, writing | A turn, `--gb 8` | Reading, writing |
|---|---|---|---|---|
| 5,900 | 16.3 s | 479 and 24 tok/s | 17.0 s | 437 and 36 tok/s |
| 11,100 | 12.9 s | 475 and 25 | 15.1 s | 390 and 33 |
| 16,300 | 12.4 s | 493 and 24 | 14.7 s | 405 and 29 |
| 22,500 | 15.8 s | 458 and 21 | 18.2 s | 383 and 25 |
| 28,900 | | | 18.5 s | 402 and 20 |

So for an agent that reads much and writes little 4 GB is as good as 8. Only what is new in a turn is read. When the server ends or lets the model go after 15 idle minutes, the newest talk goes to the disk and is not read again.

**Up to 128,000 tokens** (`tests/deep_test.py`): a text of real code, six made-up facts hidden from 2% to 97% of its depth, asked for one after another.

| Tokens | Experts | Found | Reading | Writing after it | The server holds | At most |
|---|---|---|---|---|---|---|
| 12,000 | 4 GB | 6 of 6 | 466 tok/s | not measured | 6.2 to 6.7 GB | 6.7 GB |
| 115,000 | 3 GB | 6 of 6 | 416 tok/s | 23 and 28 tok/s | 7.5 to 7.9 GB | 8.5 GB |
| 128,000 | 4 GB, before the rule for long talks | 6 of 6 | 347 tok/s | 25 and 32 tok/s | 9.2 to 9.4 GB | 10 GB, macOS short of memory |

One run each. Six facts are few: this shows that nothing is lost on the way, not how well the model reasons over so long a text.

The table starts with an empty engine, so the whole text is read at once. An agent's talk grows bit by bit and never pays this in one go, unless its state was lost.

**In pi.** Two small tasks with hidden tests (`tests/pi_test.py`), 2026-12-31, mains power, `--gb 4`, thoughts low, five runs in a row: 4 solved, 82 to 220 s, mean 153, 3,081 tokens written on average. The lost run failed the three tests of what the function returns; what the script prints was right. Its files are gone, so the cause is not known for sure. Earlier runs on the first task alone, with a longer prompt and partly on battery: thoughts high solved it but took over 4 minutes, low solved 1 of 2 (the other was stopped at 4 minutes), off solved 1 of 2 and said "all tests passed" about the one it lost. With the new weights both tasks were solved, one run each: 139 and 86 s.

Neutrino-2, a model of 4.8 GB, was tried beside it: 5 of 5 on the same tasks in 87 s on average, but in long lists it repeats itself without end. It was not kept.

## How it came about

How the speed came, 4 GB for experts unless said, Russian prose and code in tokens a second:

| When | What was added | Writing | Reading |
|---|---|---|---|
| 30 Dec, afternoon | **The conveyor**: the text stands still, layer after layer rides past it from the SSD. It read a document of 12,000 tokens in 3.1 GB and answered three questions right | one token in 3.3 s | 237 |
| Evening | **A pool of experts and a Metal core** that gives the GPU one command for a whole pass; running ahead while the SSD works | 34 and 27 | 280 |
| | **float16** in place of bfloat16, which an M2 does not have in hardware | 37 and 27 | 320 |
| | Chat, server, saved states, tests against MLX and float32 | | |
| Night | **The model's own look-ahead head**, passes written down ahead, our own sparse attention, wide pieces for the experts | 41 and 35 | 576 |
| | Experts read once for all tokens of a pass, loops unrolled, no GPU work thrown away, two guesses in place of one | 43 and 38 | |
| | **8 GB for experts**: a third of the misses | 57 and 59 | |
| 31 Dec, morning | pi; choosing a token 5 times quicker; Chinese words held back | | |
| Midday | A talk lies in memory once; 128,000 tokens tried | | 347 to 483 in long texts |
| Afternoon | **Better weights**: 8 bits where they pay, 13 to 20% less perplexity; a calmer answer | the same | |

What we learned on the way:

- **Measure before building.** The two networks that were to name experts ahead looked right on paper. One run with perfect hints showed that even they would bring only 22%.
- **Compare with something outside.** Every test said that the engine computes its weights rightly. It does. How poor the weights were showed only against another packing.
- **Repeat, in turns, on a quiet Mac.** Other programs change a figure by a third. Each run writes down who else was at work, a disturbed one is done again.
- **An early "impossible" was wrong.** 60 tokens a second looked out of reach at 41. A larger pool and four small wastes found by looking at single milliseconds brought most of it.

## What did not pay

| Idea | Why it was dropped |
|---|---|
| A small network that names the next experts (`studies/oracle`) | catches 26% of the misses with 40 names. Even hints that are never wrong would bring 22%, hints as good as the network's bring nothing |
| Eviction learned from traces, by layer or by a network | 2% fewer reads than our rule. Knowing the future would halve them |
| The Neural Engine beside the GPU (`studies/ane`) | works only with 16-bit weights, four times the memory; 4 bits fall back to the CPU |
| Products over more rows at once, half-size registers, fewer barriers | slower, or no difference: short passes are bound by the memory's speed |
| Naming experts from the text of the last token, or two layers ahead by a linear map | finds 20 to 35%, most reads for nothing |
| Running ahead two layers in place of one | 1 to 2% quicker for 7 to 9% more energy |
| The model checks its own code and mends it (`solve.py`) | 154 of 164 in place of 152: not proven |
| Another eviction rule for a larger pool | 14 rules tried at 4, 6 and 8 GB, none better by more than 1% |
| 10 GB for experts | macOS runs out of memory, slower than 8 |
| A pool that grows by itself while memory is free | macOS counts as free what other programs lose to compression: the engine took 11 GB and pushed the Mac into swap. Now `--gb` is a ceiling |
| A small pool for every long reading, the full one for the writing after it (`measure/long_read.py`) | reading 460 tokens a second in place of 330, but the way back costs 5 seconds a turn |
| A near equal from memory in place of a missing expert, or a small "portrait" of it (`tests/home_test.py`, `studies/portrait.py`) | 1.3 to 1.6 times quicker, but no closer to the exact answer than an empty chair. The empty chair stayed, as `--quick` |
| Splitting an expert's read into parts | the SSD needs 0.5 ms for one expert either way |
| A bolder `--quick` (0.2 in place of 0.09) | 54 tokens a second, but the answers in Russian move visibly |
| Unpacking weights to 16 bits for reading | 5 to 15% a product for four times the memory |
| A draft copied from past sessions (`studies/archive`, 21.8 million tokens, only on this Mac) | 1.26 tokens a pass in place of 1.22 in prose, 1.76 in place of 1.72 in code |
| A draft network (DFlash2, 0.8 GB), training it at night on one's own tasks | the ready one was no better than (7) on our tasks, so nothing was trained |
| The recurrent layer in leaps of 64 tokens (`studies/leap`) | right, but 4.5 ms for 512 tokens in place of 1.9 |
| Rust for the Python part | at most 2 of 29 ms a token were outside the GPU and the SSD; most of that is gone (2), with a temperature (8) too |
| 8 bits for all common layers | 1.5% better than for the chosen ones, for 1 GB more and more to read for every token |
| Another engine for the same Mac: [Splash](https://github.com/incoai/splash) | needs an M3 or newer |
| Another model as the agent: Neutrino-2, 4.8 GB | 5 of 5 on the two tasks in 87 s on average, but in long lists it repeats itself without end |

## Not tried yet

None of these was built. The first four are the ones to begin with.

- **The large quality tests on the new weights** (HumanEval, GSM8K, IFEval). Only then is it known what the better perplexity is worth in tasks.
- **5 bits for one of the three matrices of an expert**, as Unsloth does. 8% more to read from the SSD, a new kernel in the core.
- **The n-gram table in 8 bits.** It lies on the SSD, so it costs disk and no memory.
- **Holding back Latin words in Russian text**, as it is done with Chinese ones. Others got from 32 answers with a slip to 3 to 5 of 51 with it.
- Several jobs at once: four different answers in one pass share the reading of the weights. Nothing is thrown away. While one waits for the SSD the GPU works on another.
- To stop thinking when the answer no longer changes.
- Rows of the n-gram table trained on one's own names and terms, about 80 MB for 5,000 of them.
- Reading without MLX: at most 0.28 GB less and three packages fewer. To be thought over separately.

## Repeat the measurements

All of it runs without a network once the data is there. One GPU job at a time, nothing else at work, mains power; `measure/quiet.py` waits for a quiet Mac.

```
zsh tests/fetch_benches.sh                       # the public benchmarks at the revisions used here
.venv/bin/python studies/weights_texts.py        # the texts for the weights
```

| Question | Command |
|---|---|
| Speed against the rivals | `zsh versus/all.sh`: needs `llama-server` and `macmon` from Homebrew and the rivals' weights, an hour or more |
| Our speed alone, some minutes | `.venv/bin/python versus/ours.py 4 200 ru,code,edit` |
| Spec-Bench | `.venv/bin/python versus/spec_bench.py exact 128 5 8` |
| Quality on tasks | `zsh versus/night2.sh quality`, one to two hours; `zsh versus/night_fine.sh 1 8` waits for the night and gives way to whoever uses the server |
| Quality of the weights | `PACK=FOLDER .venv/bin/python studies/weights_test.py ~/.cache/carry-on/texts/ru.txt 5` |
| Is the core right? | `tests/core_test.py`, `tests/block_test.py`, `tests/quality.py FILE`, `tests/truth_test.py` |
| Is the state right? | `tests/once_test.py`, `tests/ways_test.py`, `tests/saved_test.py`, `tests/broken_test.py`, `tests/resize_test.py` |
| Is the server right? | `./carry-on serve &`, then `tests/api_test.py`, `tests/rough_test.py`; `tests/leave_test.py` starts its own |
| Is the choice of a token right? | `tests/pick_test.py`, `tests/dice_test.py`, `tests/calm_test.py`, `tests/marks_test.py`, `tests/shy_test.py` |
| Agent work | `tests/agent_test.py`, `tests/pi_test.py low`, `tests/long_test.py 4 5500`, `tests/deep_test.py 115000` |

Every script says in its first lines what it asks and what its words mean. What came out lies in `results/` and `versus/results-DAY.txt`.

## Limits

- 60 tokens a second are passed on edits of code and on 14 of 65 questions of Spec-Bench, with 8 GB. The mean there is 55. A pass keeps the GPU busy for 16.5 ms with one token and 20 with two; the rest is waiting for experts that are not in memory.
- Reading is bound by the GPU. Pieces under about 1,000 tokens are bound by the SSD as well: any text over 100 tokens brings nearly the whole model past, 2 to 3 seconds.
- Through the server with 8 GB six different questions in a row came at 40 to 54 tokens a second: every new topic brings its own experts.
- One question at a time; others wait. Text only, no pictures. One model: the shaders know its sizes.
- llama.cpp uses another 4-bit packing (UD-IQ4_XS) of the same model, by the perplexity still a little better than ours.
- Others report that from about 100,000 tokens on the model tends to repeat tool calls, in every engine. For agent work a new talk is better than a very long one.
- A talk of 128,000 tokens takes 1.7 GB for what attention remembers. The model itself allows a million; more than 128,000 was not tried.
- Outside the GPU's memory the server holds 0.28 GB: Python, MLX and the tokenizer. That is about all there is to win by reading without MLX.

## Files

`fetch.py` the parts from the network; `carry.py` weights, pool, reading, writing loop; `look.py` sparse attention for reading; `core/` and `core.py` the Metal core; `talk.py` chat template, saved states, tools; `serve.py` chat and server; `solve.py` the model checks its own code. `tests/` exactness, quality, server; `measure/` speed and energy; `versus/` rivals and Spec-Bench (`versus/all.sh`, `versus/night.sh`); `studies/` experiments of the way here, some need older commits; `results/` what came out. `SOURCES.md`: what is not ours and on what terms. `LICENSE`: MIT, for our own code.
