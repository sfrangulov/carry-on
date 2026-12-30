#!/bin/zsh
# archive/run.sh WORKDIR: tokens of the sessions stay in WORKDIR, only the totals come out
cd ${0:h}/..; S=$1
command uv run -q --python 3.13 --with 'tokenizers<1' --with numpy archive/tokenize_sessions.py $S $S/tokenizer.json || exit 1
for cap in 8 16; do echo "== last 3 days, draft up to $cap"; $S/free_draft $S 3 $cap; done
