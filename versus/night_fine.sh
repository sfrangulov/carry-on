#!/bin/zsh
# night_fine.sh [FROM TO]: do the weights with 8 bits where they pay solve more tasks? The same questions as with the old ones, then the perplexity on texts at fixed revisions. About an hour at 4 GB; waits for the night and for a free model.
cd "$(dirname "$0")/.."; P=.venv/bin/python; T=$HOME/.cache/carry-on/texts; C=$HOME/.cache/carry-on
TAG=-fine GB=4 caffeinate -is $P versus/while_idle.py ${1:-1} ${2:-8} results/night-fine.txt <<X
humaneval | $P tests/humaneval.py results/humaneval-fine.jsonl 0
gsm8k | $P tests/public.py gsm8k exact 100
ifeval | $P tests/public.py ifeval exact 200
judge | uv run --no-project --python 3.13 --with absl-py,langdetect,nltk,immutabledict python tests/ifeval_judge.py
$(for t in ru en code; do for k in half fine; do echo "$t $k | env PACK=$C/qwen4-35b-a3b-4bit-$k $P studies/weights_test.py $T/$t.txt 5"; done; done)
X
