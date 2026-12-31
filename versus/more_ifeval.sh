#!/bin/zsh
# IFEval, questions 101 to 200 as well: the first hundred spoke for --quick (10 to 2), is that chance? Goes on where it stopped.
cd "$(dirname "$0")/.."; log=results/night-$(date +%F).txt; say() { echo "$(date '+%H:%M') $*" >> $log; }
say "ifeval to 200 with $(git log -1 --format=%h)"
GB=8 .venv/bin/python tests/public.py ifeval exact 200 > /dev/null 2>&1; say "ifeval exact to 200, exit $?"
.venv/bin/python tests/public.py ifeval quick 200 > /dev/null 2>&1; say "ifeval quick to 200, exit $?"
uv run --no-project --python 3.13 --with absl-py,langdetect,nltk,immutabledict python tests/ifeval_judge.py 2>/dev/null | grep '^results' | tee -a $log
