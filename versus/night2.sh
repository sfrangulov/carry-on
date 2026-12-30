#!/bin/zsh
# The second half of the night, with the engine as it is now: speed against itself of the evening, Spec-Bench twice, quality. Every step goes on where it stopped. night2.sh speed | quality
cd "$(dirname "$0")/.."; PY=.venv/bin/python; log=results/night-$(date +%F).txt; say() { echo "$(date '+%H:%M') $*" >> $log; }; keep() { grep -v '^\[tr' | tail -${1:-1} >> $log; }
say "$1 with $(git log -1 --format=%h), $(pmset -g batt | head -1)"
if [ $1 = speed ]; then
  OURS=1 zsh versus/all.sh; say "versus ours done"
  for r in 1 2; do for w in "exact 4" "exact 8" "quick 4"; do set -- ${=w}; $PY measure/quiet.py 60 > /dev/null; ROUND=-new$r $PY versus/spec_bench.py $1 128 5 $2 2>&1 | keep 7; say "spec-bench $w round $r done"; done; done
else
  GB=8 $PY tests/humaneval.py results/humaneval-new.jsonl 0 2>&1 | keep; say "humaneval exact done"
  GB=8 $PY tests/public.py gsm8k exact 100 2>&1 | keep; say "gsm8k exact done"; GB=8 $PY tests/public.py ifeval exact 100 2>&1 | keep; say "ifeval exact done"
  for b in gsm8k ifeval; do $PY tests/public.py $b quick 100 2>&1 | keep; say "$b quick done"; done
  uv run --no-project --python 3.13 --with absl-py,langdetect,nltk,immutabledict python tests/ifeval_judge.py 2>&1 | keep 2
fi
say "finished"
