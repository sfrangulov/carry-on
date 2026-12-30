#!/bin/zsh
# A night of measurements, one after another; every step goes on where it stopped. night.sh speed | quality
cd "$(dirname "$0")/.."; PY=.venv/bin/python; log=results/night-$(date +%F).txt; say() { echo "$(date '+%H:%M') $*" >> $log; }; keep() { grep -v '^\[tr' | tail -${1:-1} >> $log; }
say "$1, $(pmset -g batt | head -1), $(sysctl -n vm.swapusage | cut -c1-60)"
if [ $1 = speed ]; then
  for r in 1 2; do for w in "exact 4" "quick 4" "exact 6"; do set -- ${=w}; $PY measure/quiet.py 60 > /dev/null; ROUND=-r$r $PY versus/spec_bench.py $1 128 5 $2 2>&1 | keep 7; say "spec-bench $w round $r done"; done; done
  zsh versus/all.sh; say "versus done"
else
  $PY tests/solve_test.py results/solve.jsonl 2>&1 | keep; say "solve done"
  for b in gsm8k ifeval; do for w in exact quick; do $PY tests/public.py $b $w 100 2>&1 | keep; say "$b $w done"; done; done
  uv run --no-project --python 3.13 --with absl-py,langdetect,nltk,immutabledict python tests/ifeval_judge.py 2>&1 | keep 2
fi
say "finished"
