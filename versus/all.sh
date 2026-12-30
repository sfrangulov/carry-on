#!/bin/zsh
# All engines on the same questions, one question at a time, each only when the Mac is otherwise quiet; a run disturbed by other programs is done again. Results: versus/results-DAY.txt
cd "$(dirname "$0")/.."; out=versus/results-$(date +%F).txt; PY=.venv/bin/python; export LIMIT=165
quiet() { for i in {1..200}; do n=0; for k in 1 2 3; do [ -z "$($PY -c 'import sys; sys.path.insert(0, "versus"); import power; print(power.others(), end="")')" ] && n=$((n+1)); sleep 1; done; [ $n = 3 ] && return; sleep 4; done; }
run() { name=$1; shift; for try in 1 2 3 4; do quiet; r=$("$@" 2>/dev/null | grep "tok/s" | cut -c1-330); case $r in *"! others"*|"") echo "   disturbed: $name $r" | cut -c1-150 >> $out;; *) echo "$name | $r" >> $out; return;; esac; done; echo "$name: never undisturbed" >> $out; }
echo "== $(git log -1 --format=%h) $(date '+%F %H:%M'), $(pmset -g batt | head -1)" >> $out
for t in ${=TASKS_:-ru code edit long}; do
  [ $t = long ] && export LIMIT=420 || export LIMIT=165
  for g in 4 6 8; do run "ours, exact, $g GB" $PY versus/ours.py $g 200 $t; done
  for g in 4 8; do HOME_RULE=0.09 run "ours, --quick, $g GB" $PY versus/ours.py $g 200 $t; done
  [ -n "$OURS" ] && continue   # OURS=1: the rivals have not changed since their last run
  run "llama.cpp 4 GB" $PY versus/llama.py 200 "" $t -ngl 99 -cmoe -fit off --no-repack --moe-cache-mib 3815
  run "moe_offload 4 GB" $PY versus/moe_offload.py 4 200 $t
done
for t in ru code; do run "ours, exact, 4 GB, --pace 15" $PY versus/ours.py 4 200 $t 8 15; done
echo "== done $(date '+%H:%M')" >> $out
