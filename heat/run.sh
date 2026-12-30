#!/bin/zsh
# Power of the chip in four modes, there and back. 1.882 GB = one token; 2.82 GB = a block of 4 with 3 accepted.
B=$1
one() { local n=$1; shift
  if [[ $1 == 0 ]]; then local r="idle"; macmon pipe -s 30 -i 500 > $B.json
  else $B "$@" 20 > $B.txt & sleep 3; macmon pipe -s 30 -i 500 > $B.json; wait; local r=$(<$B.txt); fi
  jq -rs --arg n $n --arg r "$r" 'def m(f): (map(f)|sort|.[length/2|floor]*10|round/10); "\($n)  gpu \(m(.gpu_power)) W  ram \(m(.ram_power)) W  cpu \(m(.cpu_power)) W  gpu+ram \(m(.gpu_power+.ram_power)) W  sys \(m(.sys_power)) W | \($r)"' $B.json; sleep 3; }
modes=("idle   |0 0" "flatout|1.882e9 0" "calm-1 |1.882e9 25" "blocks |2.82e9 8.3333")
for i in 1 2 3 4 4 3 2 1; do m=$modes[$i]; one "${m%%|*}" ${=m##*|}; done
