#!/bin/zsh
# fetch_benches.sh [FOLDER]: the public benchmarks at the revisions that were used, into ~/.cache/carry-on. The sums are checked.
set -e; D=${1:-~/.cache/carry-on}; mkdir -p $D/bench/instruction_following_eval $D/humaneval; G=https://raw.githubusercontent.com
get() { curl -sfL --retry 3 -o $2 $G/$1; [ -z "$3" ] || echo "$3  $2" | shasum -a 256 -c -; }
get openai/human-eval/463c980b59e818ace59f6f9803cd92c749ceae61/data/HumanEval.jsonl.gz $D/humaneval/HumanEval.jsonl.gz b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef
get openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl $D/bench/gsm8k_test.jsonl 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14
get hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl $D/bench/spec_bench.jsonl 4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04
I=google-research/google-research/b58316bfe718ba898b4a6f332624186b17140061/instruction_following_eval; get $I/data/input_data.jsonl $D/bench/ifeval.jsonl 67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49
for f in evaluation_lib instructions instructions_registry instructions_util; do get $I/$f.py $D/bench/instruction_following_eval/$f.py; done; echo "in $D"
