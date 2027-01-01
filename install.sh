#!/bin/zsh
# install.sh: everything from an empty folder to an answer. Goes on where it stopped; what is there already is left as it is.
# Fetches 51 GB, needs 100 GB of free disk on the way, 27 GB stay once the rest is deleted (it says how at the end).
set -e; cd "$(dirname "$0")"; C=~/.cache/carry-on; B=$C/qwen4-35b-a3b; P=.venv/bin/python; mkdir -p $C
say() { print -P "\n%B$1%b"; }
[[ $(uname -m) = arm64 ]] || { echo "! a Mac with Apple silicon is needed"; exit 1; }
xcode-select -p >/dev/null 2>&1 || { echo "! the command line tools are missing: xcode-select --install"; exit 1; }
command -v uv >/dev/null || { echo "! uv is missing: https://docs.astral.sh/uv/"; exit 1; }
free=$(df -g ~ | awk 'END { print $4 }'); [[ -e $B-gsq/index.json || $free -ge 100 || -n $ANYWAY ]] || { echo "! $free GB of disk are free, 100 are needed on the way (less if a part is there already: ANYWAY=1 ./install.sh)"; exit 1; }

say "1 of 5: Python and the libraries"
[[ -x $P ]] || uv venv -q --python 3.13 .venv; uv pip install -q --python $P -r requirements.txt

if [[ ! -e $B-gsq/index.json ]]; then
  say "2 of 5: the model, 32.2 GB, then the trained experts, 16.6 GB"
  get() { .venv/bin/hf download "$@"; GOT=$(.venv/bin/hf download "$@" --quiet 2>/dev/null | tail -1); [[ -e $GOT ]] || { echo "! not downloaded: $1"; exit 1; } }
  get lmstudio-community/Qwen4-35B-A3B-MLX-4bit --revision 6a3a6ed7b4200b658fb10b690d869272e93cb598; M=$GOT
  get ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf --revision 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121; G=$GOT

  say "3 of 5: small parts of other builds, 3.4 GB"
  for x in head:head-bf16 fine:fine-8bit outputs:outputs-bf16; do [[ -e $C/${x#*:}.safetensors ]] || $P fetch.py ${x%:*}; done

  say "4 of 5: the pack, some minutes"
  # each is made in NAME.part and gets its name when it is whole
  new() { [[ -e $1 ]] && return 1; N=$1.part; rm -rf $N; }
  if new $B-4bit-half; then $P carry.py pack $M $N; $P carry.py head $C/head-bf16.safetensors $N; mv $N $B-4bit-half; fi
  if new $B-4bit-fine; then $P carry.py fine $B-4bit-half $C/fine-8bit.safetensors $N; mv $N $B-4bit-fine; fi
  if new $B-4bit-finer; then $P small.py outputs $B-4bit-fine $N $C/outputs-bf16.safetensors; mv $N $B-4bit-finer; fi
  if new $B-gsq; then $P small.py trained $B-4bit-finer $N $G; mv $N $B-gsq; fi
fi

say "5 of 5: does it answer?"
echo "Say in one short sentence what a pelican eats." | ./carry-on chat --no-think --no-save
say "Ready: ./carry-on chat in the terminal, ./carry-on serve for other programs."
echo "These can go now, the pack does not need them (see first what each one is):"
for f in $B-4bit-half $B-4bit-fine $B-4bit-finer $C/{head-bf16,fine-8bit,outputs-bf16}.safetensors; do [[ -e $f ]] && echo "  rm -r $f"; done
echo "  .venv/bin/hf cache rm model/lmstudio-community/Qwen4-35B-A3B-MLX-4bit model/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
