#!/bin/sh
# Two models as agents in pi, the same two tasks, each in its sandbox: Neutrino-2 (thoughts medium, its default) and Qwen4 in this engine (low). One model in memory at a time.
cd "$(dirname "$0")/.." && export BOX=1; N=$HOME/projects/test/neutrino-2; run() { for w in shop logs logs shop logs; do WORK=$w .venv/bin/python tests/pi_test.py "$1" 240 | tail -${TAIL:-2} | cut -c1-900; done; }
stop() { for p in 8000 8765; do lsof -ti tcp:$p -sTCP:LISTEN | xargs kill 2>/dev/null; done; sleep 3; }
up() { for i in $(seq 60); do curl -sf -m 2 "$1" >/dev/null && return; sleep 1; done; echo "! $1 does not answer"; exit 1; }
curl -sf -m 2 http://127.0.0.1:8000/v1/models >/dev/null || { stop; "$N/serve.sh" >"$N/serve.log" 2>&1 & up http://127.0.0.1:8000/v1/models; }
export NOSERVER=1 MODEL=neutrino/neutrino-2; run medium; stop
./carry-on serve --gb 4 >"$HOME/.cache/carry-on/serve.log" 2>&1 & up http://127.0.0.1:8765/health; export MODEL=carry-on/qwen4-35b-a3b; run low
