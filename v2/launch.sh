#!/usr/bin/env bash
# Private Linux worker. Use a single supported device and a fresh workspace.
set -euo pipefail
umask 077
job="${1:?supply a queue name}"
eng="${job:0:1}"
[[ "$job" =~ ^[svp][a-z0-9-]+$ && -s "night/jobs/$job.json" && -s collection.json && ! -e STOP ]]
unset PYTHONOPTIMIZE PYTHONPATH ZHIPU_API_KEY
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
# The supervisor and its NVML bindings must come from the same worker environment.
ctl="$PWD/env$eng/bin/python"
test -x "$ctl"
size="$("$ctl" -B -S collect.py admit "$job")"
"$ctl" -B -c 'import pynvml'
test -s "logs/weights-$size.json"
if [[ "$eng" == p ]]; then
    test -s logs/legacy.json
else
    test -s "logs/compat-$eng.json"
fi
test -s "logs/env-$eng.json"
export CUDA_HOME="${CUDA_HOME:-$PWD/cuaux/nvidia/cu13}"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PWD/cuaux/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -x "$CUDA_HOME/bin/nvcc"
mkdir -p "$HOME/.cache"
remain=$("$ctl" -B -S -c 'from mh2.common import GPU_STOP;import time;print(int(GPU_STOP-time.time())+45)')
(( remain > 120 ))
exec timeout --signal=TERM --kill-after=90s "${remain}s" "$ctl" -B -S -m mh2.chain "night/jobs/$job.json"
