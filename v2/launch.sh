#!/usr/bin/env bash
# Run only from this approved window's private directory on a single GPU host.
set -euo pipefail
umask 077
job="$1"
eng="${job:0:1}"
[[ "$job" =~ ^[sv][a-z0-9-]+$ && -s "night/jobs/$job.json" && ! -e STOP ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export CUDA_HOME="$PWD/cuaux/nvidia/cu13" CUDA_PATH="$PWD/cuaux/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PWD/cuaux/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$CUDA_HOME/lib"
test -x "$CUDA_HOME/bin/nvcc"
test -s "logs/weights-$(python3 -B -S -c 'import json,sys;print(json.load(open(sys.argv[1]))["jobs"][0]["size"])' "night/jobs/$job.json").json"
test -s "logs/compat-$eng.json"
test -s "logs/env-$eng.json"
remain=$(python3 -B -S -c 'from mh2.common import GPU_STOP;import time;print(int(GPU_STOP-time.time())+45)')
(( remain > 120 ))
exec timeout --signal=TERM --kill-after=90s "${remain}s" python3 -B -S -m mh2.chain "night/jobs/$job.json"
