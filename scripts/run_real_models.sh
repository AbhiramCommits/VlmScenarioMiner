#!/usr/bin/env bash
# Runs Qwen2.5-VL 7B and 3B with all three prompts on nuScenes-mini and writes results/runs.
# Needs an NVIDIA GPU with 24 GB, vLLM, and nuScenes-mini in data/nuscenes.
#
# Prefix caching has to stay off. With it on, vLLM 0.10.0 gave garbage for Qwen2.5-VL-7B on the longer
# prompts (v2 and v3) as soon as several requests ran at once. One request at a time was fine.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export FRAME_SOURCE=nuscenes VLM_BACKEND=openai VLM_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local
export VLM_CONCURRENCY="${VLM_CONCURRENCY:-24}" PYTHONPATH=src
PYTHON="${PYTHON:-python}"

serve() {
  vllm serve "$1" --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"image":1}' --no-enable-prefix-caching &
  server=$!
  trap 'kill $server' EXIT
  until curl -sf http://127.0.0.1:8000/health >/dev/null; do kill -0 "$server"; sleep 3; done
}

run() { # model result-name prompt
  VLM_MODEL="$1" CACHE_DIR="out/cache/$2" OUT_DIR="out/$2" \
    "$PYTHON" scripts/run_inference.py --prompt-version "$3" --max-frames 404 --no-dedup --quiet
  mkdir -p "results/runs/$2"
  cp -R "out/$2/runs/$3" "results/runs/$2/"
}

for size in 7B 3B; do
  model="Qwen/Qwen2.5-VL-$size-Instruct"
  name="qwen-$(echo "$size" | tr B b)"
  serve "$model"
  for prompt in v1 v2 v3; do run "$model" "$name" "$prompt"; done
  if [ "$size" = 7B ]; then CROP_ROI=0 run "$model" "$name-full-image" v2; fi
  kill "$server"
  wait "$server" || true
done
trap - EXIT
"$PYTHON" scripts/evaluate_real.py
