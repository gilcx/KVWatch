#!/usr/bin/env bash
set -Eeuo pipefail


# Benchmark a running vLLM endpoint with configurable input/output lengths,
# concurrency, prompt count, and seed. Supports local or Docker execution,
# API-key authentication, and forwarding additional vLLM benchmark arguments.
# Saves benchmark output, structured results when available, and run settings
# in a unique directory. Optional host-side GPU (nvidia-smi dmon) and NVLink
# (DCGM) logging collect telemetry during the benchmark.

# IMPORTANT: Ensure you have properly passed args for --model , --api-key , and --container (if your vLLM is running in Docker)
# Otherwise, benches will fail due to missing info.



HOST="${VLLM_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
MODEL="${VLLM_MODEL:-Qwen/Qwen3.8-27B}"
API_KEY="${VLLM_API_KEY:-}"

CONTAINER=""
OUT_ROOT="./vllmbench_results"

INPUT_LEN=""
OUTPUT_LEN=""
MAX_CONCURRENCY=""
NUM_PROMPTS=""
SEED=0
RANGE_RATIO=""
IGNORE_EOS=0

GPU_IDS=""
DMON_INTERVAL=""
DCGM_INTERVAL_MS=""

EXTRA_ARGS=()
PIDS=()
CONTAINER_RESULT=""

usage() {
  cat <<'USAGE'
Usage:
  ./vllmbench.sh \
    --input-len N --output-len N \
    --max-concurrency N --num-prompts N \
    [options] [-- extra-vllm-args]

Required:
  --input-len N          Random prompt input length
  --output-len N         Random prompt output length
  --max-concurrency N   Maximum concurrent requests
  --num-prompts N       Number of prompts

Endpoint:
  --host HOST           Default: VLLM_HOST or 127.0.0.1
  --port PORT           Default: VLLM_PORT or 8000
  --model NAME          Default: VLLM_MODEL or Qwen/Qwen3.8-27B
  --api-key KEY         Default: VLLM_API_KEY, otherwise none

Benchmark:
  --seed N              Default: 0
  --range-ratio X       Pass --random-range-ratio to vLLM
  --ignore-eos          Pass --ignore-eos to vLLM
  --out-dir DIR         Default: ./vllmbench_results

Optional Docker execution:
  --container NAME      Run vllm inside this existing container.
                        Otherwise, use the local vllm executable.
                        Host/port are resolved inside the container.

Optional host-side telemetry:
  --gpu-ids LIST        Enable DCGM/NVLink logging for these GPU IDs.
                        Example: --gpu-ids 0,1
  --dcgm-interval-ms N  DCGM sampling interval; requires --gpu-ids.
                        Default when enabled: 1000 milliseconds.
  --dmon-interval N     Enable nvidia-smi dmon at this interval
                        in seconds. No default: explicitly required.

Other:
  -h, --help            Show this help
  --                    Forward remaining arguments directly to vLLM

Wrapper options also accept underscores, e.g. --gpu_ids.

Examples: YOU MUST SPECIFY: container with vLLM, modelname (e.g. Qwen/Qwen3.8-27b), and API Key.
    # Benchmark only:
    ./vllmbench.sh \
    --container my_vllm --model my-model --api-key coolkey \
    --input-len 4096 --output-len 512 \
    --max-concurrency 8 --num-prompts 64

    # Benchmark with GPU telemetry (all GPUs, every second):
    ./vllmbench.sh \
    --container my_vllm --model my-model --api-key coolkey \
    --input-len 4096 --output-len 512 \
    --max-concurrency 8 --num-prompts 64 \
    --dmon-interval 1

    # Benchmark with GPU and NVLink telemetry:
    ./vllmbench.sh \
    --container my_vllm --model my-model --api-key coolkey \
    --input-len 32768 --output-len 4096 \
    --max-concurrency 8 --num-prompts 16 \
    --gpu-ids 0,1 --dcgm-interval-ms 1000 --dmon-interval 1 \
    -- --metric-percentiles 50,95,99
USAGE
}

die() {
  echo "ERROR: $*" >&2
  exit 2
}

need_value() {
  [[ $# -ge 2 && -n "$2" && "$2" != --* ]] \
    || die "$1 requires a value"
}

positive_integer() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] \
    || die "$1 must be a positive integer"
}

require_command() {
  command -v "$1" >/dev/null 2>&1 \
    || die "missing command: $1"
}

while (($#)); do
  # Normalize wrapper option names only; forwarded arguments stay unchanged.
  option="${1//_/-}"

  case "$option" in
    --input-len)
      need_value "$@"; INPUT_LEN="$2"; shift 2 ;;
    --output-len)
      need_value "$@"; OUTPUT_LEN="$2"; shift 2 ;;
    --max-concurrency)
      need_value "$@"; MAX_CONCURRENCY="$2"; shift 2 ;;
    --num-prompts)
      need_value "$@"; NUM_PROMPTS="$2"; shift 2 ;;
    --host)
      need_value "$@"; HOST="$2"; shift 2 ;;
    --port)
      need_value "$@"; PORT="$2"; shift 2 ;;
    --model)
      need_value "$@"; MODEL="$2"; shift 2 ;;
    --api-key)
      need_value "$@"; API_KEY="$2"; shift 2 ;;
    --seed)
      need_value "$@"; SEED="$2"; shift 2 ;;
    --range-ratio)
      need_value "$@"; RANGE_RATIO="$2"; shift 2 ;;
    --out-dir)
      need_value "$@"; OUT_ROOT="$2"; shift 2 ;;
    --container)
      need_value "$@"; CONTAINER="$2"; shift 2 ;;
    --gpu-ids)
      need_value "$@"; GPU_IDS="$2"; shift 2 ;;
    --dcgm-interval-ms)
      need_value "$@"; DCGM_INTERVAL_MS="$2"; shift 2 ;;
    --dmon-interval)
      need_value "$@"; DMON_INTERVAL="$2"; shift 2 ;;
    --ignore-eos)
      IGNORE_EOS=1; shift ;;
    --)
      shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      die "unknown option: $1 (use -- before raw vLLM arguments)" ;;
  esac
done

for name in INPUT_LEN OUTPUT_LEN MAX_CONCURRENCY NUM_PROMPTS; do
  flag="${name,,}"
  flag="--${flag//_/-}"
  [[ -n "${!name}" ]] || die "missing $flag"
  positive_integer "$flag" "${!name}"
done

positive_integer "--port" "$PORT"
(( PORT <= 65535 )) || die "--port must be at most 65535"

[[ "$SEED" =~ ^[0-9]+$ ]] \
  || die "--seed must be a non-negative integer"

if [[ -n "$RANGE_RATIO" ]]; then
  [[ "$RANGE_RATIO" =~ ^(0([.][0-9]+)?|1([.]0+)?)$ ]] \
    || die "--range-ratio must be between 0 and 1"
fi

if [[ -n "$DMON_INTERVAL" ]]; then
  positive_integer "--dmon-interval" "$DMON_INTERVAL"
  require_command nvidia-smi
  require_command setsid
fi

if [[ -n "$DCGM_INTERVAL_MS" && -z "$GPU_IDS" ]]; then
  die "--dcgm-interval-ms requires --gpu-ids"
fi

if [[ -n "$GPU_IDS" ]]; then
  [[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]] \
    || die "--gpu-ids must be comma-separated numeric IDs, e.g. 0,1"

  DCGM_INTERVAL_MS="${DCGM_INTERVAL_MS:-1000}"
  positive_integer "--dcgm-interval-ms" "$DCGM_INTERVAL_MS"
  require_command dcgmi
  require_command setsid
fi

if [[ -n "$CONTAINER" ]]; then
  require_command docker

  running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" \
    || die "container '$CONTAINER' not found"

  [[ "$running" == true ]] \
    || die "container '$CONTAINER' is not running"

  RUNNER=(docker exec "$CONTAINER")
else
  require_command vllm
  RUNNER=()
fi

mkdir -p "$OUT_ROOT"
OUT_ROOT="$(cd "$OUT_ROOT" && pwd -P)"

STAMP="$(date +'%Y%m%d_%H%M%S')"
TAG="in${INPUT_LEN}_out${OUTPUT_LEN}_c${MAX_CONCURRENCY}_n${NUM_PROMPTS}_${STAMP}"
RUN_DIR="$(mktemp -d "${OUT_ROOT}/${TAG}_XXXXXX")"

# vLLM writes results locally unless Docker execution was requested.
RESULT_DIR="$RUN_DIR"
RESULT_FILENAME="result.json"

if [[ -n "$CONTAINER" ]]; then
  RESULT_DIR="/tmp"
  RESULT_FILENAME="vllmbench_$(basename "$RUN_DIR").json"
  CONTAINER_RESULT="${RESULT_DIR}/${RESULT_FILENAME}"
fi

start_logger() {
  local logfile="$1"
  shift

  setsid "$@" >"$logfile" 2>&1 &
  PIDS+=("$!")
}

stop_loggers() {
  local pid

  for pid in "${PIDS[@]}"; do
    kill -- "-$pid" >/dev/null 2>&1 \
      || kill "$pid" >/dev/null 2>&1 \
      || true
  done

  for pid in "${PIDS[@]}"; do
    wait "$pid" >/dev/null 2>&1 || true
  done

  PIDS=()
}

trap stop_loggers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

BENCH=(
  vllm bench serve
  --host "$HOST"
  --port "$PORT"
  --model "$MODEL"
  --dataset-name random
  --random-input-len "$INPUT_LEN"
  --random-output-len "$OUTPUT_LEN"
  --max-concurrency "$MAX_CONCURRENCY"
  --num-prompts "$NUM_PROMPTS"
  --seed "$SEED"
  --save-result
  --result-dir "$RESULT_DIR"
  --result-filename "$RESULT_FILENAME"
)

if [[ -n "$API_KEY" ]]; then
  BENCH+=(--header "Authorization=Bearer $API_KEY")
fi

if [[ -n "$RANGE_RATIO" ]]; then
  BENCH+=(--random-range-ratio "$RANGE_RATIO")
fi

if (( IGNORE_EOS )); then
  BENCH+=(--ignore-eos)
fi

BENCH+=("${EXTRA_ARGS[@]}")

# Record wrapper settings without credentials or raw commands.
{
  echo "timestamp: $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  echo "container: ${CONTAINER:-disabled (local execution)}"
  echo "endpoint: http://${HOST}:${PORT}"
  echo "model: $MODEL"
  echo "dataset: random"
  echo "input_len: $INPUT_LEN"
  echo "output_len: $OUTPUT_LEN"
  echo "max_concurrency: $MAX_CONCURRENCY"
  echo "num_prompts: $NUM_PROMPTS"
  echo "seed: $SEED"
  echo "random_range_ratio: ${RANGE_RATIO:-vLLM default}"
  echo "ignore_eos: $IGNORE_EOS"
  echo "nvlink_gpu_ids: ${GPU_IDS:-disabled}"
  echo "dcgm_interval_ms: ${DCGM_INTERVAL_MS:-disabled}"
  echo "dmon_interval_s: ${DMON_INTERVAL:-disabled}"
  echo "extra_argument_count: ${#EXTRA_ARGS[@]}"
  echo "note: forwarded arguments may override wrapper settings"
} >"$RUN_DIR/config.txt"

if [[ -n "$DMON_INTERVAL" ]]; then
  start_logger "$RUN_DIR/nvidia_dmon.log" \
    nvidia-smi dmon -s umvtp -d "$DMON_INTERVAL"
fi

if [[ -n "$GPU_IDS" ]]; then
  start_logger "$RUN_DIR/nvlink_dcgm.log" \
    dcgmi dmon -i "$GPU_IDS" -e 1011,1012 -d "$DCGM_INTERVAL_MS"
fi

echo "Results: $RUN_DIR"
echo "Starting benchmark..."

set +e

"${RUNNER[@]}" "${BENCH[@]}" 2>&1 \
  | tee "$RUN_DIR/vllm_bench.log"

STATUS=${PIPESTATUS[0]}

set -e

stop_loggers

if [[ -n "$CONTAINER_RESULT" ]]; then
  if docker cp "$CONTAINER:$CONTAINER_RESULT" \
      "$RUN_DIR/result.json" >/dev/null 2>&1; then
    docker exec "$CONTAINER" rm -f "$CONTAINER_RESULT" \
      >/dev/null 2>&1 || true
  else
    echo "WARNING: no structured result could be copied from the container." >&2
  fi
fi

echo
echo "Benchmark exit code: $STATUS"
echo "Saved:"
echo "  $RUN_DIR/config.txt"
echo "  $RUN_DIR/vllm_bench.log"

if [[ -f "$RUN_DIR/result.json" ]]; then
  echo "  $RUN_DIR/result.json"
fi

if [[ -n "$DMON_INTERVAL" ]]; then
  echo "  $RUN_DIR/nvidia_dmon.log"
fi

if [[ -n "$GPU_IDS" ]]; then
  echo "  $RUN_DIR/nvlink_dcgm.log"
fi

exit "$STATUS"
