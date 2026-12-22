#!/usr/bin/env bash
# Parameterized 4x DGX Spark (GB10, TP4 RoCE ring) Flare Ignition export script
# Usage:
#   RANK0_IP=192.168.1.10 HOSTS="spark0 spark1 spark2 spark3" MODE=mxfp8 ./scripts/export_ring.sh
#   MODE=lossless ./scripts/export_ring.sh

set -euo pipefail

RANK0_IP="${RANK0_IP:?Set RANK0_IP to rank 0 LAN IP (e.g. 192.168.1.10)}"
HOSTS_STR="${HOSTS:?Set HOSTS to 4 space-separated SSH hostnames in ring order}"
MODE="${MODE:-mxfp8}"  # mxfp8 | lossless
RENDEZVOUS_PORT="${RENDEZVOUS_PORT:-29630}"
COMPILE_WORKERS="${COMPILE_WORKERS:-3}"
ENGINE_DIR="${ENGINE_DIR:-\$HOME/src/NVIDIA/hyperflare-inference}"
RECIPES_DIR="${RECIPES_DIR:-\$HOME/src/local-inference-lab/hyperflare-blackwell-recipes}"

read -r -a HOSTS_ARR <<< "$HOSTS_STR"
if [[ "${#HOSTS_ARR[@]}" -ne 4 ]]; then
  echo "Expected exactly 4 hosts in HOSTS, got ${#HOSTS_ARR[@]}" >&2
  exit 1
fi

EXTRA_FLAGS=(
  --packed-prefill
  --lm-head-quantization bf12
  --draft-head-quantization nvfp4
  --no-context-parallel
  --no-gpu-kv-codec
  --include-no-mtp
  --autotune-effort default
  --compile-workers "$COMPILE_WORKERS"
)

if [[ "$MODE" == "mxfp8" ]]; then
  EXTRA_FLAGS+=(--gdp-quantization mxfp8)
elif [[ "$MODE" != "lossless" ]]; then
  echo "Unknown MODE='$MODE' (expected 'mxfp8' or 'lossless')" >&2
  exit 1
fi

TOKEN="$(openssl rand -hex 32)"
LOG_DIR="export-${MODE}-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOG_DIR"
echo "Exporting mode=$MODE across (${HOSTS_ARR[*]}), logs in $LOG_DIR/"

pids=()
for rank in 0 1 2 3; do
  host="${HOSTS_ARR[$rank]}"
  if [[ "$rank" -eq 0 ]]; then
    ignition_args="export nemochonk-flash --ranks 4 --rendezvous ${RANK0_IP}:${RENDEZVOUS_PORT} --gpus 0 --roce-ring ${EXTRA_FLAGS[*]}"
  else
    ignition_args="join ${RANK0_IP}:${RENDEZVOUS_PORT} --rank ${rank} --ranks 4"
    sleep 3
  fi

  remote_cmd="set -eu
E=${ENGINE_DIR}
R=${RECIPES_DIR}
export PATH=\"\$E/flare-cli/target/release:\$R/.venv/bin:\$HOME/.local/bin:/usr/local/cuda/bin:\$PATH\"
cd \"\$R\"
umask 077
key=\$(mktemp \"\${XDG_RUNTIME_DIR:-/tmp}/flare-token-XXXXXXXX\")
trap 'rm -f \"\$key\"' EXIT
cat >\"\$key\"
systemd-run --user --scope -p MemoryMax=110G -p MemorySwapMax=1G timeout 7200 \\
  ignition ${ignition_args} --checkpoint-token-file \"\$key\""

  printf '%s' "$TOKEN" | ssh "$host" "$remote_cmd" >"${LOG_DIR}/rank${rank}-${host}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

if [[ "$status" -ne 0 ]]; then
  echo "Export failed; inspect logs under ${LOG_DIR}/" >&2
  exit 1
fi

grep -E '^Exported cache entry:' "${LOG_DIR}/rank0-${HOSTS_ARR[0]}.log" | tail -1
