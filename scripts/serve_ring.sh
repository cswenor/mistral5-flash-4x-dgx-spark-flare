#!/usr/bin/env bash
# Parameterized 4x DGX Spark (GB10, TP4 RoCE ring) Flare serving launcher
# Usage:
#   RANK0_IP=192.168.1.10 HOSTS="spark0 spark1 spark2 spark3" CORE_PATH=/path/to/core ./scripts/serve_ring.sh

set -euo pipefail

RANK0_IP="${RANK0_IP:?Set RANK0_IP to rank 0 LAN IP (e.g. 192.168.1.10)}"
HOSTS_STR="${HOSTS:?Set HOSTS to 4 space-separated SSH hostnames in ring order}"
CORE_PATH="${CORE_PATH:?Set CORE_PATH to exported Flare core directory on rank 0}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8889}"
RENDEZVOUS_PORT="${RENDEZVOUS_PORT:-29800}"
KV_CACHE_LIMIT="${KV_CACHE_LIMIT:-1048576}"
MEMORY_LIMIT="${MEMORY_LIMIT:--12G}"
FLARE_BIN="${FLARE_BIN:-\$HOME/src/NVIDIA/hyperflare-inference/flare-cli/target/release/flare}"

read -r -a HOSTS_ARR <<< "$HOSTS_STR"
if [[ "${#HOSTS_ARR[@]}" -ne 4 ]]; then
  echo "Expected exactly 4 hosts in HOSTS, got ${#HOSTS_ARR[@]}" >&2
  exit 1
fi

LOG_DIR="serve-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOG_DIR"
echo "Starting Flare TP4 RoCE ring across (${HOSTS_ARR[*]}), logs in $LOG_DIR/"

for rank in 0 1 2 3; do
  host="${HOSTS_ARR[$rank]}"
  if [[ "$rank" -eq 0 ]]; then
    run_args="${CORE_PATH} --roce-ring --roce-proxy --host ${BIND_HOST} --port ${PORT} --embedding-table-storage ram --rank 0 --rendezvous ${RANK0_IP}:${RENDEZVOUS_PORT} --memory-limit=${MEMORY_LIMIT} --kv-cache-limit ${KV_CACHE_LIMIT}"
  else
    run_args="--embedding-table-storage ram --rank ${rank} --rendezvous ${RANK0_IP}:${RENDEZVOUS_PORT} --memory-limit=${MEMORY_LIMIT} --kv-cache-limit ${KV_CACHE_LIMIT}"
  fi

  ssh "$host" "systemd-run --user --scope --unit=m5f-flare-rank-${rank} -p MemoryMax=110G -p MemorySwapMax=1G ${FLARE_BIN} run ${run_args}" \
    >"${LOG_DIR}/rank${rank}-${host}.log" 2>&1 &
done

echo "Launched all 4 ranks in background. Check ${LOG_DIR}/rank0-${HOSTS_ARR[0]}.log for readiness."
wait
