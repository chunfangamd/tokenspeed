#!/usr/bin/env bash
# Serve Qwen3.8-Flash-Next-FP8 on one MI355X with the decode monokernel, using the
# engine arguments of InferenceX's qwen3.8next-fp8-mi355x-tokenspeed-agentic-mtp recipe
# at concurrency 1 (batch cap 2). Later arguments override earlier ones, so pass e.g.
# "--max-num-seqs 4 --max-cudagraph-capture-size 4" for the c2/c4 settings or
# "--max-num-seqs 16 --max-cudagraph-capture-size 16" for c8.
#
# Differences from the benchmark recipe: greedy sampling (the recipe verifies with the
# Triton sampler) and no DRAM KV store (the recipe adds --kvstore-size 200 and friends).
#
# Usage: serve.sh GPU PORT [extra engine args...]
set -eo pipefail
GPU="${1:?gpu index}"
PORT="${2:?port}"
shift 2
export HIP_VISIBLE_DEVICES="$GPU"
export TOKENSPEED_QWEN4_EXP_QSA_TOPK_PATH=auto
export TOKENSPEED_QWEN4_EXP_QSA_MAX_LOGITS_MB=2048
# One request's MTP verify (4 rows) and its draft steps take the monokernel; two or more
# requests' verify rows take the regular path.
export TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS=4
# Each server takes its engine ports from its own PORT, so several can share a node.
exec python3 -m tokenspeed.cli serve \
    --model Qwen/Qwen3.8-Flash-Next-FP8 --served-model-name Qwen/Qwen3.8-Flash-Next-FP8 \
    --revision 7fb48d708ca6cd8eeed8f4db0433be18af96984f --trust-remote-code \
    --host 127.0.0.1 --port "$PORT" \
    --dist-init-addr "127.0.0.1:$((PORT + 2000))" --data-parallel-rpc-port "$((PORT + 3000))" \
    --metrics-port "$((PORT + 1000))" \
    --attn-tp-size 1 --ep-size 1 --data-parallel-size 1 --pipeline-parallel-size 1 \
    --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
    --enable-prefix-caching --enable-state-checkpoint-in-forward --checkpoint-retention-requests 0 \
    --gpu-memory-utilization 0.92 --kv-cache-dtype fp8_e4m3 --mamba-ssm-dtype bfloat16 \
    --max-model-len 262144 --disable-cudagraph-memory-reserve \
    --speculative-algorithm MTP --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 --speculative-num-steps 3 \
    --stream-interval 20 --sampling-backend greedy --enable-metrics \
    --decode-monokernel --max-num-seqs 2 --max-cudagraph-capture-size 2 \
    "$@"
