#!/bin/bash
# MTP Benchmark Suite
# Runs benchmarks for Bonsai and Qwen3.6 with/without MTP

set -e
cd "$(dirname "$0")/build"

BIN_DIR="./bin"
MODELS_DIR="$HOME/AI/models"
BONSAI_MODEL="$MODELS_DIR/Ternary-Bonsai-8B-Q2_0.gguf"
QWEN_MODEL="$MODELS_DIR/Qwen3.6-35B-A3B-Q5_K_M.gguf"
MMPROJ="$MODELS_DIR/mmproj-Qwen3.6-35B-A3B-F16.gguf"
ENTROPY_PROFILE="../entropy_profile_qwen_book.json"
HOST="127.0.0.1"
PORT="8080"
RESULTS_DIR="../benchmark-results-mtp"
mkdir -p "$RESULTS_DIR"

echo "========================================"
echo " MTP Benchmark Suite"
echo " Date: $(date)"
echo "========================================"

# ============================================
# 1. Bonsai Baseline (no MTP)
# ============================================
echo ""
echo "=== 1. Bonsai Baseline ==="

# Warmup + quick throughput test
$BIN_DIR/llama-server \
  -m "$BONSAI_MODEL" -ngl 99 --flash-attn on \
  -ctk q8_0 -ctv turbo3_0 \
  --no-warmup --host $HOST --port $PORT --ctx-size 8192 \
  -dt 0 -t 8 &
SRV_PID=$!
sleep 5

# Wait for server ready
for i in $(seq 1 20); do
  if curl -sf http://$HOST:$PORT/health > /dev/null 2>&1; then break; fi
  sleep 1
done

echo "   Testing Bonsai baseline..."
curl -s http://$HOST:$PORT/completion \
  -d '{"prompt":"Write a function to sort an array","n_predict":100,"temperature":0,"seed":42,"cache_prompt":false}' \
  > "$RESULTS_DIR/bonsai-baseline.json" 2>/dev/null

python3 -c "
import json
with open('$RESULTS_DIR/bonsai-baseline.json') as f:
    d = json.load(f)
ts = d['timings']
print(f'   Prompt eval: {ts[\"prompt_per_token_ms\"]:.1f} ms/tok ({ts[\"prompt_per_second\"]:.1f} t/s)')
print(f'   Token gen:   {ts[\"predicted_per_token_ms\"]:.2f} ms/tok ({ts[\"predicted_per_second\"]:.2f} t/s)')
print(f'   Tokens:      {ts[\"predicted_n\"]}')
"

kill $SRV_PID 2>/dev/null; wait $SRV_PID 2>/dev/null
sleep 2

# ============================================
# 2. Qwen3.6 Baseline (no MTP)
# ============================================
echo ""
echo "=== 2. Qwen3.6 Baseline (no MTP) ==="

$BIN_DIR/llama-server \
  -m "$QWEN_MODEL" --mmproj "$MMPROJ" --no-mmproj-offload \
  -ngl 99 --n-cpu-moe 39 --flash-attn on \
  -ctk q8_0 -ctv turbo3_0 \
  --no-warmup --host $HOST --port $PORT --ctx-size 8192 \
  --reasoning off \
  --entropy-profile "$ENTROPY_PROFILE" --entropy-prune-ratio 2.0 \
  -dt 0 -t 8 &
SRV_PID=$!
sleep 5

for i in $(seq 1 30); do
  if curl -sf http://$HOST:$PORT/health > /dev/null 2>&1; then break; fi
  sleep 2
done

echo "   Testing Qwen3.6 baseline..."
curl -s http://$HOST:$PORT/completion \
  -d '{"prompt":"Write a function to sort an array in Python","n_predict":100,"temperature":0,"seed":42,"cache_prompt":false}' \
  > "$RESULTS_DIR/qwen-baseline.json" 2>/dev/null

python3 -c "
import json
with open('$RESULTS_DIR/qwen-baseline.json') as f:
    d = json.load(f)
ts = d['timings']
print(f'   Prompt eval: {ts[\"prompt_per_token_ms\"]:.1f} ms/tok ({ts[\"prompt_per_second\"]:.1f} t/s)')
print(f'   Token gen:   {ts[\"predicted_per_token_ms\"]:.2f} ms/tok ({ts[\"predicted_per_second\"]:.2f} t/s)')
print(f'   Tokens:      {ts[\"predicted_n\"]}')
"

kill $SRV_PID 2>/dev/null; wait $SRV_PID 2>/dev/null
sleep 2

# ============================================
# 3. Qwen3.6 with MTP
# ============================================
echo ""
echo "=== 3. Qwen3.6 with MTP ==="

$BIN_DIR/llama-server \
  -m "$QWEN_MODEL" --mmproj "$MMPROJ" --no-mmproj-offload \
  -ngl 99 --n-cpu-moe 39 --flash-attn on \
  -ctk q8_0 -ctv turbo3_0 \
  --no-warmup --host $HOST --port $PORT --ctx-size 8192 \
  --reasoning off \
  --entropy-profile "$ENTROPY_PROFILE" --entropy-prune-ratio 2.0 \
  --spec-type draft-mtp \
  -dt 0 -t 8 &
SRV_PID=$!
sleep 5

for i in $(seq 1 30); do
  if curl -sf http://$HOST:$PORT/health > /dev/null 2>&1; then break; fi
  sleep 2
done

echo "   Testing Qwen3.6 with MTP..."
curl -s http://$HOST:$PORT/completion \
  -d '{"prompt":"Write a function to sort an array in Python","n_predict":100,"temperature":0,"seed":42,"cache_prompt":false}' \
  > "$RESULTS_DIR/qwen-mtp.json" 2>/dev/null

python3 -c "
import json
with open('$RESULTS_DIR/qwen-mtp.json') as f:
    d = json.load(f)
ts = d['timings']
print(f'   Prompt eval: {ts[\"prompt_per_token_ms\"]:.1f} ms/tok ({ts[\"prompt_per_second\"]:.1f} t/s)')
print(f'   Token gen:   {ts[\"predicted_per_token_ms\"]:.2f} ms/tok ({ts[\"predicted_per_second\"]:.2f} t/s)')
print(f'   Tokens:      {ts[\"predicted_n\"]}')
spec = d.get('generation_settings',{}).get('speculative.types','none')
print(f'   Spec type:   {spec}')
"

kill $SRV_PID 2>/dev/null; wait $SRV_PID 2>/dev/null

# ============================================
# Summary
# ============================================
echo ""
echo "========================================"
echo " RESULTS SUMMARY"
echo "========================================"

for f in "$RESULTS_DIR"/*.json; do
  name=$(basename "$f" .json)
  python3 -c "
import json
with open('$f') as data:
    d = json.load(data)
ts = d.get('timings',{})
pp = ts.get('prompt_per_second', 0)
tg = ts.get('predicted_per_second', 0)
spec = d.get('generation_settings',{}).get('speculative.types','N/A')
print(f'{name:25s} | PP: {pp:6.1f} t/s | TG: {tg:6.1f} t/s | Spec: {spec}')
" 2>/dev/null || echo "$name: ERROR"
done

echo ""
echo "Results saved in: $RESULTS_DIR/"
echo "Done: $(date)"
