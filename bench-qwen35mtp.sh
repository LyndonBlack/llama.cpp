#!/bin/bash
# Qwen3.5-4B-MTP Full Benchmark Suite
set -e
cd build
BIN="./bin/llama-server"
MODEL="$HOME/AI/models/Qwen3.5-4B-MTP/Qwen3.5-4B-MTP-Q5_K_M.gguf"
ENTROPY="../entropy_profile_qwen_book.json"
RESULTS="../benchmark-results-mtp/qwen35-4b"
mkdir -p "$RESULTS"

BASE="-m $MODEL -ngl 99 --flash-attn on -ctk q8_0 -ctv turbo3_0 --host 127.0.0.1 --port 8080 --reasoning off --no-warmup --fit off -dt 0 -t 8"

run_test() {
    local name="$1"
    local extra="$2"
    local ctx="$3"
    echo ""
    echo "=== $name (ctx=$ctx) ==="
    
    $BIN $BASE --ctx-size $ctx $extra 2>&1 &
    local pid=$!
    sleep 3
    for i in $(seq 1 20); do
        if curl -sf http://127.0.0.1:8080/health > /dev/null 2>&1; then break; fi
        sleep 1
    done
    
    local vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | tr -d ' MiB')
    echo "   VRAM: ${vram} MiB"
    
    # Generation test (code)
    curl -s http://127.0.0.1:8080/completion \
      -d '{"prompt":"Write a Python function to sort a list of numbers using quicksort","n_predict":100,"temperature":0,"seed":42,"cache_prompt":false}' \
      > "$RESULTS/${name}-speed.json" 2>/dev/null
    
    python3 -c "
import json
with open('$RESULTS/${name}-speed.json') as f:
    d = json.load(f)
ts = d['timings']
spec = d.get('generation_settings',{}).get('speculative.types','none')
print(f'   PP: {ts[\"prompt_per_second\"]:.1f} t/s | TG: {ts[\"predicted_per_second\"]:.1f} t/s | Spec: {spec}')
" 2>/dev/null
    
    kill $pid 2>/dev/null; wait $pid 2>/dev/null
    sleep 2
}

# 1. Baseline 4K ctx (fast check)
run_test "baseline-4k" "" "4096"

# 2. MTP 4K ctx
run_test "mtp-4k" "--spec-type draft-mtp --spec-draft-n-max 2" "4096"

# 3. Baseline 200K ctx (memory check)
run_test "baseline-200k" "" "200000"

# 4. MTP 200K ctx
run_test "mtp-200k" "--spec-type draft-mtp --spec-draft-n-max 2" "200000"

# 5. Baseline 512K ctx (memory check - if it fits)
run_test "baseline-512k" "" "524288"

# 6. MTP 512K ctx
run_test "mtp-512k" "--spec-type draft-mtp --spec-draft-n-max 2" "524288"

# Summary
echo ""
echo "============================================"
echo " QWEN3.5-4B-MTP SUMMARY"
echo "============================================"
for f in "$RESULTS"/*-speed.json; do
    name=$(basename "$f" -speed.json)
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
echo "Results: $RESULTS/"
