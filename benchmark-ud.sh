#!/bin/bash
# UD Model Comprehensive Test Suite
cd "$(dirname "$0")/build"
BIN="./bin/llama-server"
MODEL="$HOME/AI/models/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf"
ENTROPY="../entropy_profile_qwen_book.json"
RESULTS="../benchmark-results-mtp/ud-model"
mkdir -p "$RESULTS"

BASE_FLAGS="-m $MODEL -ngl 20 --n-cpu-moe 39 --flash-attn on -ctk q8_0 -ctv turbo3_0 --host 127.0.0.1 --port 8080 --ctx-size 4096 --reasoning off --no-warmup --fit off -dt 0 -t 8"

run_test() {
    local name="$1"
    local extra_flags="$2"
    echo ""
    echo "=== $name ==="
    
    $BIN $BASE_FLAGS $extra_flags 2>&1 &
    local pid=$!
    sleep 4
    for i in $(seq 1 30); do
        if curl -sf http://127.0.0.1:8080/health > /dev/null 2>&1; then break; fi
        sleep 1
    done
    
    # VRAM check
    local vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | tr -d ' MiB')
    echo "   VRAM used: ${vram} MiB"
    
    # Generate test
    curl -s http://127.0.0.1:8080/completion \
      -d '{"prompt":"Write a Python function to sort a list","n_predict":100,"temperature":0,"seed":42,"cache_prompt":false}' \
      > "$RESULTS/$name.json" 2>/dev/null
    
    python3 -c "
import json
with open('$RESULTS/$name.json') as f:
    d = json.load(f)
ts = d['timings']
spec = d.get('generation_settings',{}).get('speculative.types','none')
print(f'   Prompt eval: {ts[\"prompt_per_token_ms\"]:.1f} ms/tok ({ts[\"prompt_per_second\"]:.1f} t/s)')
print(f'   Token gen:   {ts[\"predicted_per_token_ms\"]:.2f} ms/tok ({ts[\"predicted_per_second\"]:.2f} t/s)')
print(f'   Tokens:      {ts[\"predicted_n\"]}')
print(f'   Spec type:   {spec}')
" 2>/dev/null
    
    kill $pid 2>/dev/null; wait $pid 2>/dev/null
    sleep 2
}

# 1. Baseline (no MTP, no entropy)
run_test "baseline" ""

# 2. With MTP only
run_test "mtp-only" "--spec-type draft-mtp"

# 3. With entropy only
run_test "entropy-only" "--entropy-profile $ENTROPY --entropy-prune-ratio 2.0"

# 4. With both MTP + entropy
run_test "mtp-plus-entropy" "--spec-type draft-mtp --entropy-profile $ENTROPY --entropy-prune-ratio 2.0"

# Summary
echo ""
echo "============================================"
echo " UD MODEL SUMMARY"
echo "============================================"
for f in "$RESULTS"/*.json; do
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
" 2>/dev/null
done
echo ""
echo "Results: $RESULTS/"
