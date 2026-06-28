# Small MTP-Enabled GGUF Models for 8GB GPU Testing

> **Researched:** 2026-05-16
> **Context:** Find a small model (3-8B) with built-in MTP that fits entirely on RTX 3070 Ti 8GB at -ngl 99 for MTP benchmark testing.

---

## TL;DR — Top Recommendation

**Buy and test: [`localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF`](https://huggingface.co/localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF)**

- 4B params, QWEN35 dense+hybrid architecture (Gated DeltaNet + FFN + Gated Attention)
- Model IQ4_XS = **2.5 GB** → comfortably fits on 8GB with KV cache headroom
- KV cache at 200K ctx: ~3.3 GB (only 8 gated-attention layers use KV; 24 delta layers are KV-free)
- Estimated total VRAM at 200K ctx: **~6 GB** — plenty of room for MTP head
- Expected MTP speedup: **+40%** (confirmed from localweights benchmarks on 3090 Ti)
- Pre-converted GGUF by localweights, ready to download and run
- **`--spec-type draft-mtp`** is fully supported in the TurboQuant llama.cpp fork

---

## 1. Candidate Table

| Model | Size | Architecture | GGUF w/ MTP? | Model Size (IQ4_XS) | VRAM @ 200K ctx | Est. t/s RTX 3070 Ti | MTP Speedup |
|-------|------|-------------|---------------|---------------------|-----------------|---------------------|-------------|
| **Qwen3.5-4B-MTP** ⭐ | 4B | QWEN35 dense+hybrid | ✅ **Yes** (pre-built) | **2.5 GB** | **~6 GB** ✅ | ~150-200 t/s | **+40%** |
| Qwen3.5-2B-MTP | 2B | QWEN35 dense+hybrid | ✅ Yes (pre-built) | ~1.5 GB | ~2.7 GB ✅ | ~250-350 t/s | +40% |
| Qwen3.5-9B-MTP | 9B | QWEN35 dense+hybrid | ✅ Yes (pre-built) | ~5 GB | ~8.5 GB ⚠️ | ~80-120 t/s | +30-40% |
| Qwen3.5-0.8B-MTP | 0.8B | QWEN35 dense+hybrid | ✅ Yes (pre-built) | ~0.5 GB | ~1.5 GB ✅ | ~400-500 t/s | +30-40% |
| Qwen3.6-27B-MTP | 27B | QWEN35 dense | ✅ Yes | ~16 GB | ❌ Doesn't fit | ❌ | — |
| Qwen3.6-35B-A3B-MTP | 35B MoE | QWEN35MOE | ✅ Yes | ~20 GB | ❌ Too big | ❌ | — |
| Gemma 4 E4B MTP Drafter | 78M (drafter only) | Custom 4-layer dense | ⚠️ Safetensors only | 0.3 GB | N/A (not integrated) | ❌ | Needs separate draft-model workflow |

### Architecture Details (Qwen3.5-4B)

- **Layers:** 32 total = 8 blocks × (3× DeltaNet→FFN + 1× Attention→FFN)
- **Gated DeltaNet (24 layers):** Linear attention — **NO KV cache** for these layers
- **Gated Attention (8 layers):** Standard attention, 4 KV heads, head_dim=256 — KV cache needed only here
- **MTP head:** Single extra layer (blk.32) with dense attention — uses its own small KV cache
- **Context length:** 262,144 native (up to 1M with extended RoPE)

---

## 2. VRAM Analysis

### KV Cache Calculation

For Qwen3.5-4B at 200K context (half-precision K+V):
- **Gated Attention layers:** 8 layers × 4 KV heads × 256 dim × 200K × 2 bytes × 2 (K+V) = **~3.27 GB**
- **MTP head KV cache:** 1 layer × small — negligible (<50 MB)
- **Total KV cache:** ~3.3 GB

### Total VRAM Budget (RTX 3070 Ti 8GB)

| Model | IQ4_XS Model | KV @ 200K | MTP Head | Total | Free VRAM | Verdict |
|-------|-------------|-----------|----------|-------|-----------|---------|
| Qwen3.5-4B-MTP | 2.5 GB | 3.3 GB | 0.1 GB | 5.9 GB | **2.1 GB** ✅ | **Comfortable** |
| Qwen3.5-2B-MTP | 1.5 GB | 1.2 GB | 0.05 GB | 2.75 GB | **5.25 GB** ✅ | Very comfortable |
| Qwen3.5-9B-MTP | 5.9 GB | 3.3 GB | 0.1 GB | 9.3 GB | ❌ | Won't fit at 200K |

---

## 3. Available GGUF Sources

### Pre-built GGUFs with MTP (recommended — just download and run)

| Source | Model | Quants Available | Notes |
|--------|-------|-----------------|-------|
| [`localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF`](https://huggingface.co/localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF) | Qwen3.5-4B-MTP | IQ4_XS (2.5 GB), BF16 (8.1 GB) | Best for 8GB — IQ4_XS is production-ready |
| [`localweights/Qwen3.5-4B-MTP-Q4_K_M-GGUF`](https://huggingface.co/localweights/Qwen3.5-4B-MTP-Q4_K_M-GGUF) | Qwen3.5-4B-MTP | Q4_K_M (2.7 GB) | Higher quality but 3 outlier tensors need BF16 override |
| [`localweights/Qwen3.5-4B-MTP-BF16-GGUF`](https://huggingface.co/localweights/Qwen3.5-4B-MTP-BF16-GGUF) | Qwen3.5-4B-MTP | BF16 (8.3 GB) | Source for quantization — too big for 8GB raw |
| [`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF) | Qwen3.5-4B-MTP | Unsloth Dynamic quants | Huge variety of quants (UD-Q4_K_XL, etc.) |
| [`unsloth/Qwen3.5-2B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF) | Qwen3.5-2B-MTP | Unsloth Dynamic quants | Small, fast, good for base testing |
| [`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) | Qwen3.5-9B-MTP | Unsloth Dynamic quants | Might fit at lower ctx/quant if needed |

### HF → GGUF Conversion from Source (not needed — pre-built GGUFs exist)

But if you want to convert from HF:
```bash
# Install deps
cd ~/AI/ternaryturboquant/llama.cpp
pip install -r requirements.txt

# Convert Qwen3.5-4B from HF with MTP preserved
python convert_hf_to_gguf.py Qwen3.5-4B \
  --outfile Qwen3.5-4B-MTP-bf16.gguf

# Then quantize
./build/bin/llama-quantize \
  --tensor-type "blk\.9\.ssm_out\.weight=bf16" \
  --tensor-type "blk\.15\.attn_output\.weight=bf16" \
  --tensor-type "blk\.24\.ffn_gate\.weight=bf16" \
  Qwen3.5-4B-MTP-bf16.gguf \
  Qwen3.5-4B-MTP-Q4_K_M.gguf \
  Q4_K_M
```

(The outlier tensor BF16 overrides are only needed for Q4_K_M, not IQ4_XS.)

---

## 4. Running Commands

### Download & Run Qwen3.5-4B-MTP-IQ4_XS

```bash
# Option A: Download from HuggingFace with hf
export HF_HUB_ENABLE_HF_TRANSFER=1
huggingface-cli download localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF \
  --local-dir ~/AI/models/Qwen3.5-4B-MTP-IQ4_XS

# Option B: Or just use -hf download via llama-server

# Run with MTP — the key command:
~/AI/ternaryturboquant/llama.cpp/build/bin/llama-server \
  -m ~/AI/models/Qwen3.5-4B-MTP-IQ4_XS/Qwen3.5-4B-MTP-IQ4_XS.gguf \
  -ngl 99 --flash-attn on \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --ctx-size 200000 -ctk q8_0 -ctv turbo3_0 \
  --entropy-profile ~/AI/ternaryturboquant/llama.cpp/entropy_profile_qwen_book.json \
  --entropy-prune-ratio 2.0 \
  --host 127.0.0.1 --port 8081
```

### Run Qwen3.5-2B-MTP (for baseline testing)

```bash
huggingface-cli download unsloth/Qwen3.5-2B-MTP-GGUF \
  --local-dir ~/AI/models/Qwen3.5-2B-MTP

~/AI/ternaryturboquant/llama.cpp/build/bin/llama-server \
  -m ~/AI/models/Qwen3.5-2B-MTP/unsloth.Qwen3.5-2B-MTP.UD-Q4_K_XL.gguf \
  -ngl 99 --flash-attn on \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --ctx-size 200000 -ctk q8_0 -ctv turbo3_0 \
  --host 127.0.0.1 --port 8081
```

---

## 5. Expected Performance on RTX 3070 Ti 8GB

Based on the localweights benchmarks (scaled down from RTX 3090 Ti for 3070 Ti ~50-60% perf):

| Model | Quant | Base t/s | MTP t/s (n=2) | MTP t/s (n=3) | Speedup |
|-------|-------|---------|---------------|---------------|---------|
| Qwen3.5-4B-MTP | IQ4_XS | ~150-180 | ~210-250 | ~200-240 | **+35-40%** |
| Qwen3.5-4B-MTP | Q4_K_M | ~140-170 | ~190-230 | ~180-220 | **+30-35%** |
| Qwen3.5-2B-MTP | UD-Q4_K_XL | ~250-300 | ~350-420 | ~340-400 | **+35-40%** |

---

## 6. Compatibility with TurboQuant Fork

| Feature | Status |
|---------|--------|
| `QWEN35` architecture | ✅ Full support (in `llama-arch.cpp`, `llama-model.cpp`) |
| `--spec-type draft-mtp` | ✅ Supported (`common/speculative.cpp:380`) |
| MTP + flash-attn | ✅ Supported |
| MTP + entropy-prune | ✅ Confirmed working (benchmark results exist) |
| MTP + `-np 1` | ✅ Required (parallel MTP not yet supported) |
| MTP + `--mmproj` | ❌ Not yet supported (MTP is text-only) |
| Qwen3.5 tokenizer (`qwen35` pre-tokenizer) | ✅ Supported (`llama-vocab.cpp:2042`) |

---

## 7. Candidates That Were Investigated & Rejected

### Gemma 4 E4B MTP Drafter
- **Not a standalone model** — it's a separate 78M-param drafter that attends back into the base model's KV cache
- Only available as safetensors (not GGUF), extracted from LiteRT format
- Would need `--spec-type draft-simple` with a second GGUF, not `--spec-type draft-mtp`
- Requires a Gemma 4 base model loaded simultaneously — negates the "one model, -ngl 99" goal
- 35% top-1 acceptance rate is quite low
- **Verdict:** Interesting for research but wrong approach for this use case

### Qwen3.6 small dense variants
- The Qwen3.6 family only has 27B (dense) and 35B-A3B (MoE) as the smallest sizes
- **No Qwen3.6-4B or Qwen3.6-7B** exists
- The 27B at Q4_K_M is ~16 GB — doesn't fit on 8GB
- **Verdict:** Qwen3.6 is too big for 8GB MTP testing

### Qwen3.5-9B-MTP
- At Q4_K_M: ~5-6 GB for model + 3.3 GB KV at 200K = too tight
- Might barely fit at 32K-64K ctx or IQ4_XS + lower ctx
- **Verdict:** Possible but tight — 4B is the sweet spot for 8GB

### Prism models with MTP
- No MTP GGUF models found on HuggingFace
- Prism appears to be a llama.cpp fork by PrismML, not a model family with MTP
- **Verdict:** No MTP models in this family

### Non-Qwen models with built-in MTP
- DeepSeek models: No MTP heads observed in GGUF releases
- Llama 4: No MTP support confirmed
- Ministral/Gemma: No built-in MTP in standard releases (Gemma 4's drafter is separate)

---

## 8. Recommended Action Plan

### Immediate — Day 1
1. **Download Qwen3.5-4B-MTP-IQ4_XS** from localweights (2.5 GB download)
2. **Verify it loads on GPU** at `-ngl 99` with no MTP mode
3. **Run baseline benchmark** (no spec, just standard generation)
4. **Run MTP benchmark** with `--spec-type draft-mtp --spec-draft-n-max 2`
5. **Compare speedup** — expect +30-40%

### Follow-up — Day 2
6. **Run CodeNeedle benchmarks** on Qwen3.5-4B-MTP (non-MTP mode) as quality baseline
7. **Run CodeNeedle with MTP enabled** — verify quality is preserved
8. **Test entropy Path B** with `--entropy-profile` and `--entropy-prune-ratio 2.0`
9. **Sweep `--spec-draft-n-max`** (1-6) to find optimal depth on 3070 Ti

### Long-term
10. If Qwen3.5-4B-MTP is too basic for your benchmarks, the **Qwen3.5-9B-MTP at IQ4_XS** with lower context (64K) could be an alternative
11. Consider downloading the BF16 source and trying Q3_K_M or Q4_0 quants if you want different quantization experiments

---

## 9. Data Sources

- [localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF](https://huggingface.co/localweights/Qwen3.5-4B-MTP-IQ4_XS-GGUF) — IQ4_XS, 2.5 GB, 290 t/s peak
- [localweights/Qwen3.5-4B-MTP-Q4_K_M-GGUF](https://huggingface.co/localweights/Qwen3.5-4B-MTP-Q4_K_M-GGUF) — Q4_K_M, 2.7 GB, 271 t/s peak
- [unsloth/Qwen3.5-4B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF) — Unsloth Dynamic quants
- [unsloth/Qwen3.5-2B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF) — 2B variant
- [SeatownSin/gemma-4-E4B-mtp-drafter](https://huggingface.co/SeatownSin/gemma-4-E4B-mtp-drafter) — Gemma 4 separate drafter (not relevant)
- TurboQuant llama.cpp fork: `conversion/qwen.py` — `_Qwen35MtpMixin` class handles MTP tensor remapping
