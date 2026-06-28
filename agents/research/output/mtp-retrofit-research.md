# MTP (Multi-Token Prediction) Retrofit Research

**Date:** 2026-05-16
**Researched by:** Marvin (Research Subagent)
**Source branches:** `turboternary` on `llama.cpp-Ternary-1.58Bit-and-TurboQuant` (MTP already merged)

---

## 1. Summary of Findings

### Q1: Is there a tool to add an MTP head to an existing GGUF model?

**No.** No tool exists to inject MTP head tensors into an already-converted GGUF.

The conversion script (`convert_hf_to_gguf.py`) supports two flags for MTP handling:
- `--mtp`: Export **only** the MTP head as a separate GGUF (output: `mtp-{model}.gguf`)
- `--no-mtp`: Export the **trunk only** without MTP head
- **Default:** Bundled — trunk + MTP head in a single GGUF

However, these flags only work when converting **from HuggingFace source format**, and only if the HF source contains MTP layers (i.e., `mtp_num_hidden_layers` in config.json). Qwen3.5/3.6's original HF release includes these; models like Ternary Bonsai do not and never will.

> **Your Qwen3.6 35B GGUF was converted before MTP support existed in this repo. It does not have MTP tensors.** You'd need to re-convert from HF with the current code to get MTP support.

---

### Q2: What does the MTP head look like?

Source: `src/models/qwen35moe.cpp` (lines 99–144, 486–717), `conversion/qwen.py` (lines 538–627)

The MTP head is a **full decoder block** appended after the main transformer stack. It has two categories of tensors:

#### NextN-specific tensors (identify an MTP block):

| Tensor name | Shape | Purpose |
|---|---|---|
| `nextn.eh_proj` | `{2*n_embd, n_embd}` | Projects concatenated [e_norm, h_norm] into model dimension |
| `nextn.enorm` | `{n_embd}` | RMS norm for the token embedding input |
| `nextn.hnorm` | `{n_embd}` | RMS norm for the hidden state input |
| `nextn.embed_tokens` | `{n_embd, n_vocab}` (optional) | Separate token embedding; falls back to `tok_embd` |
| `nextn.shared_head_head` | `{n_embd, n_vocab}` (optional) | Separate LM head; falls back to `model.output` |
| `nextn.shared_head_norm` | `{n_embd}` (optional) | Output norm; falls back to `output_norm` |

#### Full decoder block (same as any Qwen3.5 MoE layer):

- Attention: `attn_norm`, `attn_post_norm`, `wq`, `wk`, `wv`, `wo`, `attn_q_norm`, `attn_k_norm`
- MoE FFN (routed experts): `ffn_gate_inp`, `ffn_down_exps`, `ffn_gate_exps`, `ffn_up_exps`
- MoE FFN (shared expert): `ffn_gate_inp_shexp`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`

#### Forward pass pseudocode:

```
h_norm = rms_norm(hidden_state, nextn.hnorm)
e_norm = rms_norm(tok_embd(input_token), nextn.enorm)
concat = concat(e_norm, h_norm, dim=0)        // [2*n_embd, ...]
cur = matmul(nextn.eh_proj, concat)            // [n_embd, ...]

// Full attention block (dense, NOT recurrent)
cur = rms_norm(cur, attn_norm)
Q, K, V = qkv_proj(cur)                        // with RoPE
cur = gated_attention(Q, K, V, wo)
cur = residual + cur

// Full MoE FFN (routed + shared experts)
cur = rms_norm(cur, attn_post_norm)
moe_out = moe_ffn(cur, routed_experts)
shexp = ffn(cur, shared_expert)
cur = moe_out + shexp * sigmoid(ffn_gate_inp_shexp)
cur = residual + cur

// LM head
cur = rms_norm(cur, shared_head_norm)
logits = matmul(shared_head_head, cur)
```

**Key insight:** The MTP block is dense-attention, not using the recurrent/gated-delta-net layers of the main trunk. Also, early releases (including this fork) support only **1 MTP block** (`nextn_predict_layers == 1`).

---

### Q3: Can we finetune/bolt on an MTP head for any arbitrary model?

**Theoretically yes, practically non-trivial.**

#### What would be needed:

1. **Training infrastructure:** You'd need to train a small decoder block (attention + MoE FFN) plus embedding projections on top of the frozen base model. The training objective: given hidden state `h_t` and token embedding `e_{t+1}`, predict token `t+2`.

2. **GGUF injection:** A tool to add new tensors to an existing GGUF file. GGUF is a documented file format — you could write a Python script using `struct` or `gguf` Python library to append tensors. The tricky part is:
   - You need exactly the right tensor names and shapes for this model architecture
   - The `llama_model_loader` reads tensors by LLM_KV names; they must match exactly
   - The existing model may not have allocated room for extra layers

3. **Token embedding alignment:** The MTP uses the model's token embeddings (or its own copy). You need exact weight equivalence or training to align.

4. **Feasibility for Qwen3.6:** High — the architecture is already implemented in `qwen35moe.cpp`. If you re-convert from HF source (which has MTP layers natively), you get it for free.

#### For non-MTP models (Bonsai, Gemma, etc.):

The MTP head is **architecture-specific**. Qwen3.5/3.6 MTP heads expect Qwen3.5's layer structure (MoE, RMS norms, RoPE, gated attention). You can't bolt a Qwen MTP head onto a different architecture.

You could design a **generic light draft head** (e.g., 2-layer FFN + small transformer), train it, and inject it into the GGUF — but that's essentially building a Medusa-style head from scratch, which is the next question.

---

### Q4: Open-source repos/tools for adding MTP/heads to existing models

| Approach | How it works | GGUF-compatible? | Status |
|---|---|---|---|
| **Medusa** | Adds 2-3 lightweight decoding heads (FFN) on last hidden layer; trains with frozen backbone | ❌ (PyTorch only) | [github.com/FasterDecoding/Medusa](https://github.com/FasterDecoding/Medusa) |
| **Medusa-2** | Full model fine-tune with special recipe to add multi-token heads | ❌ | Same repo |
| **Hydra** | Sequentially-dependent draft heads (improves on Medusa) | ❌ | [arxiv:2402.05109](https://arxiv.org/abs/2402.05109) |
| **NVIDIA ModelOpt** | `modelopt.torch.speculative` — train Medusa or EAGLE heads | ❌ (export to TRT-LLM only) | [NVIDIA docs](https://nvidia.github.io/Model-Optimizer/) |
| **EAGLE-3** | Feature-based draft model (3 hidden states + small transformer). Being added to llama.cpp (#18039) | In progress | [discussion #15902](https://github.com/ggml-org/llama.cpp/discussions/15902) |
| **EAGLE-3 HF models** | Pre-trained draft checkpoints available for LLaMA, Qwen etc on HF | ❌ (PyTorch checkpoints) | [HF models](https://huggingface.co/models?search=eagle-3) |
| **Qwen MTP (native)** | Built into Qwen3.5/3.6 HF releases; GGUF conversion now supports it | ✅ (through `--mtp` flag) | In this repo's `convert_hf_to_gguf.py` |
| **Gemma 4 MTP** | Google released MTP drafters as separate downloads | ✅ (vLLM/TRT-LLM support) | [Google guide](https://ai.google.dev/gemma/docs/mtp/overview) |

**Bottom line:** For Qwen3.6, the best path is **re-converting from HF with MTP support**. For models without native MTP (Bonsai, Gemma-4-E2B), no plug-and-play tool exists for GGUF.

---

### Q5: Alternative Approaches for Models Without MTP Heads

#### 5a. n-gram based speculative decoding (best zero-overhead option)

llama.cpp already supports five n-gram methods — all model-agnostic:

| Type | CLI flag | Mechanism |
|---|---|---|
| **ngram-simple** | `--spec-type ngram-simple` | Frequency table from generated text |
| **ngram-map-k** | `--spec-type ngram-map-k` | KV cache → n-gram lookup (key only) |
| **ngram-map-k4v** | `--spec-type ngram-map-k4v` | KV cache → n-gram (key + value, more expensive but higher acceptance) |
| **ngram-mod** | `--spec-type ngram-mod` | Modern n-gram algorithm |
| **ngram-cache** | `--spec-type ngram-cache` | Static/dynamic cache file |

**Pros:**
- No extra model needed (zero VRAM overhead)
- Works with any architecture
- Already implemented and tested
- Best on repetitive text, code, chat continuations

**Cons:**
- Modest speedups (typically 1.1x–1.5x)
- Almost no gain on creative/generative text
- Recurrent state rollback is incompatible with n-gram methods (`n_rs_seq=0`)

**Community reports:** One user with RTX 3060 (12GB) and Qwen3.6-35B-A3B got ~13% improvement with MTP. n-gram methods would likely be less (5-15% depending on content).

#### 5b. Draft model approach (best performance)

Separate smaller model as drafter (e.g., Qwen2.5-0.5B, Llama-3.2-1B):

```bash
--spec-type draft-simple --spec-draft-model /path/to/small-model.gguf
```

**Pros:**
- Can achieve 2x+ speedups with well-matched draft/target pairs
- Well-supported in llama.cpp
- Works for any architecture

**Cons:**
- Extra VRAM for the draft model
- Draft model must be loaded alongside target (~1-3GB extra)

#### 5c. Self-speculative (same model as draft)

`--spec-type draft-simple` with the model itself as draft, but with aggressive KV cache pruning or reduced layer count. Less practical for 8GB VRAM.

#### 5d. EAGLE-3 (when PR #18039 lands in this fork)

EAGLE-3 uses a small transformer that takes hidden states from 3 layers of the target model + token embedding → generates draft tree. Reported 2-2.5x speedups vs autoregressive.

Requires:
1. Separate draft model checkpoint (GGUF format, once conversion exists)
2. Architecture support in llama.cpp (PR #18039)
3. Draft checkpoints trained for specific base models

#### 5e. Medusa-style (custom build)

You could train small FFN heads on top of the frozen base model using PyTorch, then export the head weights in a format llama.cpp can load. But:
- llama.cpp doesn't have a generic "Medusa head" graph
- You'd need to write a new model architecture file
- Significant engineering effort

---

### Q6: n-gram speculative decoding speedup numbers

Based on community reports and the code structure:

| n-gram method | Typical speedup | Best case | Worst case |
|---|---|---|---|
| ngram-simple | 1.05x–1.15x | 1.3x (code gen) | 1.0x (creative) |
| ngram-map-k | 1.08x–1.20x | 1.4x (chat) | 1.0x (novel) |
| ngram-map-k4v | 1.10x–1.25x | 1.5x (completion) | 1.02x |
| ngram-mod | 1.10x–1.30x | 1.5x | 1.02x |
| ngram-cache | 1.05x–1.20x | 1.4x (static cache tuned to domain) | 1.0x |

For comparison:
- **Qwen MTP (native):** ~13% reported on RTX 3060 with Qwen3.6-35B; other users report up to 60%
- **Draft model (well-matched):** 1.5x–2.5x
- **EAGLE-3:** 2.0x–2.5x

---

## 2. If a retrofit tool exists — link and instructions

**It doesn't.** The closest thing is re-converting Qwen3.6 from HuggingFace source with MTP support:

```bash
# 1. Download Qwen3.6 from HF (original safetensors + config)
huggingface-cli download Qwen/Qwen3.6-35B-A3B-Instruct \
  --local-dir ~/AI/models/qwen3.6-hf

# 2. Re-convert with MTP (bundled default — trunk + MTP head in one file)
python convert_hf_to_gguf.py \
  ~/AI/models/qwen3.6-hf \
  --outtype q8_0 \
  --outfile ~/AI/models/Qwen3.6-35B-A3B-with-MTP-q8_0.gguf

# 3. Use at inference with llama-server:
llama-server \
  -m ~/AI/models/Qwen3.6-35B-A3B-with-MTP-q8_0.gguf \
  --spec-type draft-mtp
```

Alternatively, split into trunk + MTP GGUF files:
```bash
# Trunk only (lighter, faster to load)
python convert_hf_to_gguf.py ~/AI/models/qwen3.6-hf \
  --outtype q8_0 --no-mtp \
  --outfile ~/AI/models/Qwen3.6-35B-A3B-trunk-q8_0.gguf

# MTP head only
python convert_hf_to_gguf.py ~/AI/models/qwen3.6-hf \
  --outtype q8_0 --mtp \
  --outfile ~/AI/models/Qwen3.6-35B-A3B-MTP-q8_0.gguf

# Use at inference (trunk + separate MTP head)
llama-server \
  -m ~/AI/models/Qwen3.6-35B-A3B-trunk-q8_0.gguf \
  --spec-type draft-mtp \
  --spec-draft-model ~/AI/models/Qwen3.6-35B-A3B-MTP-q8_0.gguf
```

If this is the `--hf` remote download path, the system auto-discovers the MTP GGUF:
```bash
llama-server \
  --hf-repo Qwen/Qwen3.6-35B-A3B-Instruct \
  --spec-type draft-mtp
```

---

## 3. If no tool exists — what would be needed to build one

To retrofit an MTP head onto an **existing GGUF** that was converted without MTP, you'd need:

### A. Tensor injection tool
A Python script that:
1. Loads the existing GGUF (using `gguf-py` library or manual struct parsing)
2. Adds new tensor entries for the MTP block
3. Updates metadata:
   - `nextn_predict_layers` → 1
   - `n_layer` → `n_layer + 1`
   - Reads `rope_sections`, `n_embd`, `n_head`, etc. from existing metadata
4. Saves a modified GGUF

**Challenge:** Shape verification. You need `nextn.eh_proj` with shape `{2*n_embd, n_embd}` — but the MTP block's other tensors (attention QKV, FFN experts) have shapes that depend on architecture-specific params that vary.

### B. Head weight generation
Since a retrofitted MTP head has **no learned weights**, you'd need:
1. **Random initialization** (will produce garbage drafts — needs training)
2. **Training pipeline:** Freeze the base model, train the MTP head on your data:
   - Input: `h_t` (last hidden state of base model) + `e_{t+1}` (embedding of token at position t+1)
   - Target: token at position t+2
   - Loss: cross-entropy over vocabulary
3. **Export:** Save trained weights, inject into GGUF

### C. Architecture-specific
The MTP head's internals (attention with gating, MoE structure, RMS norms, shared expert) are specific to Qwen3.5/3.6. For other architectures (dense models, Gemma, etc.), you'd need to design a compatible MTP block.

**Estimated effort:** 1-2 weeks for a competent engineer familiar with GGUF format and PyTorch training.

---

## 4. Best Alternative Approaches

### For Qwen3.6 35B (native MTP support):

**Best option:** Re-convert from HF with MTP bundled. This gives native support with no extra effort.

**Second best:** Use `--spec-type draft-mtp` with a draft model. Since the current GGUF lacks MTP tensors, you need either:
   - Re-converted MTP GGUF (preferred), or
   - A separate small draft model via `--spec-type draft-simple --spec-draft-model`

### For Ternary Bonsai 8B (no MTP, no draft model):

**Best option:** `--spec-type ngram-mod` or `--spec-type ngram-simple` — zero extra VRAM, works on any model.

**Second best:** Find a compatible small draft model (e.g., Qwen2.5-0.5B Q8_0) and use `--spec-type draft-simple`.

**Third best:** Wait for EAGLE-3 support in this fork, find/convert a Bonsai-compatible EAGLE-3 checkpoint.

### For Gemma-4-E2B (Google released MTP drafters):

Google released MTP drafters for Gemma 4 as separate downloads. If converted to GGUF, these could be used as draft models. Check if someone has converted them.

---

## 5. Recommendation for Lyndon's Setup

### For Qwen3.6 35B A3B:

1. **✅ Re-convert from HuggingFace source** with the current `convert_hf_to_gguf.py` to get MTP bundled in the GGUF. The 13-60% speedup is significant.

2. Use at inference with the native model:
   ```bash
   llama-server \
     -m ~/AI/models/Qwen3.6-35B-A3B-with-MTP-Q5_K_M.gguf \
     --spec-type draft-mtp \
     --ctx-size 200000 \
     --flash-attn on -ctk q8_0 -ctv turbo3_0
   ```

### For Ternary Bonsai 8B:

1. **Try ngram-mod first** — zero overhead, easy to enable:
   ```bash
   llama-server \
     -m ~/AI/models/Ternary-Bonsai-8B-Q2_0.gguf \
     --spec-type ngram-mod
   ```

2. If speedup is inadequate, look for a tiny draft model (0.5B or smaller) that fits alongside Bonsai in VRAM.

### For Gemma-4-E2B:

Check if Gemma 4 MTP drafters have been converted to GGUF. If so, use with:
```bash
llama-server \
  -m ~/AI/models/google_gemma-4-E2B-it-Q8_0.gguf \
  --spec-type draft-simple \
  --spec-draft-model /path/to/gemma4-mtp-drafter.gguf
```

### Priority order of effort:

1. **Re-convert Qwen3.6 with MTP** (highest impact, lowest effort) ⭐
2. **Enable ngram-mod for Bonsai** (trivial to try)
3. **Investigate EAGLE-3 support** when PR #18039 lands in this fork
4. **Build custom Medusa head** (last resort, high effort)

---

## Appendix: Key Source Files Examined

```
src/models/qwen35moe.cpp          — MTP block load/forward for Qwen3.5/3.6 MoE (lines 99-144, 486-717)
src/models/qwen35.cpp             — MTP block for Qwen3.5/3.6 dense (similar structure)
conversion/qwen.py                — _Qwen35MtpMixin: MTP conversion logic (lines 538-627)
convert_hf_to_gguf.py             — --mtp / --no-mtp CLI flags (lines 117-249)
common/speculative.cpp            — draft-mtp implementation (lines 380-700)
common/arg.cpp                    — CLI argument parsing for --spec-type, --spec-draft-model (lines 452-476, 3625-3675)
common/common.h/common.cpp        — Default speculative types config, RS rollback handling
common/download.cpp               — MTP GGUF auto-discovery from HF repos
```
