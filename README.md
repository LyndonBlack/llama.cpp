# llama.cpp — Ternary 1.58-bit + TurboQuant fork

![llama](https://user-images.githubusercontent.com/1991296/230134379-7181e485-c521-4d23-a0d6-f7b3b61ba524.png)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Upstream](https://img.shields.io/badge/upstream-ggml--org%2Fllama.cpp-blue)](https://github.com/ggml-org/llama.cpp)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

This fork extends `llama.cpp` with **entropy-guided KV cache compression**, achieving ~30% memory savings with zero quality loss. The highlight: Qwen3.6 35B A3B (a 35B MoE model) runs with 512K context on an RTX 3070 Ti.

## Quick start

```bash
# Build (CUDA)
cmake .. -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Run Qwen3.6 with entropy-guided KV cache — 256K context
llama-server -m Qwen3.6-35B-A3B-Q5_K_M.gguf \
  -ngl 99 --n-cpu-moe 39 --ctx-size 256000 --flash-attn on \
  -ctk q8_0 -ctv turbo3_0 \
  --entropy-profile entropy_profile_qwen_book.json \
  --entropy-prune-ratio 2.0
```

> **512K context?** Use `--n-cpu-moe 40` instead of 39. See the [full docs](docs/turboternary/README.md) for details.

## Key features

- **Entropy-adaptive KV cache** — per-layer mixed precision (q8 K for attention layers, turbo4 K for the rest)
- **TurboQuant types** — turbo2/3/4/6 for long-context inference
- **Ternary Bonsai / Q2_0 model support** — 1.58-bit GGUF models
- **MoE CPU expert offloading** — run 35B models on 8 GB VRAM
- **512K context validated** — real-world testing with a 35B model on RTX 3070 Ti

## 🎨 Quality showcase

### Walking dog animation — single-file HTML

A popular single-file HTML animation test seen on social media. Qwen3.6 35B A3B with entropy-guided KV cache (Path B, ratio 2.0) running on a single 8 GB GPU produced a visually rich walking scene (person + articulated dog + leash + parallax background) on the **first attempt**, resolving the single animation-loop bug on a clean re-prompt.

Download and open any of these in your browser:

| Model | File | Result | Time |
|-------|------|--------|------|
| **Qwen3.6 35B A3B** ⭐ | [`qwen3.6_walking_dog_animation_test.html`](demos/qwen3.6_walking_dog_animation_test.html) | ✅ Fully working — articulated figures, correct limb motion, dog walking forwards, leash physics, parallax background | 5 min 23 s (10,866 tok @ 33.6 t/s) |
| ChatGPT 5.5 | [`ChatGPT5-5_walking_dog_animation_test.html`](demos/ChatGPT5-5_walking_dog_animation_test.html) | ❌ No animation, layout issues | 3 min |
| Claude Sonnet 4.6 | [`Claude_Sonnet_4-6_walking_dog_animation_test.html`](demos/Claude_Sonnet_4-6_walking_dog_animation_test.html) | ⚠️ Good scene, but person's arms swing incorrectly and dog walks backwards | 4 min |
| Gemini Pro 3.1 | [`Gemini_pro_3-1_walking_dog_animation_test.html`](demos/Gemini_pro_3-1_walking_dog_animation_test.html) | ⚠️ Animates fairly well, but not as polished | 5 min |

> Qwen3.6 was the only model running locally on consumer hardware (Ryzen 5 3800X, 32 GB DDR4-3600, RTX 3070 Ti 8 GB). The cloud models had their full server-side compute available. Despite this, Qwen3.6 produced the best result — the only fully working, correctly animated output with proper limb articulation and dog orientation.

Hardware: Ryzen 5 3800X, 32 GB DDR4-3600, RTX 3070 Ti 8 GB. Generated 10,866 tokens in 5 min 23 sec (avg 33.6 t/s), with 11.4 sec reasoning time.

Full prompt and comparison details in [`benchmark-results/quality-prompts.md`](benchmark-results/quality-prompts.md).

The Qwen walking dog demo will also be featured as a live preview demo on the **Mostlysane Local AI** web app (see remaining research tasks).

## 📖 Full documentation

All validation results, calibration instructions, recommended configs, and architecture notes are in **[`docs/turboternary/README.md`](docs/turboternary/README.md)**.

---

The upstream `llama.cpp` README follows below. The standard build, server, API, and model documentation still applies unless noted otherwise.

## What this branch adds

### Ternary Bonsai / Q2_0 support

This branch carries Prism-derived Q2_0 / ternary model support and has been validated with:

- `Ternary-Bonsai-8B-Q2_0.gguf`
- CUDA execution on an NVIDIA RTX 3070 Ti
- `llama-cli`, `llama-server`, and `llama-bench` workflows

The Ternary Bonsai model has been useful as a fast local helper and as a quality canary for TurboKV experiments because it is small enough to test quickly while still being sensitive to KV-cache retrieval errors.

### TurboQuant / TurboKV integration

Added ggml KV-cache types:

- `turbo2_0`
- `turbo3_0`
- `turbo4_0`
- `turbo6_0` (6-bit PolarQuant K from pitcany/ollama-turboquant port)

#### KV-cache recommendations (settled from extensive testing)

| Config | Quality | Memory vs q8/q8 | Use case |
|--------|---------|----------------|----------|
| `-ctk q8_0 -ctv turbo3_0` | ✅ Best | ~530 MiB saved | Production default — best quality/memory balance |
| `-ctk turbo6_0 -ctv turbo3_0` | ⚠️ Minor generative trade-off | ~1100 MiB saved | Memory-constrained scenarios — fits larger context at slight quality cost |
| `-ctk turbo4_0 -ctv turbo3_0` | ❌ Significant regression | ~1400 MiB saved | Not recommended — fails code retrieval (3/20 send_head) and adds hallucinations |

**Why the split?** Testing showed compressed V (turbo3) is universally useful, but aggressive K compression degrades quality differently across task types:
- Retrieval (CodeNeedle): turbo6 K passes 20/20 send_head; turbo4 K fails at 3/20
- Generative coding (Prompt-Vault): turbo6 K needs 1-2 more retries than q8 K for equivalent results

For Bonsai CodeNeedle, `K=q8_0/V=turbo3_0` kept quality high while still saving memory versus q8/q8.

### CUDA and Metal integration

The branch includes:

- TurboKV cache construction and CLI/server parsing for Turbo cache types.
- CUDA FlashAttention support for mixed TurboKV combinations.
- CUDA dequantize-to-f16 FlashAttention fallback coverage for compatible mixed TurboKV paths.
- F16-K + Turbo-V CUDA FlashAttention dispatch.
- Metal TurboKV support merged into the stable branch.
- Experimental env-gated adaptive K-cache knobs for controlled testing:

```bash
TURBO_K_Q8_FIRST_N=<layers>
TURBO_K_Q8_LAST_N=<layers>
```

Those adaptive knobs are deliberately experimental. They are useful for probing layer sensitivity, but Bonsai `send_head` testing showed partial adaptive K did **not** rescue the failing full-compressed-K case; only all-q8 K passed that target.

## Recommended commands

### CUDA build used locally

```bash
cmake -S . -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-13 \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build build --target llama-cli llama-server llama-bench -j8
```

Older local builds also used static libstdc++/libgcc linker flags to avoid local CUDA/libstdc++ mismatches. If your toolchain is clean, the command above is preferred.

### Ternary Bonsai server — entropy-guided Path B (recommended)

Book-calibrated entropy profile at full 65K context. Uses Path B per-layer mixed precision.

```bash
./build/bin/llama-server \
  -m ~/AI/models/Ternary-Bonsai-8B-Q2_0.gguf \
  --alias ternary-bonsai-q2 \
  -ngl 99 \
  --ctx-size 65536 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --entropy-profile entropy_profile_bonsai_book.json \
  --entropy-prune-ratio 2.0
```

### Ternary Bonsai server — memory-saving (turbo6 low-K + entropy)

Uses turbo6 K for low-entropy layers via entropy-guided Path B. Saves additional VRAM while protecting retrieval-sensitive layers.

```bash
./build/bin/llama-server \
  -m ~/AI/models/Ternary-Bonsai-8B-Q2_0.gguf \
  --alias ternary-bonsai-q2 \
  -ngl 99 \
  --ctx-size 65536 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --entropy-profile entropy_profile_bonsai_book.json \
  --entropy-prune-ratio 2.0 \
  --entropy-low-k-type turbo6
```

### Qwen3.6 35B A3B MoE — entropy-guided Path B (recommended)

256K context with book-calibrated entropy profile. The production default — 22% KV memory savings with no quality loss (11/11 CodeNeedle, 15/16 jQuery).

> Qwen3.6 35B A3B supports **vision** (multimodal). Include `--mmproj mmproj-Qwen3.6-35B-A3B-F16.gguf --no-mmproj-offload` for vision tasks.

```bash
./build/bin/llama-server \
  -m ~/AI/models/Qwen3.6-35B-A3B-Q5_K_M.gguf \
  --mmproj ~/AI/models/mmproj-Qwen3.6-35B-A3B-F16.gguf \
  --no-mmproj-offload \
  --alias qwen3.6-35b-a3b \
  -ngl 99 \
  --n-cpu-moe 39 \
  --ctx-size 256000 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --reasoning off \
  --entropy-profile entropy_profile_qwen_book.json \
  --entropy-prune-ratio 2.0
```

> **512K context?** Use `--n-cpu-moe 40` instead of 39 and add `--override-kv qwen35moe.context_length=int:524288` to override the server's training-context cap. The model's architecture prefix is `qwen35moe` (confirmed from GGUF metadata).

### Qwen3.6 35B A3B MoE — turbo6 low-K memory-saving

Uses turbo6 K for low-entropy attention layers. Saves ~26% KV memory with only minor generative trade-off. Verified passes all CodeNeedle retrieval gates.

```bash
./build/bin/llama-server \
  -m ~/AI/models/Qwen3.6-35B-A3B-Q5_K_M.gguf \
  --mmproj ~/AI/models/mmproj-Qwen3.6-35B-A3B-F16.gguf \
  --no-mmproj-offload \
  --alias qwen3.6-35b-a3b \
  -ngl 99 \
  --n-cpu-moe 39 \
  --ctx-size 256000 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --reasoning off \
  --entropy-profile entropy_profile_qwen_book.json \
  --entropy-prune-ratio 2.0 \
  --entropy-low-k-type turbo6
```

### Qwen3.6 35B A3B MoE — 512K context (extended)

Extends the model beyond its 262144 training context using the entropy profile and metadata override. The server caps slot context to the training context unless overridden. Architecture prefix is `qwen35moe` (check your model with `--override-kv`).

- **Prefill:** ~251 t/s at 420K prompt
- **Generation:** ~8.2 t/s at 512K context
- **KV cache:** ~2,765 MiB (entropy ratio 2.0)

```bash
./build/bin/llama-server \
  -m ~/AI/models/Qwen3.6-35B-A3B-Q5_K_M.gguf \
  --mmproj ~/AI/models/mmproj-Qwen3.6-35B-A3B-F16.gguf \
  --no-mmproj-offload \
  --alias qwen3.6-35b-a3b \
  -ngl 99 \
  --n-cpu-moe 40 \
  --ctx-size 524288 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --reasoning off \
  --entropy-profile entropy_profile_qwen_book.json \
  --entropy-prune-ratio 2.0 \
  --override-kv qwen35moe.context_length=int:524288
```

### Qwen3-VL 30B A3B — entropy-guided Path B

Vision MoE with book-calibrated entropy profile. Note: requires `--mmproj` for vision tasks.

```bash
./build/bin/llama-server \
  -m ~/AI/models/Qwen_Qwen3-VL-30B-A3B-Instruct-Q5_K_L.gguf \
  --mmproj ~/AI/models/mmproj-Qwen_Qwen3-VL-30B-A3B-Instruct-f16.gguf \
  --alias qwen3-vl-30b-a3b \
  -ngl 99 \
  --n-cpu-moe 39 \
  --no-mmproj-offload \
  --ctx-size 128000 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --entropy-profile entropy_profile_qwen3vl_book.json \
  --entropy-prune-ratio 2.0
```

### Qwen3.6 35B A3B — CLI for batch/generation tasks

```bash
./build/bin/llama-cli \
  -m ~/AI/models/Qwen3.6-35B-A3B-Q5_K_M.gguf \
  -ngl 99 \
  --n-cpu-moe 35 \
  --ctx-size 200000 \
  --flash-attn on \
  -ctk q8_0 \
  -ctv turbo3_0 \
  --reasoning off \
  --entropy-profile entropy_profile_qwen_book.json \
  --entropy-prune-ratio 2.0
```

For Qwen reasoning models, `--reasoning off` is recommended for benchmark harnesses such as CodeNeedle unless thinking output is explicitly desired.

### Self-calibration (creating your own entropy profile)

Run the calibration tool with a long-form text file to generate a model-specific entropy profile:

```bash
./build/bin/llama-entropy-calibrate \
  -m ~/AI/models/Your-Model.gguf \
  --cal-text /path/to/reference_text.txt \
  --flash-attn on -ngl 99 \
  -ctk f16 -ctv f16 -c 512
# Produces entropy_profile.json — pass to --entropy-profile
```

> Calibration requires flash-attn to be temporarily disabled internally. Use f16 KV types and a context size that fits your GPU's compute buffer budget. For large models (>15B), reduce `-ngl` to free VRAM.

## Testing and benchmark summary

Detailed logs live in:

- [`docs/turboternary/`](docs/turboternary/)
- [`benchmark-results/2026-05-07-turboternary/`](benchmark-results/2026-05-07-turboternary/)

### Ternary Bonsai performance

Validated on `Ternary-Bonsai-8B-Q2_0.gguf` with various TurboKV configs (all `--flash-attn on`):

**Benchmark (`llama-bench -p 512 -n 128 -r 1`):**
- `q8_0/V=turbo3_0`: ~3372 pp512 t/s, ~107 tg128 t/s
- `turbo4_0/V=turbo3_0`: ~3268 pp512 t/s, ~104 tg128 t/s
- `turbo6_0/V=turbo3_0`: ~3168 pp512 t/s, ~99 tg128 t/s

**Memory at 32k context (RTX 3070 Ti 8GB):**
| Config | KV MiB | K MiB | V MiB |
|--------|--------|-------|-------|
| q8_0 + turbo3_0 | 1918 | 1468 | 450 |
| turbo6_0 + turbo3_0 | 1350 | 900 | 450 |
| turbo4_0 + turbo3_0 | 1062 | 612 | 450 |

**Long-context memory smoke tests (RTX 3070 Ti):**
- turbo6 at 65k (full Bonsai context): `2700 MiB` KV, ~2116 MiB free VRAM — fits comfortably
- 96k, `K=turbo4_0/V=turbo3_0`: fit fully in GPU RAM, KV `3186 MiB`
- 128k, `K=turbo4_0/V=turbo3_0`: allocation and coherent short generation passed, KV `4248 MiB`
- 128k, `K=q8_0/V=turbo3_0`: allocation passed, KV `6696 MiB`

### Qwen3.6 35B A3B performance

Validated with `Qwen3.6-35B-A3B-Q5_K_M.gguf`, CPU MoE offload (--n-cpu-moe 39-40), entropy-guided Path B at ratio 2.0, TurboKV (q8 K + turbo3 V), flash-attn on.

**Speed benchmarks (RTX 3070 Ti 8GB, Ryzen 5 3800X, 32 GB DDR4-3600):**

| Prompt | Context | Prefill (t/s) | Generation (t/s) | Notes |
|--------|---------|:-------------:|:----------------:|-------|
| 1K | 4K | 326.5 | 42.0 | Short prompt baseline |
| 8K | 16K | 385.8 | 39.5 | Sweet spot for speed |
| 32K | 64K | 386.2 | 33.3 | Steady prefill |
| 100K | 128K | 362.6 | 22.3 | Realistic long-doc |
| ~420K | 512K* | 251.1 | 8.2 | Extended with override-kv |

> *512K context requires `--override-kv qwen35moe.context_length=int:524288` to bypass the server's training-context cap. Uses `--n-cpu-moe 40`. Prefill speed drops at 512K due to larger compute graph overhead. Generation slows as O(n²) attention cost grows with context size.

**KV cache memory (entropy Path B, ratio 2.0):**

| Context | KV Cache | VRAM Free |
|---------|:--------:|:---------:|
| 256K | ~1,600 MiB | ~2 GB |
| 512K | ~2,765 MiB | ~1 GB |

### CodeNeedle quality testing

CodeNeedle has been used as a retrieval/code-quality gate, not just a speed benchmark:

**Qwen3.6 35B `http_server` (32k context):**
| Config | Score | Primary | Halluc | Bonus |
|--------|-------|---------|--------|-------|
| No compression | 11/11 | 220/220 | 0 | 0 |
| q8_0 + turbo3_0 | 11/11 | 220/220 | 0 | 0 |
| turbo4_0 + turbo3_0 | 11/11 | 214/220 | 23 | 81 |

**Qwen3.6 jQuery comparison:**
| Config | Score | Primary | Halluc | Bonus |
|--------|-------|---------|--------|-------|
| No compression | 15/16 | 273/320 | 31 | 15 |
| turbo4_0 + turbo3_0 | 15/16 | 276/320 | 63 | 81 |
| High-quality K + compressed V | 15/16 | 287/320 | 32 | 43 |

**Bonsai 8B `http_server` 32k — the critical `send_head` comparison:**
| Config | Score | Primary | Halluc | Bonus | send_head |
|--------|-------|---------|--------|-------|-----------|
| q8_0 + q8_0 | 11/11 | 207/220 | 218 | 223 | ✅ 20/20 |
| q8_0 + turbo3_0 | 11/11 | 218/220 | 194 | 231 | ✅ 20/20 |
| **turbo6_0 + turbo3_0** | **10/11** | **203/220** | **219** | **207** | **✅ 20/20 (standalone)** |
| turbo4_0 + turbo3_0 | 10/11 | 181/220 | 885 | 199 | ❌ 1/20 |

Turbo6 passes the `send_head` gate at 20/20 when tested standalone — only turbo4 fails catastrophically. The sequential full-suite 10/11 result for turbo6 is due to function-name ambiguity in the corpus (two `send_head` variants in the same file), not K quality.

Interpretation: raw speed and recall are not enough. KV compression must also preserve useful coding/assistant behavior.

### Prompt-Vault real-world build testing

Prompt-Vault has been used as an additional practical coding/assistant benchmark: <https://github.com/w512/Prompt-Vault>. These tests ask the model to build small browser apps across easy (ToDo, Bubble Sort), medium (Sorting Visualization), and hard (Kanban Board) prompts. This catches failures that retrieval or short coherence tests miss.

**Qwen3.6 35B Q5_K_M at 200k context (~36-40 tok/s):**

| Level | q8 K + turbo3 V | turbo6 K + turbo3 V |
|-------|----------------|--------------------|
| ToDo List | ✅ Pass — fully functional, good looking | ✅ Pass — fully functional, even without reasoning |
| Bubble Sort | ✅ Pass — fully functional, looks great | ✅ Pass — first attempt lacked Reset, clean second attempt |
| Sorting Viz | ✅ Pass — fully functional, looks great | ✅ Pass — visual issues first pass, resolved with retry |
| Kanban Board | ✅ Pass — partial first pass, fully working second pass | ✅ Pass — functional but less tidy, lacks side-scroll |

**Bonsai 8B Q2_0 at 65k context (~70-90 tok/s):**

| Level | q8 K + turbo3 V | turbo6 K + turbo3 V |
|-------|----------------|--------------------|
| ToDo List | ❌ Partial — mark-item-done never worked | ✅ Pass — simpler but functional |
| Bubble Sort | ❌ Fail — UI only after 3 attempts | ❌ Fail — same outcome |
| Sorting Viz | ❌ Partial — UI only, no data | ❌ Partial — same as q8 |
| Kanban Board | — Skipped (beyond capability) | — Skipped |

**Key takeaway:** Turbo6 K shows a subtle generative quality trade-off. Qwen3.6 remains a solid coding partner with turbo6, but may need 1-2 extra retries vs q8 K for equivalent results. Bonsai is already at its capability ceiling; turbo6 doesn't make it worse but doesn't help either.

For production coding, `K=q8_0/V=turbo3_0` remains the recommended path. Use `turbo6 K` when memory is the binding constraint and you're willing to accept slightly less consistent first-pass outputs.

## Current technical notes

### Turbo3 block size

This branch already uses Turbo3 block size 128:

```text
QK_TURBO3       = 128
QK_TURBO3_GROUP = 128
block_turbo3_0  = 50 bytes
3.125 bits/value, about 5.12x versus fp16 KV
```

The CUDA set-rows path already launches 128-thread WHT groups for this mode.

### Recommended KV-cache guidance (settled)

Through extensive CodeNeedle retrieval testing and Prompt-Vault generative coding tests across Qwen3.6 and Bonsai models, the following recommendations are established:

- **Production default:** `-ctk q8_0 -ctv turbo3_0` — best quality, best generative consistency, ~530 MiB savings vs q8/q8
- **Memory-constrained (recommended fallback):** `-ctk turbo6_0 -ctv turbo3_0` — passes all retrieval gates, minor generative trade-off, ~1100 MiB savings vs q8/q8. Use when you need to fit a larger context on limited VRAM.
- **Avoid:** `-ctk turbo4_0` — fails code retrieval benchmarks (3/20 send_head) and adds hallucinations even on large models
- **Known risk:** Full compressed K can subtly degrade generative coding consistency even when retrieval looks fine. Test both if quality is critical.
- **Not promising (discounted):**
  - Layer-only adaptive K protection (env knobs `TURBO_K_Q8_FIRST_N` / `TURBO_K_Q8_LAST_N`) — Bonsai `send_head` failed unless all K layers were q8; any single turbo-compressed layer could break retrieval.
  - Pre-RoPE K quantization (branch `turboternary-poc-prerope-k`) — numerical validation showed +0.02 dB SNR improvement for turbo4 pre-RoPE vs post-RoPE, i.e. essentially zero. The quality regression with 4-bit K is inherent to the precision, not the RoPE ordering. See `tools/prerope-validate.cpp`.

## Research sources and references

This branch pulls ideas, comparisons, or implementation clues from several places. Licensing matters: not all code is suitable for direct copying.

- Upstream `llama.cpp`: <https://github.com/ggml-org/llama.cpp>
- This fork: <https://github.com/LyndonBlack/llama.cpp-Ternary-1.58Bit-and-TurboQuant>
- PrismML llama.cpp work: <https://github.com/PrismML-Eng/llama.cpp>
- TheTom llama.cpp TurboQuant work: <https://github.com/TheTom/llama-cpp-turboquant>
- TheTom TurboQuant Plus: <https://github.com/TheTom/turboquant_plus>
- 0xSero TurboQuant: <https://github.com/0xSero/turboquant> — GPL-3.0 local repo; use as architectural reference only, do not copy into this MIT fork.
- tonbistudio TurboQuant PyTorch: <https://github.com/tonbistudio/turboquant-pytorch> — useful corrected findings around MSE-only/no-QJL, asymmetric K/V, residual windows, and generation quality.
- pitcany Ollama TurboQuant: <https://github.com/pitcany/ollama-turboquant> — future runtime/kernel integration lead.
- CodeNeedle benchmark: <https://github.com/alexziskind1/codeneedle>
- Prompt-Vault prompt suite: <https://github.com/w512/Prompt-Vault>
- Entropy-adaptive KV-cache lead: <https://github.com/SCJedi/entropy-adaptive-kv-cache>
- Independent TurboQuant landscape analysis: <https://www.frr.dev/posts/turboquant-one-month-later-implementations-controversy-benchmarks/>

Key research conclusions driving this branch:

- MSE/PolarQuant-style compression is useful; QJL has not looked attractive in practical community implementations.
- Asymmetric K/V precision is important: keys need more care than values.
- Code and assistant-style tests are necessary; MSE/cosine/needle metrics alone can miss quality failures.
- Turbo6 (6-bit PolarQuant) is a viable memory-saving K format that passes all retrieval gates with only minor generative trade-off.
- Turbo4 (4-bit PolarQuant) is not recommended — it fails code retrieval and adds hallucinations.
- For real K memory savings beyond turbo6, the next path would likely be a higher-precision MSE-only K format or residual-window approaches (keep last N tokens at full precision, compress the rest).

## Branch policy

Treat the current branch as a working integration branch. More invasive work should happen on feature branches, for example:

- `turboternary-turbo-k5-k6`
- `turboternary-residual-window`
- `turboternary-ollama-runtime-review`
- `turboternary-prompt-vault-eval`

## Upstream llama.cpp README

The remaining sections are inherited from upstream `llama.cpp`.

## ⚡ This fork — MoE expert cache (VRAM-resident hot experts)

For MoE models whose routed experts live in system RAM (`--n-cpu-moe`), this fork can keep the
most-frequently-routed experts of each layer **resident in VRAM**. Decode runs the hot experts on
GPU and only the cold remainder on CPU; the two halves are merged exactly, so output is
**bit-identical** to baseline. Opt-in, off by default.

Measured on an RTX 3060 12GB (`-ngl 99 -ncmoe 99 -fa 1`):

| Model | Baseline tg | Cached tg | Prefill |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B Q4_K_M (256 experts/layer) | 42.3 | **51.3 (+21%)** @ 124 slots | +14% |
| — same, stacked with `--spec-type draft-mtp` | 41.7 | **69.3 (+66%)** @ 112 slots | — |
| — same, plus async CPU splits (default on) | 41.7 | **74.2 (+78%)** @ 88 slots | — |
| GLM-4.7-Flash Q4_K_M (64 experts/layer) | 32.1 | **46.3 (+44%)** @ 40 slots | +64% |
| Laguna-S-2.1-118B-A8B IQ4_XS (256 experts/layer) | 11.5 | **12.1 (+5%)** @ 36 slots | +12% |

Supported architectures: `qwen35moe`, `deepseek2`, `laguna` (plain fused-SILU gated expert FFN,
separate gate/up/down tensors). Other architectures run unchanged.

### Quick start

**1. Capture a routing profile** (one time per model — records which experts the router picks):

```bash
MOE_TRACE_OUT=mymodel-code.csv ./build/bin/llama-moe-trace -m model.gguf \
  -ngl 99 -ncmoe 99 -fa 1 -c 4096 -n 512 -p "<a code-flavored prompt>"

MOE_TRACE_OUT=mymodel-chat.csv ./build/bin/llama-moe-trace -m model.gguf \
  -ngl 99 -ncmoe 99 -fa 1 -c 4096 -n 512 -p "<a chat-flavored prompt>"

cat mymodel-code.csv mymodel-chat.csv > mymodel-merged.csv
```

512 generated tokens per prompt is enough. Merge traces from contrasting workloads — a merged
profile measures within 1% of per-workload specialist profiles, so one merged CSV per model is
all you need.

**2. Serve with the cache:**

```bash
./build/bin/llama-server -m model.gguf -ngl 99 -ncmoe 99 -fa 1 \
  --moe-cache-profile mymodel-merged.csv --moe-cache-slots 112
```

Also works per model in a `--models-preset` INI section (`moe-cache-profile = ...`,
`moe-cache-slots = ...`), and as env vars `LLAMA_ARG_MOE_CACHE_PROFILE` / `LLAMA_ARG_MOE_CACHE_SLOTS`
(or legacy `GGML_MOE_CACHE_PROFILE` / `GGML_MOE_CACHE_SLOTS`, which `llama-bench` also accepts).

**3. Confirm it engaged** — look for this line at load:

```
init_moe_expert_cache: expert cache: 40 layers x 112 slots, 8164.00 MiB uploaded to CUDA0
```

A warning instead of this line means the cache fell back to baseline (see Tuning).

### Tuning

- **`--moe-cache-slots` is the main knob** — experts cached per layer. Throughput rises with slot
  count until the pack no longer fits in VRAM. The pack is all-or-nothing: an oversized request
  logs `pack allocation failed - expert cache disabled` and runs at baseline speed (it does not
  partially fill). The warning reports the per-slot cost and the maximum count that could fit —
  set slots to that, minus headroom for KV/compute buffers which allocate afterwards.
- **The cold and hot chains overlap by default.** CPU graph splits run on a worker thread so the
  GPU hot chain executes concurrently with the CPU cold chain (`--no-sched-async-cpu` to disable;
  `llama-bench --sched-async-cpu 0,1` benches both). Worth +4-5% with speculative decoding, ~±2%
  without it; outputs stay bit-identical either way.
- **Leave ~900 MB of VRAM free beyond the pack.** A slot count that loads can still crash on the
  first large prompt: runtime CUDA pool growth allocates beyond what the load-time check sees.
  Size slots against the biggest prompt you will serve, not against "it loaded".
- **Fill VRAM to just under the ceiling, don't sweat the split.** Near the maximum, a marginal MB
  is worth about the same as cache slots or as fully-resident layers (lower `--n-cpu-moe`).
  Pure `-ncmoe 99` + max slots is the simple default; a hybrid (e.g. `-ncmoe 30` + fewer slots)
  buys ~1% decode and ~3% prefill at best.
- **Context size competes with the pack.** KV grows with `-c` and shrinks the viable slot count.
  Compressing the KV cache (`-ctk`/`-ctv`, e.g. TurboQuant types) frees VRAM that converts
  directly into slots — often worth more than the KV precision costs.
- **Speculative decoding stacks multiplicatively.** `--spec-type draft-mtp` composes with the
  cache (+48% cache × +12% MTP ≈ +66% on Qwen); reserve ~1 GB for the draft context by dropping
  a few slots.
- **Expert size decides the payoff.** Big experts (GLM: ~5 MiB each) gain the most per slot;
  small experts need high slot counts before the win beats the dual-path overhead (~25% traffic
  coverage is roughly break-even). If VRAM only fits <15% of the expert count, expect single-digit
  gains (Laguna above).
- **Profiles are model-specific, workload-tolerant.** A wrong-workload profile still helps
  (+28% measured on Qwen worst-case) but loses about half the win; the merged profile recovers
  nearly all of it. Regenerate only if your usage changes character entirely.

### Troubleshooting

| Symptom | Cause |
| --- | --- |
| `cannot open profile '...'` | Path not visible to the process (e.g. not mounted into the container). |
| `pack allocation failed` | Slot count too big — read the fit math in the warning and reduce. |
| `no CPU-resident MoE layers` | Experts are already on GPU (no `--n-cpu-moe`) — nothing to cache. |
| No init line, no warning | Architecture not wired for the cache — model runs unchanged. |
| Model loads, then context creation OOMs | Pack fits but KV/compute don't — drop a few slots or shrink/compress KV. |

## Recent API changes

- [Changelog for `libllama` API](https://github.com/ggml-org/llama.cpp/issues/9289)
- [Changelog for `llama-server` REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

## Hot topics

- **Hugging Face cache migration: models downloaded with `-hf` are now stored in the standard Hugging Face cache directory, enabling sharing with other HF tools.**
- **[guide : using the new WebUI of llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/16938)**
- [guide : running gpt-oss with llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/15396)
- [[FEEDBACK] Better packaging for llama.cpp to support downstream consumers 🤗](https://github.com/ggml-org/llama.cpp/discussions/15313)
- Support for the `gpt-oss` model with native MXFP4 format has been added | [PR](https://github.com/ggml-org/llama.cpp/pull/15091) | [Collaboration with NVIDIA](https://blogs.nvidia.com/blog/rtx-ai-garage-openai-oss) | [Comment](https://github.com/ggml-org/llama.cpp/discussions/15095)
- Multimodal support arrived in `llama-server`: [#12898](https://github.com/ggml-org/llama.cpp/pull/12898) | [documentation](./docs/multimodal.md)
- VS Code extension for FIM completions: https://github.com/ggml-org/llama.vscode
- Vim/Neovim plugin for FIM completions: https://github.com/ggml-org/llama.vim
- Hugging Face Inference Endpoints now support GGUF out of the box! https://github.com/ggml-org/llama.cpp/discussions/9669
- Hugging Face GGUF editor: [discussion](https://github.com/ggml-org/llama.cpp/discussions/9268) | [tool](https://huggingface.co/spaces/CISCai/gguf-editor)
- WebGPU support is now available in the browser, see a blog/demo introducing it [here](https://reeselevine.github.io/llamas-on-the-web/).

----

## Quick start

A few options to get `llama.cpp` installed on your machine:

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
