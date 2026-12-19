# VeloceNPU

VeloceNPU is a C++20 local LLM, multimodal, ASR, reranking, decision, and embeddings inference engine for AMD Ryzen AI NPUs, forked from [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM). It preserves upstream XDNA 2 (`aie2p`, 8-column) support while adding native XDNA 1 (`aie2`, 4 compute columns × 4 rows) hardware detection, catalog filtering, and a shared 16-core BF16->FP32 GEMM prefill + 4-column 14-core Q4NX hybrid CPU/NPU `L = 1` decode runtime covering **86 models** (100% `aie2p` catalog parity plus LFM3 multimodal) across all forty engine families (`LFM3` including `lfm3-dspark:1.7b` speculative decoding and `VL`/`Audio`/`Omni`, `LFM2/LFM2.5`, `Llama 3 / DeepSeek-R1-Llama`, `Qwen 3 / DeepSeek-R1-Qwen3`, `Qwen3-Reranker-8B`, `Qwen3-VL` & `Qwen3-VL Flash` VLM, `Qwen 3.5` 0.8B/2B/4B/9B Gated DeltaNet VLM + `DFlash2` speculative decoding, `Qwen 3.6-MoE` 35B-A3B VLM, `Qwen 3.8-MTP / DFlash2 27B` hybrid Gated DeltaNet + Vision + speculative decoding, `Qwen 4` 35B-A3B / Low-Mem VNNI / DFlash2 speculative VLM, `Qwen 2.5`, `Qwen 2.5-VL` VLM, `Phi-4-mini`, `Gemma 3 Text`, `Gemma 3 4B / MedGemma / TranslateGemma` VLM, `Gemma 4 E2B/E4B & Nemotron 3.5 Bolt E4B` Vision/Audio/Text Per-Layer-Input multimodal LLMs + `Flash` + `DFlash2` / `MTP` speculative decoding, `Gemma 4 12B-IT` encoder-free Vision/Video/Audio/Text multimodal LLM, `GPT-OSS 20B / Safeguard` MXFP4 MoE with attention sinks, `Nanbeige 4.1`, `HunYuan Hy-MT2/Hy-MT3` translation, `Hy-Memory 30B-A3B` 128-expert MoE, `Inkling-2 Mini` 26B-A3B looped MoE VLM + `DFlash2` speculative decoding, `MiniCPM 5 15B-A2.5B` MoE, `MiniCPM-OCR` VLM, `MiniCPM-V 4.7` Q4_K / Q8_0 / BF16 / 35B-A3B MoE VLM, `D1 / D1-Omni` (`600M`/`2B`/`3B`) System One text/vision/audio decision scoring, `D3` (`edge`/`lite`/`nano`/`mini`/`flash`/`turbo`/`ultra`) System One multimodal decision scoring, `Whisper V3 Turbo / Medium` ASR, `Parakeet-TDT-0.6B v2/v3` ASR, `Cohere Transcribe 2 Nano` ASR, `Qwen3-ASR / Confucius4-R2T2 1.7B` ASR, `EmbeddingGemma`, and `EmbeddingGemma 2` multimodal text/image/audio embeddings).

## Platform Support

| Platform | Silicon | Status |
| --- | --- | --- |
| `aie2` | AMD XDNA 1 (Phoenix / Hawk Point, PCI ID `0x1502`, 4 compute columns) | Supported for **86 models** (100% `aie2p` catalog parity + LFM3 multimodal) across all **40 engines**: `lfm3` (text, `lfm3-dspark:1.7b` speculative decode, `lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`), `lfm2`, `llama3`, `qwen3`, `qwen3-reranker` (`qwen3-reranker:8b` batched scoring), `qwen3vl` (`qwen3vl-it:4b`), `qwen3vl-flash` (`qwen3vl-flash:4b`), `qwen3.5` (`qwen3.5:0.8b`, `qwen3.5:2b`, `qwen3.5:4b`, `qwen3.5:9b`, `qwen3.5-dflash2:4b` Gated DeltaNet + ViT VLM + DFlash2 speculative decoding), `qwen3.6-moe` (`qwen3.6-moe:35b-a3b` 256-expert Gated DeltaNet MoE + ViT VLM), `qwen3.8-mtp` (`qwen3.8-mtp:27b`, `qwen3.8-dflash2:27b` 64-layer hybrid Gated DeltaNet + ViT VLM + MTP / DFlash2 speculative decoding), `qwen4` (`qwen4:35b-a3b`, `qwen4-lowmem:35b-a3b`, `qwen4-dflash2:35b-a3b` 4-stream hyper-connection Gated DeltaNet + 256-expert MoE + ViT VLM + DFlash2 speculative decoding), `qwen2`, `qwen2vl` (`qwen2.5vl-it:3b` VLM), `phi4`, `gemma3-text`, `gemma3` (`gemma3:4b`, `medgemma:4b`, `medgemma1.5:4b`, `translategemma:4b` SigLIP VLM), `gemma4e` & `gemma4e-flash` (`gemma4-it:e2b`, `gemma4-it:e4b`, `gemma4e-flash:e2b`, `gemma4e-flash:e4b`, `nemotron3.5-bolt:e4b` Vision + Audio Conformer + Per-Layer-Input multimodal LLMs), `gemma4e-dflash` & `gemma4e-dflash-flash` (`nemotron3.5-bolt-dflash:e4b`, `nemotron3.5-bolt-dflash-flash:e4b`, `gemma4-mtp:e4b`, `gemma4e-mtp-flash:e4b` DFlash2 & MTP speculative multimodal LLMs), `gemma4-12b` (`gemma4-it:12b` encoder-free Vision/Video/Audio/Text multimodal LLM), `gpt-oss` (`gpt-oss:20b`, `gpt-oss-sg:20b` 32-expert MXFP4 MoE with attention sinks and sliding window), `nanbeige` (`nanbeige4.1:3b`), `hunyuan` (`hy-mt2-flash:1.8b`, `hy-mt3-flash:1.8b` translation), `hy-memory` (`hy-memory:30b-a3b` 128-expert Q4_K MoE), `inkling-2` (`inkling-2:mini`, `inkling-2-dflash2:mini` looped 128-expert MoE VLM + DFlash2 speculative decoding), `minicpm5` (`minicpm5:15b-a2.5b` 160-expert Q4_K MoE), `minicpm-ocr` (`minicpm-ocr:1.0` Gated DeltaNet + SigLIP OCR VLM), `minicpm-v-4.7` (`minicpm-v-4.7:1b`, `minicpm-v-4.7-q80:1b`, `minicpm-v-4.7-bf16:1b`, `minicpm-v-4.7-moe:35b-a3b` Gated DeltaNet + 256-expert MoE + SigLIP VLM), `d1` / `d1-omni` (`d1-omni:600m`, `d1-omni:2b`, `d1:2b`, `d1:3b` System One text/vision/audio decision scoring), `d3` (`d3:edge`, `d3:lite`, `d3:nano`, `d3:mini`, `d3:flash`, `d3:turbo`, `d3:ultra` System One multimodal decision scoring), `whisper` (`whisper-v3:turbo`, `whisper:medium` ASR), `parakeet-tdt` (`parakeet-tdt-v2:0.6b`, `parakeet-tdt-v3:0.6b` FastConformer ASR), `cohere-transcribe2` (`cohere-transcribe2:nano` 14-language ASR), `r2t2` (`r2t2:1.7b` Qwen3-ASR multilingual speech recognition), `embed-gemma`, and `embed-gemma2` (`embed-gemma2:740m` text/image/audio embeddings) engines (16-core AIE2 NPU BF16 GEMM prefill/encode + 4-column 14-core Q4NX hybrid CPU/NPU `L = 1` decode across 29 Q4NX/Q4_K/Q4_0 engines via XRT + zero-copy `mmap` weight/embedding loaders + multi-slot & content-hashed media prefix caching + 3-way co-loaded chat, embeddings, and ASR within 6 hardware contexts) |
| `aie2p` | AMD XDNA 2 (Strix / Strix Halo / Krackan Point, 8 columns) | Upstream FastFlowLM catalog and bitstreams preserved |
| `dev04` | Next-generation AMD XDNA | Upstream FastFlowLM support preserved |

The three 256-row BF16 GEMM overlays use 64 × 64 × 64 core tiles. On a Ryzen 7 8845H, the 256 × 2048 × 2048 overlay ran in 0.971 ms (2.21 TFLOP/s). See [XDNA 1 architecture and benchmarks](docs/aie2-architecture.md) for runtime coverage and measurements.

## Quick Start (Linux XRT — AIE2 & AIE2P)

### Prerequisites

- Linux kernel with `amdxdna` driver (`accel0`) and XRT (`libxrt_coreutil`)
- CMake >= 3.22, C++20 compiler (GCC >= 12 or Clang >= 15), Ninja, Boost, libcurl, libedit, OpenMP

### Build

Linux XRT builds automatically compile all 40 in-tree AIE2-capable engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `qwen3_rerank_npu`, `qwen3vl_npu`, `qwen3vl_flash`, `qwen3_5vl_npu`, `qwen3_6_moe_npu`, `qwen3_8mtp_npu`, `qwen4_moe_npu`, `gemma_embedding`, `embedding_gemma2_npu`, `whisper_npu`, `parakeet_tdt_npu`, `cohere_asr_npu`, `qwen3_asr_npu`, `qwen2_npu`, `qwen2vl_npu`, `phi4_npu`, `gemma_text_npu`, `gemma_npu`, `gemma4_12b_npu`, `gemma4e_npu`, `gemma4e_flash`, `gemma4e_dflash`, `gemma4e_dflash_flash`, `gpt_oss_npu`, `nanbeige_npu`, `hunyuan_npu`, `hy_mem_npu`, `inkling2_npu`, `minicpm5_moe_npu`, `minicpm_ocr_npu`, `minicpm_v_4_7_npu`, `minicpm_v_4_7_bf16_npu`, `minicpm_v_4_7_q80_npu`, `minicpm_v_4_7_moe_npu`, `d1o_npu`, `d3_npu` via `-DFLM_BUILD_LFM3=ON` and `-DFLM_BUILD_AIE2_ENGINES=ON` by default) and stage `model_list.json`, `model_info.json`, and `xclbins_aie2/` alongside `flm` so both build-tree (`./build-xrt/flm`) and installed (`./dist-xrt/bin/flm`) binaries work out of the box:

```bash
git clone --recursive https://github.com/khoipm06/VeloceNPU.git
cd VeloceNPU

cmake -S src --preset linux-default -B build-xrt
cmake --build build-xrt -j
cmake --install build-xrt --prefix dist-xrt
```

For HRX runtime builds (AIE2P / upstream SDK packaging):

```bash
./hrx-integration/fetch-hrx-release.sh
cmake -S src --preset linux-portable -B build-hrx \
  -DFLM_USE_HRX=ON
cmake --build build-hrx -j
```

### Validate Hardware

```bash
./dist-xrt/bin/flm validate
```

Example output on an AMD Ryzen 7 8845H (Hawk Point / XDNA 1):

```text
[Linux]  Kernel: 7.x
[Linux]  NPU: /dev/accel/accel0 with 5 columns
[Linux]  NPU FW Version: 1.5.5.391
[Linux]  NPU clocks: MP-NPU 400 MHz, H-Clock 800 MHz (power mode: default)
[Linux]  amdxdna version: 0.10
[Linux]  NPU platform: aie2
[Linux]  XDNA 1 overlays: 5 GEMM + Q4NX matvec (<install-dir>/xclbins_aie2)
```

### Run & Serve

```bash
# List models supported on the detected NPU platform
./dist-xrt/bin/flm list

# Select an efficiency profile on XDNA 1 (powersaver | balanced | performance | turbo)
./dist-xrt/bin/flm run lfm3:1.7b --pmode balanced

# Interactive CLI chat (pulls automatically if absent; multimodal models accept `/input <path>`)
./dist-xrt/bin/flm run lfm3:1.7b
./dist-xrt/bin/flm run lfm3-vl:2b
./dist-xrt/bin/flm run lfm3-omni:2b

# OpenAI-compatible HTTP server (chat, image_url/input_audio multimodal, ASR, standalone or 3-way co-loaded)
./dist-xrt/bin/flm serve llama3.2:1b --port 52625
./dist-xrt/bin/flm serve lfm3-omni:2b --port 52625
./dist-xrt/bin/flm serve -e embed-gemma:300m --port 52625
./dist-xrt/bin/flm serve -a whisper-v3:turbo --port 52625
./dist-xrt/bin/flm serve qwen2.5-it:3b -e embed-gemma:300m -a whisper-v3:turbo --port 52625
```

First load of `lfm3-vl:2b`, `lfm3-audio:2b`, or `lfm3-omni:2b` atomically converts the pulled HuggingFace `model.safetensors` into a local `model.q4nx` cache inside the model directory (no Python or PyTorch runtime required). Multimodal models support image and/or audio understanding with text output.

## Environment Variables

| Variable | Values / Default | Purpose |
| --- | --- | --- |
| `VELOCE_PLATFORM` / `FLM_FORCE_PLATFORM` | `aie2`, `aie2p`, `dev04` | Override detected NPU platform |
| `FLM_MODEL_PATH` | default `~/.config/flm/models` | Directory for downloaded model weights |
| `FLM_XCLBIN_PATH` | asset root path | Override directory containing `xclbins/` and `xclbins_aie2/` |
| `FLM_AIE2_PREFILL` | `aie2` (default) / `host` | Select GEMM backend for AIE2 engines (`lfm2`, `llama3`, `qwen3`, `qwen2`, `phi4`, `gemma3-text`, `whisper-v3`, `embed-gemma`) |
| `FLM_AIE2_PREFILL_MIN` | default `96` (`32` for `embed-gemma`, `128` for `whisper-v3`) | Minimum chunk length dispatched to 16-core AIE2 NPU GEMM |
| `FLM_AIE2_DECODE` | `hybrid` (default) / `npu` / `cpu` | Select single-token (`L = 1`) Q4NX decode backend for eligible projections on XDNA 1, including opt-in Whisper decode |
| `FLM_AIE2_WHISPER_DECODE` | `0` (default) / `1` | Enable optional 2nd `hw_context` slot (`q4nx_matvec_4col`) for `whisper-v3:turbo` decoder and `lm_head` (`0` keeps Whisper at 1 slot for 3-way co-loading) |
| `FLM_AIE2_DECODE_MIN_MB` | default `14.0` | Minimum projection weight size (MiB) dispatched to hybrid CPU+NPU `L = 1` decode |
| `FLM_AIE2_DECODE_NPU_RATIO` | default `0.42` (`0.0..1.0`) | Fraction of output rows assigned to the 4-column AIE2 Q4NX matvec overlay in `hybrid` decode mode |
| `FLM_AIE2_DECODE_VERIFY` | `0` / `1` | Compare every AIE2 Q4NX `L = 1` decode projection against the AVX-512 CPU reference (flushed automatically at generation / HTTP request boundaries) |
| `FLM_AIE2_DECODE_PROFILE` | `0` / `1` | Print AIE2 Q4NX `L = 1` dispatch counts, wait latency, overlap %, and effective NPU bandwidth (flushed automatically at generation / HTTP request boundaries) |
| `FLM_AIE2_VERIFY` | `0` / `1` | Compare every AIE2 NPU prefill/encode projection against FP32 CPU reference |
| `FLM_AIE2_PROFILE` | `0` / `1` | Print AIE2 NPU dispatch counts, wall/wait/prep latency, and effective GFLOP/s |
| `LFM3_PREFILL` | `aie2` (on `aie2`), `mm+attn+swa` (on `aie2p`), `host` | Select LFM3 prefill backend |
| `LFM3_PREFILL_MIN` | default `96` on `aie2`, `128` on `aie2p` | Minimum prompt chunk length dispatched to NPU prefill |
| `LFM3_DECODE` | `conv`, `full`, `host` (on `aie2p`; use `FLM_AIE2_DECODE` on `aie2`) | Select LFM3 decode backend |
| `LFM3_VERIFY` | `0` / `1` | Compare every AIE2 NPU linear projection against CPU FP32 reference |
| `LFM3_PROFILE` | `0` / `1` | Print AIE2 NPU dispatch counts, wall/wait/prep latency, and effective GFLOP/s |
| `FLM_PREFILL_THREADS` | positive integer | Override OpenMP thread count for host CPU stages |

## Architecture & Development

- [docs/aie2-architecture.md](docs/aie2-architecture.md) — AIE2 16-core GEMM prefill, 4-column Q4NX `L = 1` hybrid decode, hardware constraints, verified benchmarks, and expansion roadmap
- [aie2-kernels/gemm_bf16/README.md](aie2-kernels/gemm_bf16/README.md) — Reproducible MLIR-AIE / IRON generator for BF16->FP32 GEMM overlays in `src/xclbins_aie2/`
- [aie2-kernels/q4nx_matvec/README.md](aie2-kernels/q4nx_matvec/README.md) — Reproducible MLIR-AIE / IRON generator for the dynamic 4-column 14-core Q4NX `L = 1` matvec overlay in `src/xclbins_aie2/`
- [flm-dev-kit/README.md](flm-dev-kit/README.md) — Upstream engine and AIE2P kernel developer kit

## License

VeloceNPU (including runtime sources, `flm-dev-kit/`, AIE2 kernel generators, and NPU kernel binaries) is licensed under the MIT License. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for the full MIT notice and third-party component licenses.
