# VeloceNPU

VeloceNPU is a C++20 local LLM, multimodal, and embeddings inference engine for AMD Ryzen AI NPUs, forked from [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM). It preserves upstream XDNA 2 (`aie2p`, 8-column) support while adding native XDNA 1 (`aie2`, 4 compute columns × 4 rows) hardware detection, catalog filtering, and a shared 16-core BF16->FP32 GEMM prefill + 4-column 14-core Q4NX hybrid CPU/NPU `L = 1` decode runtime covering **21 models** across five engine families (`LFM3` including `VL`/`Audio`/`Omni`, `LFM2/LFM2.5`, `Llama 3 / DeepSeek-R1-Llama`, `Qwen 3 / DeepSeek-R1-Qwen3`, and `EmbeddingGemma`).

## Platform Support

| Platform | Silicon | Status |
| --- | --- | --- |
| `aie2` | AMD XDNA 1 (Phoenix / Hawk Point, PCI ID `0x1502`, 4 compute columns) | Supported for 21 models across `lfm3` (text, `lfm3-vl:2b`, `lfm3-audio:2b`, `lfm3-omni:2b`), `lfm2`, `llama3`, `qwen3`, and `embed-gemma` engines (16-core AIE2 NPU BF16 GEMM prefill + 4-column 14-core Q4NX hybrid CPU/NPU `L = 1` decode via XRT + zero-copy `mmap` embeddings + multi-slot & content-hashed media prefix caching + co-loaded chat and embeddings) |
| `aie2p` | AMD XDNA 2 (Strix / Strix Halo / Krackan Point, 8 columns) | Upstream FastFlowLM catalog and bitstreams preserved |
| `dev04` | Next-generation AMD XDNA | Upstream FastFlowLM support preserved |

See [docs/aie2-architecture.md](docs/aie2-architecture.md) for hardware architecture, overlay design, multimodal encoder pipelines, measured benchmarks, and remaining boundaries.

## Quick Start (Linux XRT — AIE2 & AIE2P)

### Prerequisites

- Linux kernel with `amdxdna` driver (`accel0`) and XRT (`libxrt_coreutil`)
- CMake >= 3.22, C++20 compiler (GCC >= 12 or Clang >= 15), Ninja, Boost, libcurl, libedit, OpenMP

### Build

Linux XRT builds automatically compile the in-tree AIE2-capable engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu`, `gemma_embedding` via `-DFLM_BUILD_LFM3=ON` and `-DFLM_BUILD_AIE2_ENGINES=ON` by default) and stage `model_list.json`, `model_info.json`, and `xclbins_aie2/` alongside `flm` so both build-tree (`./build-xrt/flm`) and installed (`./dist-xrt/bin/flm`) binaries work out of the box:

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
[Linux]  amdxdna version: 0.10
[Linux]  NPU platform: aie2
```

### Run & Serve

```bash
# List models supported on the detected NPU platform
./dist-xrt/bin/flm list

# Interactive CLI chat (pulls automatically if absent; multimodal models accept `/input <path>`)
./dist-xrt/bin/flm run lfm3:1.7b
./dist-xrt/bin/flm run lfm3-vl:2b
./dist-xrt/bin/flm run lfm3-omni:2b

# OpenAI-compatible HTTP server (chat, image_url/input_audio multimodal, standalone or co-loaded embeddings)
./dist-xrt/bin/flm serve llama3.2:1b --port 52625
./dist-xrt/bin/flm serve lfm3-omni:2b --port 52625
./dist-xrt/bin/flm serve -e embed-gemma:300m --port 52625
./dist-xrt/bin/flm serve qwen3:0.6b -e embed-gemma:300m --port 52625
```

First load of `lfm3-vl:2b`, `lfm3-audio:2b`, or `lfm3-omni:2b` atomically converts the pulled HuggingFace `model.safetensors` into a local `model.q4nx` cache inside the model directory (no Python or PyTorch runtime required). Multimodal models support image and/or audio understanding with text output.

## Environment Variables

| Variable | Values / Default | Purpose |
| --- | --- | --- |
| `VELOCE_PLATFORM` / `FLM_FORCE_PLATFORM` | `aie2`, `aie2p`, `dev04` | Override detected NPU platform |
| `FLM_MODEL_PATH` | default `~/.config/flm/models` | Directory for downloaded model weights |
| `FLM_XCLBIN_PATH` | asset root path | Override directory containing `xclbins/` and `xclbins_aie2/` |
| `FLM_AIE2_PREFILL` | `aie2` (default) / `host` | Select GEMM backend for AIE2 engines (`lfm2`, `llama3`, `qwen3`, `embed-gemma`) |
| `FLM_AIE2_PREFILL_MIN` | default `96` (`32` for `embed-gemma`) | Minimum chunk length dispatched to 16-core AIE2 NPU GEMM (`lfm2`, `llama3`, `qwen3`, `embed-gemma`) |
| `FLM_AIE2_DECODE` | `hybrid` (default) / `npu` / `cpu` | Select single-token (`L = 1`) Q4NX decode backend on AIE2 LLM engines (`lfm3`, `lfm2`, `llama3`, `qwen3`) |
| `FLM_AIE2_DECODE_MIN_MB` | default `14.0` | Minimum projection weight size (MiB) dispatched to hybrid CPU+NPU `L = 1` decode |
| `FLM_AIE2_DECODE_NPU_RATIO` | default `0.42` (`0.0..1.0`) | Fraction of output rows assigned to the 4-column AIE2 Q4NX matvec overlay in `hybrid` decode mode |
| `FLM_AIE2_DECODE_VERIFY` | `0` / `1` | Compare every AIE2 Q4NX `L = 1` decode projection against the AVX-512 CPU reference |
| `FLM_AIE2_DECODE_PROFILE` | `0` / `1` | Print AIE2 Q4NX `L = 1` dispatch counts, wait latency, and effective NPU bandwidth |
| `FLM_AIE2_VERIFY` | `0` / `1` | Compare every AIE2 NPU projection against FP32 CPU reference (`lfm2`, `llama3`, `qwen3`, `embed-gemma`) |
| `FLM_AIE2_PROFILE` | `0` / `1` | Print AIE2 NPU dispatch counts, wall/wait/prep latency, and effective GFLOP/s (`lfm2`, `llama3`, `qwen3`, `embed-gemma`) |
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

- Runtime orchestration, CLI, REST server, and `flm-dev-kit/` sources: [LICENSE_RUNTIME.txt](LICENSE_RUNTIME.txt) (MIT)
- Prebuilt NPU binaries and kernel packages: [LICENSE_BINARY.txt](LICENSE_BINARY.txt)
- Third-party notices: [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)
