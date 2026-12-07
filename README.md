# VeloceNPU

VeloceNPU is a C++20 local LLM inference engine for AMD Ryzen AI NPUs, forked from [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM). It preserves upstream XDNA 2 (`aie2p`, 8-column) support while adding native XDNA 1 (`aie2`, 4 compute columns × 4 rows) hardware detection, catalog filtering, and a shared 16-core BF16->FP32 GEMM prefill + fused AVX-512 Q4NX decode runtime covering **17 models** across four engine families (`LFM3`, `LFM2/LFM2.5`, `Llama 3 / DeepSeek-R1-Llama`, and `Qwen 3 / DeepSeek-R1-Qwen3`).

## Platform Support

| Platform | Silicon | Status |
| --- | --- | --- |
| `aie2` | AMD XDNA 1 (Phoenix / Hawk Point, PCI ID `0x1502`, 4 compute columns) | Supported for 17 models across `lfm3`, `lfm2`, `llama3`, and `qwen3` engines (16-core AIE2 NPU prefill via XRT + fused AVX-512 host decode + multi-slot prefix caching) |
| `aie2p` | AMD XDNA 2 (Strix / Strix Halo / Krackan Point, 8 columns) | Upstream FastFlowLM catalog and bitstreams preserved |
| `dev04` | Next-generation AMD XDNA | Upstream FastFlowLM support preserved |

See [docs/aie2-architecture.md](docs/aie2-architecture.md) for hardware architecture, overlay design, measured benchmarks, and the roadmap for multimodal LFM3-2B encoders and additional AIE2 models.

## Quick Start (Linux XRT — AIE2 & AIE2P)

### Prerequisites

- Linux kernel with `amdxdna` driver (`accel0`) and XRT (`libxrt_coreutil`)
- CMake >= 3.22, C++20 compiler (GCC >= 12 or Clang >= 15), Ninja, Boost, libcurl, libedit, OpenMP

### Build

Linux XRT builds automatically compile the in-tree AIE2-capable engines (`lfm3_npu`, `lfm2_npu`, `llama_npu`, `qwen3_npu` via `-DFLM_BUILD_LFM3=ON` and `-DFLM_BUILD_AIE2_ENGINES=ON` by default) and install the verified AIE2 overlays from `src/xclbins_aie2/`:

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

# Interactive CLI chat (pulls automatically if absent; also supports lfm2:1.2b, llama3.2:1b, qwen3:0.6b, ...)
./dist-xrt/bin/flm run lfm3:1.7b
./dist-xrt/bin/flm run qwen3:0.6b

# OpenAI-compatible HTTP server (with multi-slot prefix caching on AIE2)
./dist-xrt/bin/flm serve llama3.2:1b --port 52625
```

## Environment Variables

| Variable | Values / Default | Purpose |
| --- | --- | --- |
| `VELOCE_PLATFORM` / `FLM_FORCE_PLATFORM` | `aie2`, `aie2p`, `dev04` | Override detected NPU platform |
| `FLM_MODEL_PATH` | default `~/.config/flm/models` | Directory for downloaded model weights |
| `FLM_XCLBIN_PATH` | asset root path | Override directory containing `xclbins/` and `xclbins_aie2/` |
| `FLM_AIE2_PREFILL` | `aie2` (default) / `host` | Select prefill backend for AIE2 engines (`lfm2`, `llama3`, `qwen3`) |
| `FLM_AIE2_PREFILL_MIN` | default `96` | Minimum prompt chunk length dispatched to 16-core AIE2 NPU prefill (`lfm2`, `llama3`, `qwen3`) |
| `FLM_AIE2_VERIFY` | `0` / `1` | Compare every AIE2 NPU prefill projection against FP32 CPU reference (`lfm2`, `llama3`, `qwen3`) |
| `FLM_AIE2_PROFILE` | `0` / `1` | Print AIE2 NPU dispatch counts, wall/wait/prep latency, and effective GFLOP/s (`lfm2`, `llama3`, `qwen3`) |
| `LFM3_PREFILL` | `aie2` (on `aie2`), `mm+attn+swa` (on `aie2p`), `host` | Select LFM3 prefill backend |
| `LFM3_PREFILL_MIN` | default `96` on `aie2`, `128` on `aie2p` | Minimum prompt chunk length dispatched to NPU prefill |
| `LFM3_DECODE` | `host` (on `aie2`), `conv`, `full` (on `aie2p`) | Select LFM3 decode backend |
| `LFM3_VERIFY` | `0` / `1` | Compare every AIE2 NPU linear projection against CPU FP32 reference |
| `LFM3_PROFILE` | `0` / `1` | Print AIE2 NPU dispatch counts, wall/wait/prep latency, and effective GFLOP/s |
| `FLM_PREFILL_THREADS` | positive integer | Override OpenMP thread count for host CPU stages |

## Architecture & Development

- [docs/aie2-architecture.md](docs/aie2-architecture.md) — AIE2 16-core GEMM design, hardware constraints, verified benchmarks, and expansion roadmap
- [aie2-kernels/gemm_bf16/README.md](aie2-kernels/gemm_bf16/README.md) — Reproducible MLIR-AIE / IRON overlay generator for `src/xclbins_aie2/`
- [flm-dev-kit/README.md](flm-dev-kit/README.md) — Upstream engine and AIE2P kernel developer kit

## License

- Runtime orchestration, CLI, REST server, and `flm-dev-kit/` sources: [LICENSE_RUNTIME.txt](LICENSE_RUNTIME.txt) (MIT)
- Prebuilt NPU binaries and kernel packages: [LICENSE_BINARY.txt](LICENSE_BINARY.txt)
- Third-party notices: [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)
