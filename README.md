<p align="center">
  <img src="docs/images/hero-banner-zero.png" alt="Zero" width="100%">
</p>

<p align="center">
  <strong>A bare-metal kernel that boots an LLM. No OS. No runtime. No GPU.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/lang-Rust-orange?style=flat-square&logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/x86__64-brightgreen?style=flat-square" alt="x86_64">
  <img src="https://img.shields.io/badge/aarch64-brightgreen?style=flat-square" alt="aarch64">
  <img src="https://img.shields.io/badge/194.5_tok%2Fs-EPYC_9354P-blueviolet?style=flat-square" alt="194.5 tok/s">
</p>

---

**Zero** is a from-scratch operating system kernel written in Rust that runs LLM inference directly in Ring-0 on bare metal. The kernel can load a model at boot without a host OS or GPU.

Built by [Silicate](https://silicate.tech).

**[Zero development log](docs/devlog/README.md)** · 15 December 2026

[Why did Qwen3-1.7B reach 19.90 tokens/s on one test and 8.58 on another?](docs/devlog/2026-12-15-qwen3.md)
Six runs on an M4 in QEMU/HVF with 286 MiB of guest RAM and a paged SilicatePack model. Includes prompts, answers and measurements from an experimental build.

## Why

Every LLM deployment today sits on a stack of abstractions: Linux kernel, drivers, container runtime, Python, PyTorch, CUDA. Each layer adds latency, attack surface, and operational overhead.

Zero runs inference in the kernel. You can bundle model weights with the kernel and drivers when building a boot image, or supply them separately to QEMU.

**194.5 tok/s** on a single AMD EPYC 9354P (CPU-only, no GPU), **+27%** faster than llama.cpp on the same hardware.

## Quick Start

Zero's native model format is [SilicatePack `.smodel`](docs/SILICATEPACK.md). The [v0.1.0 source release](https://github.com/silicatetech/zero/releases/tag/v0.1.0) contains no model weights. Its QEMU targets allocate **8 GiB** of guest RAM. Pass the path to a compatible native package with `MODEL_PATH`. Omitting it selects a legacy GGUF path in the Makefile.

The [286 MiB experiment](docs/devlog/2026-12-15-qwen3.md) uses a separate development build with paged model storage. You can [check its numbers](docs/devlog/2026-12-15-qwen3.md#check-the-numbers) with Python alone.

Run these commands from the repository root. They select the compiler tested in [CI](.github/workflows/ci.yml) for this shell and leave the machine's default Rust toolchain unchanged.

### x86_64

The default v0.1.0 `make kernel` build fails on missing feature-gated x86 modules, which also affects `make image` and `make run`. To compile the x86 server profile used in CI, run the following from the repository root. This checks compilation only. The profile includes server-specific network settings.

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-04-21
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --component rust-src,llvm-tools-preview --target x86_64-unknown-none
make kernel-cherry
```

### aarch64 (Apple Silicon / ARM)

Install QEMU first (`brew install qemu` on macOS). Check the tensor types in your package. The v0.1.0 ARM NEON path cannot handle the F16 projections in the Qwen3-1.7B Q4_K_M variant we tested. See the [compatibility check](docs/devlog/2026-12-15-qwen3.md#release-compatibility).

```bash
export RUSTUP_TOOLCHAIN=nightly-2026-04-21
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --component rust-src,llvm-tools-preview --target aarch64-unknown-none
cargo install cargo-binutils --version 0.4.0 --locked
make build-aarch64
# Choose one and replace the example path with your native package
make run-aarch64 MODEL_PATH=/path/to/model.smodel      # Apple HVF
make run-aarch64-tcg MODEL_PATH=/path/to/model.smodel  # QEMU TCG
```

### Tests

```bash
cargo test --workspace --release
# 741 passed, 0 failed, 3 ignored
```

> The kernel boots in **release** mode only. Debug builds collide with bootloader identity-mapping.

## What You Can Build

**Air-Gapped and Classified Environments.** A single bootable image with no network dependencies and no OS supply chain to audit. Boot from USB or `dd` to NVMe, inference starts in seconds. Fits DoD IL5/IL6, NATO, and any environment where data cannot leave the machine.

**Sovereign AI Inference.** On-premise inference where data stays in-country. No Linux kernel, no container runtime, no undisclosed telemetry. The entire software stack is one auditable binary.

**Telecom Edge (5G MEC).** Sub-millisecond OS overhead for latency-sensitive inference at base stations. No kernel scheduler jitter, no context switching. Boots in milliseconds.

**Cost-Effective CPU Inference.** Run LLMs on commodity server CPUs without $40k GPU cards. At batch size 1, CPU inference approaches GPU cost parity. One EPYC server replaces a GPU rack for single-user workloads.

**Real-Time Speech and Translation.** Small models (0.6B to 3B) for ASR, live captioning, and simultaneous translation. Bare-metal eliminates the scheduling overhead that kills real-time audio pipelines.

Model weights are supplied at build or boot time. The kernel runs inference without Docker, Python or CUDA.

## Performance

Bare-metal Ring-0 inference of Qwen3-1.7B (`.smodel` v2, row-interleaved Q4_0 / Q8_0):

| Metric | Value | Notes |
|---|---|---|
| **Throughput** | **194.5 tok/s** | EPYC 9354P (32C/64T, DDR5-4800), AVX-512, CPU-only |
| vs. llama.cpp | **+27.3%** | 152.8 tok/s on the same host |
| Memory BW ceiling | ~251 tok/s | 77.5% of theoretical max |

The path to this number: fused Q/K/V dispatch, row-pairing kernels, `.smodel`-v2 4-row interleave (8 independent FMA chains), per-core epoch isolation. Details in [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

## Memory Efficiency

Zero's bare-metal design eliminates the memory overhead of a traditional OS stack. The RAM required to run a model corresponds directly to the model size plus a minimal kernel footprint.

A conventional deployment — Linux + llama.cpp — adds significant overhead on top of the model weights:

| Component | Typical Overhead |
|---|---|
| Linux kernel + userspace | ~200–500 MB |
| KV cache | Scales with context length (often GBs) |
| Scratch / compute buffers | ~100–500 MB depending on model |
| Runtime libraries (glibc, libstdc++, etc.) | ~50–100 MB |

In Zero, there is no OS kernel to feed, no userspace to maintain, no runtime libraries to load. The kernel *is* the inference engine. Memory allocation is a single arena carved at boot — no `malloc`, no fragmentation, no page-fault overhead. The KV cache and compute buffers are statically sized and mapped directly into the kernel's address space.

**Result:** a 1.7B Q4_0 model that requires ~2.5 GB total RAM under Linux + llama.cpp runs in under 1.5 GB on Zero. The gap widens with larger context windows and bigger models.

## Boot Sequence

```
Stage 0    Kernel online
Stage 1    GDT/IDT (x86) | VBAR_EL1 (ARM)
Stage 2    Exception vectors
Stage 3    DTB parse (ARM) | Bootloader info (x86)
Stage 4    Serial UART
Stage 5    MMU page tables
Stage 6    MMU enabled -- virtual addressing active
Stage 7    .smodel mapped to high-half virtual
Stage 8    GICv2 interrupt controller (ARM)
Stage 9    Timer + cooperative executor
Stage 10   Arena memory infrastructure (64 MiB)
Stage 11   Boot-LLM forward-pass --> TOKEN ID: 25
```

The Boot-LLM loads a **1.7B parameter Qwen3** model directly from kernel initialization. No userspace, no OS layers. A deterministic 28-layer transformer forward-pass runs in Ring-0 and produces **Token-ID 25** as the canonical cross-platform anchor. Both x86_64 and aarch64 produce the same result, bit-exact.

## Architecture

<p align="center">
  <img src="docs/images/architecture-stack.png" alt="Architecture" width="700">
</p>

Zero is a **Unikernel**: all components share a single Ring-0 address space. No user-space / kernel-space split. No context switches. No syscall overhead. Safety is enforced by the **Ring-0 Validator** and the **Quarks type system**, not hardware boundaries.

| | Classical OS | Zero |
|---|---|---|
| **Core primitive** | Process + Thread | Agent (typed, with identity and capabilities) |
| **IPC** | Syscalls, pipes | Intent calls via S-Expressions (zero-copy) |
| **Isolation** | Hardware page tables | Compile-time Validator + type system |
| **Safety** | Contain after misbehavior | Reject before execution |
| **Runtime** | User-space / Kernel-space | Single Ring-0 Unikernel |
| **AI** | Bolted-on layer | Native Boot-LLM, agent-first |
| **Platform** | Single architecture | x86_64 + aarch64, same Token-ID |

> Full architecture document: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## Quarks

Zero ships with its own programming language designed for agent workloads: static typing, intent-first semantics, deterministic validation.

<p align="center">
  <img src="docs/images/compiler-pipeline.png" alt="Compiler Pipeline" width="700">
</p>

```rust
// Quarks
fn main() -> i64 {
    let x = 10;
    let y = 20;
    if x + y > 25 {
        return x * y;
    } else {
        return 0;
    }
}
```

**Lexer > Parser > Type Checker > Codegen > S-Expression IR > Ring-0 Validator.** The LSP server provides real-time diagnostics. VS Code extension included ([`tools/vscode-quarks/`](tools/vscode-quarks/)).

## Networking

A polling, zero-allocation L2-L4 stack boots with the kernel. Drivers for Intel 8254x (e1000), 700-series (i40e/X710), and 800-series (ice/E810) NICs. TCP shell on `:2222`, UDP shell on `:9999`.

See [`docs/net/network-stack.md`](docs/net/network-stack.md) and the [E810 driver deep-dive](docs/net/ice-e810-driver.md).

## Project Structure

```
.
├── kernel/                    # no_std bare-metal kernel (x86_64 + aarch64)
│   └── src/
│       ├── main.rs            # kernel entry point
│       ├── arch/              # x86_64 (GDT, IDT) + aarch64 (VBAR, GICv2)
│       ├── memory.rs          # cross-platform arena allocator
│       ├── net/               # L2-L4 stack + NIC drivers
│       ├── inference.rs       # Boot-LLM orchestration
│       ├── inference_avx512.rs # AVX-512 kernels
│       └── inference_neon.rs  # NEON kernels
│
├── crates/
│   ├── quarks-frontend/       # lexer, parser, type checker, codegen
│   ├── quarks-validator/      # Ring-0 IR validator (270 tests)
│   ├── quarks-codegen/        # native code generation
│   ├── quarks-interpreter/    # S-Expression interpreter
│   ├── quarks-arena/          # memory arena allocator
│   ├── quarks-lsp/            # Language Server Protocol
│   ├── zero-llm-inference/    # reference inference engine (GQA, MLA, MoE)
│   ├── zero-gguf-parser/      # GGUF model format parser
│   ├── zero-hal/              # Hardware Abstraction Layer
│   ├── zero-nvme/             # NVMe driver
│   └── kernel-tests/          # host-buildable kernel test harness
│
├── tools/
│   ├── silicatepack.py        # .smodel packer (SafeTensors/GGUF → native format)
│   └── vscode-quarks/         # VS Code extension
│
├── boot/                      # disk-image builder
├── docs/                      # architecture, ADRs, performance
└── Makefile                   # build orchestration
```

## Documentation

| Document | Description |
|---|---|
| [Development log](docs/devlog/README.md) | Experiments, measured limits and ways to contribute |
| [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) | V3.4 architecture vision and full roadmap |
| [`codebase-guide.md`](docs/codebase-guide.md) | New-contributor map |
| [`PERFORMANCE.md`](docs/PERFORMANCE.md) | Inference performance baseline |
| [`SILICATEPACK.md`](docs/SILICATEPACK.md) | `.smodel` native model format |
| [`silicatepack-guide.md`](docs/silicatepack-guide.md) | Model packing guide (quantization, interleaving) |
| [`net/network-stack.md`](docs/net/network-stack.md) | L2-L4 network stack |
| [`net/ice-e810-driver.md`](docs/net/ice-e810-driver.md) | Intel E810 NIC driver deep-dive |

## Roadmap

| Phase | Milestone | Status |
|---|---|---|
| 1 | Language + Validation (Quarks frontend, Ring-0 validator, LSP) | Done |
| 2 | Boot-LLM + Cross-Platform Determinism (Token-ID 25, x86_64 + aarch64) | Done |
| 3 | Multi-Architecture Inference (GQA, MLA, MoE, AVX-512/NEON) | Done |
| 4 | Native Model Format (`.smodel` v2, row-interleaved quantization) | Done |
| 5 | Streaming Inference + Session Continuity | Next |
| 6 | Speculative Decoding (multi-token batch generation) | Planned |
| 7 | GPU Inference Offload (CUDA / ROCm via hardware capability service) | Planned |
| 8 | Multi-Model Concurrent Inference | Planned |
| 9 | NUMA-Aware Weight Placement (per-CCD L3 pinning, NPS4) | Planned |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Every contributor signs the project's [CLA](CLA.md) before their first PR can be merged.

## License

Zero is dual-licensed:

- **Community:** [AGPL-3.0-or-later](LICENSE)
- **Commercial:** separate license for organizations that cannot comply with the AGPL

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for details on the dual-licensing model.

---

<p align="center">
  <a href="https://silicate.tech">Website</a> · <a href="https://x.com/silicate_tech">X / Twitter</a>
</p>
