# Zero development log

How far can we push local language models on hardware people already own?
We are building Zero, a Rust kernel that runs inference on the CPU. The project began as [AgentOS](https://github.com/tomstuhl/agentos).

Our current target is **20 tokens per second on open-ended answers** from Qwen3-1.7B with a small memory budget. The longer-term question is whether a useful 70B model can run on a 16 GB DDR4 computer with an SSD and no GPU. We have no 70B result yet.

## Experiments

| Date | Question | Evidence |
|---|---|---|
| 15 Dec 2026 | [Why did the same model reach 19.90 and 8.58 tokens/s?](2026-12-15-qwen3.md) | Apple M4, QEMU/HVF, 286 MiB guest. [Six runs](2026-12-15-qwen3.json) |
| 3 Jun 2026 | [How did Zero compare with llama.cpp on a server CPU?](../benchmarks/qwen3-1-7b-zero-vs-linux-cpu-2026-06-03.md) | Physical AMD EPYC server, 32 generated tokens in the Zero run |
| 17 May 2026 | [Could AgentOS generate tokens on a physical server?](https://github.com/tomstuhl/agentos/blob/4869655b4605554dea5ff3af6d321146368974fc/BENCHMARKS.md) | First reported EPYC run, CPU only |

The server runs and the memory-constrained guest use different hardware, builds and workloads. Comparing their rates directly would obscure those differences.

## Contribute a test

We are looking for short prompts that expose a plausible but wrong answer. [Suggest a prompt on GitHub](https://github.com/silicatetech/zero/issues/new?title=Devlog%20prompt%20suggestion) with the exact wording, the fact a correct answer must include and one mistake to watch for. English and German are both welcome. Please use public examples and leave out personal or confidential information.

For a measurement report, include the commit or build hash, model and quantization, CPU, memory, storage, and whether you used a VM. Share the prompt, output, token count, time to first token and decode time separately. A failed run is useful too.

[Zero repository](../../README.md) · [Contributing](../../CONTRIBUTING.md) · [Report a security issue privately](../../SECURITY.md)
