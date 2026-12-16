# QCC-Transformer

[![CI](https://github.com/Marchematics/qcc-transformer/actions/workflows/ci.yml/badge.svg)](https://github.com/Marchematics/qcc-transformer/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](pyproject.toml)
[![MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Bound the GPU memory a language model needs to remember its prompt.**

QCC selects the keys and values that matter for generation. It can keep the
original entries, pack them into quantized pages, or retrieve pages from a
host archive when a new question arrives. All three paths use pretrained
weights without retraining.

[Quickstart](#quickstart) · [Benchmark guide](benchmarks/README.md) · [Results](results/) · [Contributing](CONTRIBUTING.md) · [Citation](CITATION.cff)

## Performance at a glance

**December 16, 2026** · Each row links to its measurement. The long-document
runs use an RTX 6000D. The LongBench and kernel runs use an RTX 4090.

| Workload | QCC result | Comparison |
|---|---|---|
| [512K paired decode](results/b1_real_1m_full_control.json) | **15.55 ms/token** vs 85.65 | **5.51×** faster steady decode; 21.2 MiB GPU prompt KV + 11.38 GiB host KV |
| [2M document](results/p02_o1_32mib_matrix.json) | **31.62 MiB** GPU prompt KV, **15.51 ms/token** | **3,627×** smaller than the 112 GiB dense KV footprint; 45.5 GiB host KV |
| [LongBench · Qwen2.5-7B](results/p1_lb1800_qwen7b.json) | **99.40%** of Full at **81.8×** compression | 512 slots; 1,620 test examples |
| [LongBench · Llama-3.1-8B](results/p1_lb1800_llama8b.json) | **97.16%** of Full at **524.6×** compression | 64 slots; 1,620 test examples |
| [32K attention · batch 8](results/p1_hw_efficiency_correctness.json) | **0.499 ms** vs 16.54 across 28 layers | **33.14×** kernel speedup; estimated KV reads **624.2×** lower |
| [Batched decoding](results/qcc_gap2.json) | **792 tokens/s** during decode | 16 × 57,344-token prompts, 512 output tokens; **18.64 tokens/s** including prefill |
| [32-turn document reuse](results/c3_multiturn_32_32k.json) | **15.11 s** per session including ingestion | **10.05×** vs extrapolating Full's first-turn cost across 32 turns |
| [Serving simulation](results/p03_serving_native_verify.json) | **6.26×** timely requests/s (95% CI 5.31–7.38) | Llama-3.1-8B summarization, 46 MiB pool, vs Delayed-8 with 8-bit keys and 4-bit values |

LongBench retention divides the nine-task macro score by the Full BF16 score.
Compression compares mean dense prompt bytes with mean retained prompt bytes
over all requests. Requests that finish in the first eight tokens release their
cache. The [benchmark guide](benchmarks/README.md) also reports compression
for requests that continue. GPU prompt KV excludes weights, workspace and
generated tokens.

## Quickstart

Install from source on a worker with PyTorch. The Hugging Face example
takes an existing Llama-style model and its tokenized prompt.

```bash
git clone https://github.com/Marchematics/qcc-transformer.git
cd qcc-transformer
python -m pip install -e '.[hf]'
```

```python
import torch
from qcc_transformer import RetentionConfig, compile_bounded_cache

@torch.inference_mode()
def prefill(model, input_ids):
    model.eval()
    policy = RetentionConfig(budget=4096, lex_cap=0)
    cache, logits = compile_bounded_cache(model, input_ids, policy)
    return cache, logits[:, -1:].argmax(dim=-1)
```

This path runs full prefill and retains up to 4,096 prompt slots per head.
Use the original prompt length for subsequent position IDs. See the
[batched examples](tests/test_retention.py) for masking and position handling.

| If you need… | Start here |
|---|---|
| Exact retained entries after prefill | [Cache compiler](qcc_transformer/retention.py) |
| Quantized pages and GPU attention | [Unified engine](benchmarks/qcc_unified.py) · [Triton kernels](benchmarks/triton_coreset_attn.py) |
| Multiple questions over one long document | [Archive engine](benchmarks/qcc_o1_unified_engine.py) |
| vLLM integration | [Plugin](qcc_transformer/vllm_stock.py) · [Backend](qcc_transformer/vllm_backend.py) |

## Quality at a fixed slot budget

At 256 slots with 8-bit keys and 4-bit values, QCC uses the first eight
output tokens to select evidence. SnapKV selects at the prompt boundary.
The table uses the [same scoring functions](benchmarks/bench_quality_nll.py)
for both methods. Scores are points, averaged across tasks.

| Model | Test examples | SnapKV | QCC | Difference |
|---|---:|---:|---:|---:|
| [Llama-3.2-1B](results/p1_zerotune_llama1b.json) | 270 | 25.38 | **29.04** | +3.66 |
| [Qwen2.5-7B](results/p1_lb1800_qwen7b.json) | 1,620 | 44.81 | **47.79** | +2.98 |
| [Llama-3.1-8B](results/p1_lb1800_llama8b.json) | 1,620 | 44.62 | **47.24** | +2.62 |
| [DeepSeek-R1 Llama-8B](results/p1_zerotune_deepseek_r1_llama8b.json) | 180 | 18.39 | **18.44** | +0.05 |
| [QwQ-32B](results/p1_qwq32b_lb450.json) | 180 | 6.74 | **6.90** | +0.16 |
| [Qwen2.5-7B · Chinese VCSum](results/p1_zerotune_chinese_vcsum_7b.json) | 100 | 14.91 | **16.62** | +1.71 |

The [13-way comparison](results/p01_arms_qwen7b_k8v4.json) tests adaptive
selection on 405 Qwen2.5-7B examples. QCC chooses 64 or 256 slots and scores
**46.79** against Full's 47.68. Paired differences: **+3.55** vs SnapKV
(95% CI 1.96–5.21), **+2.14** vs DeferKV (0.96–3.34), and **+0.22** vs
Delayed-8 (−0.10–0.56).

## What stays constant as documents grow?

[Qwen2.5-7B-Instruct-1M](results/p02_o1_32mib_matrix.json) indexes a document
once, then retrieves pages for each question. The GPU working set stays fixed
while host storage grows. At 2M, ingestion takes 501.8 s and subsequent queries
average 80.32 ms to first token. Peak GPU allocation is 19,433.5 MiB.

| Tokens | Max GPU KV | Host KV | ms/token | Single fact | Multi-fact items | Two-hop |
|---|---:|---:|---:|---:|---:|---:|
| 128K | 31.62 MiB | 2.84 GiB | 16.352 | 50/50 | 87/90 | 17/25 |
| 256K | 31.62 MiB | 5.69 GiB | 15.504 | 49/50 | 77/90 | 14/25 |
| 512K | 31.62 MiB | 11.38 GiB | 15.532 | 32/50 | 74/90 | 17/25 |
| 1M | 31.62 MiB | 22.75 GiB | 15.506 | 49/50 | 59/90 | 19/25 |
| 2M | 31.62 MiB | 45.50 GiB | 15.506 | 49/50 | 70/90 | 18/25 |

The benchmark inserts facts into book text and asks 130 questions per length.
Each multi-fact query has three scored items. At 2M, QCC also answers 8/10
compound questions and 6/15 semantic paraphrases. The separate 512K paired
run above measures both engines on the same input.

## Reliability and energy

The [page-pool audit](results/p1_hw_efficiency_correctness.json) recorded
**zero leaked pages** after 200 reuse cycles, pool exhaustion recovery and
ragged batching. Maximum mean absolute error against FP32 was **0.000113**
during reuse. At batch 8, the hardware model estimates **158 vs 442 J per
1,000 tokens** using sampled power and a fixed non-attention cost.

[Historical measurements](docs/EVIDENCE.md) · [Exact-KV technical report](docs/REPORT.md) · [MIT license](LICENSE)
