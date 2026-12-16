<h1 align="center">
  <img src="docs/assets/qcc.svg" alt="QCC-Transformer" width="290">
</h1>

<p align="center"><strong>Training-free KV cache compression for long-context inference.</strong></p>

<p align="center">
  <a href="https://github.com/Marchematics/qcc-transformer/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Marchematics/qcc-transformer/actions/workflows/ci.yml/badge.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="qcc_transformer/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&amp;logoColor=white"></a>
  <a href="benchmarks/triton_coreset_attn.py"><img alt="Triton CUDA kernels" src="https://img.shields.io/badge/Triton-CUDA-518500?logo=nvidia&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-7254d6"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="benchmarks/README.md">Benchmarks</a> ·
  <a href="results/">Results</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="#citation">Citation</a>
</p>

QCC keeps the prompt keys and values a model needs for its next answer.
It selects evidence per attention head, packs it into GPU pages and can recall
other pages from host memory when the question changes. It works with
pretrained models from 0.5B to 32B across Qwen, QwQ, Llama and Phi.

## <img src="docs/assets/chart.svg" width="22" alt=""/> Performance highlights

[**Comparison table (PDF)**](docs/sota_comparison.pdf) · [**LongBench plot (PDF)**](docs/assets/longbench.pdf) · [Table source](docs/sota_comparison.tex) · [Plot source](docs/assets/longbench.tex) · [Benchmark protocols](benchmarks/README.md) · [Result files](results/)

![LongBench retention against prompt compression for Qwen-7B and Llama-8B](docs/assets/longbench.png)

### Shared evaluations

| Dimension | Reference | Baseline | QCC |
|---|---|---|---|
| LongBench | [SnapKV](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html) (NeurIPS 2024) | 92.73% of Full at 91.5×, worst task 78.41% | **98.89% at 163.2×, worst task 91.28%**. Wins on 18/18 model–task pairs. |
| Quantization | [KIVI](https://proceedings.mlr.press/v235/liu24bz.html) (ICML 2024) | INT4 control: 99.92% at 1.5× | **99.40% at 81.8× with 512 slots.** |
| Adaptive selection | [LAQ++](https://aclanthology.org/2025.emnlp-main.1732/) (EMNLP 2025), [DeferKV](https://arxiv.org/abs/2610.06286) (arXiv 2026) | 46.45 and 44.65 points. SnapKV: 43.24 at 189.9× | **46.79 at 263×**. At 1,139×, QCC scores 45.49 and retains 95.42% of Full. |
| 512K document | Full BF16 | 28 GiB KV, 85.65 ms/token, 0/10 facts | **21.2 MiB GPU KV plus 11.38 GiB host KV, 5.51× faster decode, 9/10 facts.** |
| 32K attention | Dense SDPA | 16.54 ms for 28 layers at batch 8 | **0.499 ms (33.14× faster), 624.2× fewer estimated KV bytes read.** |
| Serving simulation | Delayed-8 | 8B: 0.078 timely requests/s, 35.47 s p95 first token | **0.488 requests/s and 9.31 s**. Across 3B–8B: 3.74–6.26× timely throughput. |
| Live serving | [vLLM](https://doi.org/10.1145/3600006.3613165) (SOSP 2023) | Version 0.31.0: one 56K request, 57.6 follow-up tokens/s in chat | **16 concurrent 56K requests, 19.24× follow-up throughput and 7.41× timely goodput in separate workloads.** |

The first two rows use Qwen-7B on 1,620 tests. The adaptive study uses 405.
Methods are implementations in the [shared harness](benchmarks/bench_p01_arms_A_to_I.py).
Compression averages retained prompt bytes across all arrivals, including early exits.

### Results from separate studies

Each paper uses its own models, workloads and baselines. Ratios refer to the reference in each study.

| Dimension | Reference | Baseline | QCC |
|---|---|---|---|
| Quality | [Healing](https://arxiv.org/abs/2612.15818) and [Still](https://arxiv.org/abs/2606.07878) (arXiv 2026) | Healing: 96.9% at 47×. Still evaluates 8–200×. | **97.07% at 599× on Qwen-7B and 97.16% at 524.6× on Llama-8B.** |
| Prompt KV | [RocketKV](https://proceedings.mlr.press/v267/behnam25a.html) (ICML 2025), [SealKV](https://arxiv.org/abs/2612.02036) (arXiv 2026) | Up to 400× with pruning, 6.6× with 2-bit storage | **19,948× at 2M in a timing run that failed retrieval**. With no host KV: 6,138× on a single fact (1/1). |
| 2M retrieval | [PACE](https://arxiv.org/abs/2611.10240) (arXiv 2026) | Under 0.7 GB KV in agent sessions | **31.62 MiB GPU KV plus 45.5 GiB host KV on document queries: 49/50 single facts and 18/25 two-hop answers.** |
| Evidence reuse | [ProofKV](https://arxiv.org/abs/2612.14415) (Findings of EACL 2027, accepted) | 1.16–1.84× end-to-end speedup with index reuse | **9/12 reverse links at 2M**. Across 1M and 2M, Llama-8B passes 100/100 agent checks. |
| Page allocation | [GrowPage](https://arxiv.org/abs/2609.03494) (arXiv 2026) | Adds pages as reasoning demand grows | **Releasing pages for waiting readers raises timely throughput by 29% on 3B and 73% on 7B.** |
| Repeated queries | [BraidKV](https://arxiv.org/abs/2612.16196) (arXiv 2026) | 1.1–5.9× faster mean first token | **63.1 ms after 2M ingestion (8,028× vs rereading)**. At 32K, 10.05× over 32 turns vs extrapolated rereads. |
| Serving systems | [MosaicKV](https://arxiv.org/abs/2607.00760) and [Cascade](https://arxiv.org/abs/2608.06557) (arXiv 2026) | Up to 7.8× throughput and 10.4× goodput vs vLLM, respectively | **4.79× end-to-end speedup on eight-turn retrieval**. In steady chat, p95 first-token latency falls from 75.16 to 0.31 s. |

<details>
<summary>All performance highlights by workload</summary>

| Dimension | Best result | Workload and comparison |
|---|---|---|
| [Prompt compression](#prompt-memory) | **19,948×** at 2M · **9,974×** at 1M | 112 GiB dense KV → 5.75 MiB on GPU. This timing configuration failed retrieval. |
| [No host KV archive](#document-retrieval) | **6,138×** at 2M · **18.68 MiB** GPU KV | Question supplied before ingestion, single-fact probe (1/1). |
| [Compression with retrieval](#prompt-memory) | **4,688×** smaller KV payload · **20/20** correct | Llama-3.1-8B, 75K tokens, 64 positions per head, INT4. |
| [LongBench · 32B](#quality-controls) | **102.13%** of Full at **163.5×** | QwQ-32B, 27 examples. The larger 180-example run retained 88.29% at 77.7×. |
| [LongBench quality](#answer-quality) | **99.68%** of Full at **65.7×** · **97.07%** at **599×** | Llama-3.1-8B and Qwen2.5-7B respectively, nine tasks, 1,620 test examples each. |
| [Long-document retrieval](#document-retrieval) | **110/110** exact answers · **100/100** agent checks | Qwen and Llama, 128K–2M tokens. See the separate memory figures below. |
| [Repeat queries](#document-retrieval) | **8,028×** faster first token | 63.1 ms after indexing a 2M-token document vs processing it again. |
| [On-GPU decode at 1M](#decode-and-attention) | **17.82×** on 0.5B · **11.56×** on 7B | Batch 1, dense KV built by repeating a 32K prefix. |
| [Decode latency](#decode-and-attention) | **5.51×** faster at 512K | 85.65 → 15.55 ms/token on the same document, Qwen2.5-7B-1M. |
| [Batched throughput](#runtime-comparisons) | **5,556 tokens/s** on 1B · **4,773** on 8B-AWQ · **2,342** on 7B | CUDA Graph decode, batch 64. |
| [Attention](#decode-and-attention) | **33.14×** faster · **624.2×** fewer estimated KV bytes read | 28 layers, 32K tokens, batch 8, RTX 4090. |
| [Online serving](#online-serving) | **7.41×** more requests within deadline · **244×** lower p95 time to first token | Cold + warm traffic and steady chat respectively, vs stock vLLM 0.31.0. |
| [Multi-turn generation](#online-serving) | **19.24×** follow-up throughput · **4.79×** end-to-end speedup | 32 sessions, eight turns each, 15K tokens per document. |
| [Concurrency](#online-serving) | **16×** concurrent requests | 16 vs 1 at 56K tokens on one 24 GB RTX 4090. |

</details>

## <img src="docs/assets/terminal.svg" width="22" alt=""/> Quickstart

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

## <img src="docs/assets/layers.svg" width="22" alt=""/> How it works

A **slot** stores one token's key and value for one attention head in one
layer. QCC can vary the number of slots across requests and heads. A short
answer may finish before QCC needs to keep any prompt pages.

1. **Select evidence.** The exact-KV path runs chunked causal prefill, then ranks
   positions using attention from the end of the prompt. Lexical anchors protect
   matching names, identifiers and numbers. Selected entries keep their rotary
   positions. Standard softmax attention runs over them during generation.
2. **Adapt to the answer.** The adaptive path observes the first eight output
   tokens. It checks how closely a smaller cache reproduces the model's
   predictions, then chooses how much evidence to retain. The 7B comparison
   uses 64 or 256 slots per head on average.
3. **Pack pages.** The quantized path stores 8-bit keys and 4-bit values.
   A fused Triton kernel reads packed pages directly. The runtime reclaims
   pages as requests finish.
4. **Choose when to retrieve.** When the question arrives first, QCC
   selects blocks as it reads and uses no host KV archive. For reusable
   documents, it stores blocks on the host and fetches them on demand.
5. **Follow new references during generation.** A repair ticket may name
   a part but omit its supplier. When the model writes the part number,
   QCC looks up the purchase order and replaces a lower-ranked block.
   It remaps rotary positions, replays the answer prefix and resumes
   generation within the same GPU page limit.

![A generated part number leads QCC to replace an old ticket with the matching order](docs/assets/recall.svg)

[Editable PowerPoint figure](docs/assets/recall.pptx)

The [two-hop search](benchmarks/qcc_o1_unified_engine.py) recovered **9/12**
reverse-order links at 2M tokens, where the second record occurs earlier
in the document than the first.

For a prompt of length **L** and a retained limit of **B** slots per head,
each decode step reads at most **B** prompt positions. Prefill still processes
all **L** tokens. The prompt limit excludes generated tokens, model weights
and temporary workspace.

## <img src="docs/assets/chip.svg" width="22" alt=""/> Prompt memory

| Model and task | Prompt KV reduction | What the run measured |
|---|---:|---|
| Qwen2.5-7B · 2M / 1M | **19,947.6× / 9,973.8×** | 1.000× state growth: 5.75 MiB including page metadata, 256 positions per head on average. Decode changed from 16.887 to 16.883 ms/token (−0.02%) over 128K–2M. Retrieval failed at this setting. |
| [Llama-3.1-8B · 75K](artifacts/CQ_p6_b64_int4.json) | **4,688×** | 75,003 tokens ÷ 64 positions × 4 for INT4. Both [BF16](artifacts/P6_b64.json) and INT4 scored 20/20. This payload calculation excludes scales, indices and workspace. |
| [Qwen2.5-7B-1M · 2M](results/p02_o1_32mib_matrix.json) | **3,627×** | 31.62 MiB GPU prompt KV, 45.50 GiB host KV and 12 MiB host index. Single-fact retrieval: 49/50. |
| Llama-3.1-8B · native vLLM | **1,172×** | 64 positions, 8/8 LongBench retrieval answers correct. |
| Llama-3.1-8B · 7,969–130,957 tokens | **16.4×** longer input | 640 positions kept recall at 1.0 at both endpoints. |

## <img src="docs/assets/check.svg" width="22" alt=""/> Answer quality

**Retention** is the ratio of QCC's mean task score to the full-cache model's
score. For the 7B and 8B runs below, compression divides average dense prompt
bytes by average retained bytes across all requests. Requests that finish
within eight tokens release their cache. [Continuing requests](benchmarks/README.md)
have their own compression figures.

| Model | Retention | Additional result or setting | Test set |
|---|---:|---:|---|
| [Llama-3.1-8B](results/p1_lb1800_llama8b.json) | **99.68% at 65.7×** | 97.16% at 524.6× | 1,620 examples |
| [Llama-3.2-1B](artifacts/longbench-blend-9task.json) | **99.61%** | 4,096 attention slots + 512 anchors | 180 examples, 360 paired records |
| [Qwen2.5-7B](results/p1_lb1800_qwen7b.json) | **99.40% at 81.8×** | 97.07% at 599.0× | 1,620 examples |
| [QwQ-32B](results/p1_qwq32b_lb450.json) | **88.29% at 77.7×** | 6.90 vs SnapKV's 6.74 | 180 examples |

[Per-model details](#quality-controls) include both sample sizes, RULER,
PG19, equal-memory comparisons and ablations.

### Reasoning models at 128 slots

QCC improves the lowest task retention by **10.57 percentage points**
on DeepSeek-R1 and **8.90 points** on QwQ. Both runs use 180 test
examples. Each cell compares Delayed-8 → QCC as a percentage of Full.

| Model | Mean retention | Lowest task retention |
|---|---:|---:|
| [DeepSeek-R1 Llama-8B](results/p1_zerotune_deepseek_r1_llama8b.json) | 95.34% → **95.54%** | 48.54% → **59.11%** |
| [QwQ-32B](results/p1_qwq32b_lb450.json) | 77.49% → **82.37%** (+4.88 points) | 37.84% → **46.74%** |

### QCC vs SnapKV

**QCC scored higher in all 18 model–task comparisons** on Qwen-7B and
Llama-8B. Each model answered 180 questions per task. The largest gains
came on Qasper: **+9.24** and **+10.69** points respectively. The lowest
task retention rose from 78.41% to **91.28%** on Qwen and from 72.13%
to **90.92%** on Llama.

At 256 slots with 8-bit keys and 4-bit values, QCC uses the first eight
output tokens to select evidence. SnapKV selects at the prompt boundary.
The table uses the [same scoring functions](benchmarks/bench_quality_nll.py)
for both methods. Scores are points, averaged across tasks.

| Model | Method | Full score | Score | Retained | Worst task | Mean KV | Compression |
|---|---|---:|---:|---:|---:|---:|---:|
| [Qwen-7B](results/p1_lb1800_qwen7b.json) | SnapKV | 48.32 | 44.81 | 92.73% | 78.41% | 5.748 MiB | 91.5× |
| Qwen-7B | **QCC** | 48.32 | **47.79** | **98.89%** | **91.28%** | **3.221 MiB** | **163.2×** |
| [Llama-8B](results/p1_lb1800_llama8b.json) | SnapKV | 47.58 | 44.62 | 93.78% | 72.13% | 13.139 MiB | 80.3× |
| Llama-8B | **QCC** | 47.58 | **47.24** | **99.28%** | **90.92%** | **8.043 MiB** | **131.2×** |

On Qwen-7B, QCC closes **85% of the gap to Full** (3.51 → 0.53 points)
and uses **44% fewer retained prompt bytes** per arrival. Requests that
finish within the opening release their pages. Among continuing requests,
both methods average 5.75 MiB. The Llama-8B score increases by 2.62 points
and the Qwen-7B score by 2.98 points.

<details>
<summary>Additional 256-slot comparisons, including reasoning models</summary>

Generation stops at EOS or the task limit, capped at 128 tokens. Longer
reasoning traces can reach this cap before the final answer.

| Model | Test examples | SnapKV | QCC | Difference |
|---|---:|---:|---:|---:|
| [Llama-3.2-1B](results/p1_zerotune_llama1b.json) | 270 | 25.38 | **29.04** | +3.66 |
| [DeepSeek-R1 Llama-8B](results/p1_zerotune_deepseek_r1_llama8b.json) | 180 | 18.39 | **18.44** | +0.05 |
| [QwQ-32B](results/p1_qwq32b_lb450.json) | 180 | 6.74 | **6.90** | +0.16 |
| [Qwen2.5-7B · Chinese VCSum](results/p1_zerotune_chinese_vcsum_7b.json) | 100 | 14.91 | **16.62** | +1.71 |


</details>

### Adaptive selection at higher compression

The [13-way comparison](results/p01_arms_qwen7b_k8v4.json) tests adaptive
selection on 405 Qwen2.5-7B examples. QCC chooses 64 or 256 slots and scores
**46.79** against Full's 47.68. Paired differences: **+3.55** vs SnapKV
(95% CI 1.96–5.21), **+2.14** vs DeferKV (0.96–3.34), and **+0.22** vs
Delayed-8 (−0.10–0.56). Lowest task retention rose from 55.29% with
SnapKV to **90.37%** with adaptive selection (+35.08 percentage points).

A more aggressive policy reached **1,139.2×** all-request compression
at **95.42%** retention. It scored 45.49 vs 43.24 for SnapKV at 189.9×.
This comparison uses a 128-slot SnapKV baseline.

## <img src="docs/assets/search.svg" width="22" alt=""/> Document retrieval

### Question supplied before ingestion

At 2M tokens, [Route 1](results/p02_o1_32mib_matrix.json) used **0 GiB of
host KV**. It recovered one fact in one query at **18.68 MiB** of GPU
prompt KV (6,138× vs 112 GiB), and all three facts in a second query at
**30.54 MiB**. It missed both two-hop probes. Route 2 keeps a host archive
so the model can follow references discovered while writing.

### Repeated queries over an archive

**210/210 checks passed** across two workloads (pooled 95% Wilson interval:
98.2%–100%). The first measures exact retrieval. The second asks an agent
to use information from earlier turns.

| Dimension | Setting | Result |
|---|---|---|
| **128K–2M exact retrieval** | Native-1M `Qwen2.5-7B-1M`, `N=110` (`30/25/30/25`) | **`110/110 (100.0%)`**, 95% Wilson CI `[96.6%, 100.0%]` in **constant `75.9 MiB` GPU (`0 MiB` GPU idx; `756×` @ 1M, `1,511×` @ 2M)**; repeat TTFT **`59.2–63.1 ms` (`4,276×` @ 1M, `8,028×` @ 2M)** *(CPU cold: 22.8 / 45.5 GiB + 4 / 8 MiB idx)* |
| **1M / 2M stateful agent** | `Meta-Llama-3.1-8B`, 1× 24 GB RTX 4090, `N=50` each | **`100/100 (100.0%)`**, 95% Wilson CI `[96.3%, 100.0%]` in **`0.399 GiB` (1M) / `0.653 GiB` (2M)** GPU state; repeat TTFT `79.7–104.5 ms` (`2,061×–3,045×`) |

### Five document lengths, five question types

[Qwen2.5-7B-Instruct-1M](results/p02_o1_32mib_matrix.json) indexes a document
once, then retrieves pages for each question. The GPU working set stays at 31.62 MiB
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
compound questions and 6/15 semantic paraphrases.

## <img src="docs/assets/bolt.svg" width="22" alt=""/> Decode and attention

| Workload | QCC result | Comparison |
|---|---|---|
| [512K paired decode](results/b1_real_1m_full_control.json) | **15.55 ms/token** vs 85.65 | **5.51×** faster steady decode; 21.2 MiB GPU prompt KV + 11.38 GiB host KV |
| [32K attention · batch 8](results/p1_hw_efficiency_correctness.json) | **0.499 ms** vs 16.54 across 28 layers | **33.14×** kernel speedup; estimated KV reads **624.2×** lower |
| [Batched decoding](results/qcc_gap2.json) | **792 tokens/s** during decode | 16 × 57,344-token prompts, 512 output tokens; **18.64 tokens/s** including prefill |

### Paired 512K document run

The [full-cache and archive paths](results/b1_real_1m_full_control.json)
processed the same 524,288-token document on an RTX 6000D. QCC used
11.38 GiB of host KV. Query latency starts after ingestion.

| Metric | Full BF16 | QCC | Difference |
|---|---:|---:|---:|
| Prefill or archive construction | 917.30 s | 126.78 s | **7.24× faster** |
| Peak GPU allocation | 55.40 GiB | 19.02 GiB | **65.7% lower** |
| Query to first token | 1,492.75 ms | 173.64 ms | **8.60× faster** |
| Time per output token | 85.652 ms | 15.551 ms | **5.51× faster** |
| Single facts | 0/10 | **9/10** | +9 |
| Multi-fact items | 5/15 | **10/15** | +5 |
| Two-hop questions | 0/6 | **2/6** | +2 |
| Semantic paraphrases | 0/5 | **2/5** | +2 |

Both systems correctly abstained on **15/15** unanswerable questions,
five each at 128K, 256K and 512K.

### Attention efficiency

The 32K kernel benchmark isolates
attention and measures page packing separately. At batch 1, attention took
0.488 ms vs 2.458 ms (**5.04×**). QCC ran through batch 128 on a 24 GB card.

The [page-pool audit](results/p1_hw_efficiency_correctness.json) recorded
**zero leaked pages** after 200 reuse cycles, pool exhaustion recovery and
ragged batching. Maximum mean absolute error against FP32 was **0.000113**
during reuse. At batch 8, the hardware model estimates **158 vs 442 J per
1,000 tokens** using sampled power and 16.5 ms for other operations.

At batch 128, QCC reads an estimated **367.5 MiB** of KV per step vs
224 GiB for dense attention. Dense KV alone needs 28 GiB at batch 16,
so the harness skips dense batches of 16 and above on the 24 GB card.
QCC at batch 128 uses an estimated **19.3 J per 1,000 tokens**, **95.6%**
below Full at batch 8 (441.9 J). This comparison includes the benefit
of batching more requests.

## <img src="docs/assets/server.svg" width="22" alt=""/> Online serving

The live serving tests compare Qwen2.5-7B against stock vLLM 0.31.0 on
one RTX 4090. The native QCC_TRITON_V1 backend supports CUDA Graphs and prefix caching. Timely goodput counts requests per second that meet both the
first-token and completion deadlines.

| Workload | Result | Comparison |
|---|---|---|
| Cold + warm, 144 requests per arm | **7.41×** timely goodput | 61.1% vs 8.3% on time. First token ≤12 s, completion ≤25 s. F1 difference −0.53 (95% CI −2.73 to +1.87); +1.44 on jointly timely requests. |
| Steady chat | **144/144** on time vs 0/144 | p95 first token 0.31 vs 75.16 s (244×); p95 completion 0.77 vs 76.00 s (99×). |
| Eight-turn retrieval | **1,109 vs 57.6 tokens/s** after turn one | 19.24× follow-up throughput, 4.79× end-to-end speedup. |
| Concurrent prompts | **16 vs 1** at 56K | 1.15× end-to-end speedup. At 30K: 8× concurrency and about 7.3× decode speed. |

### Live page reclamation

Returning pages when readers enter the queue raised timely throughput
by **73% on Qwen-7B** (0.193 → 0.334 answers/s) and **29% on Qwen-3B**
(0.639 → 0.822). The control released pages only when an answer needed
room to grow. Each model received 192 summary requests across eight traces.
On 7B, p95 queue wait fell from 8.47 to 5.07 seconds.

With 1,024 entries per head on Qwen-3B, QCC delivered **2.25×** the timely
rate of LAQ++ and **2.02×** that of SnapKV in a 640 MiB pool. Both baselines
used 3,072 entries. In a 1 GiB pool QCC delivered **3.53×** the rate of Full.

A separate BF16 check chose 64 or 512 entries per answer. Against the
smallest delayed cache meeting the same score targets (99% of Full on
average, 97% on every task), continuing answers used **53.8% less prompt
memory** on 3B (27.00 → 12.48 MiB) and **44.8% less** on 7B (28.00 →
15.47 MiB). Total time rose by 2.4% and 2.3%, respectively.

### Document reuse

Both runs used at most **30.54 MiB** of GPU prompt KV. On [16K documents](results/c3_multiturn_32_16k.json),
accuracy was **99.22%** across turns 1–16 and 100% at turns 1, 2, 4, 8
and 16. On [32K documents](results/c3_multiturn_32_32k.json), accuracy
was **100%** on paraphrases, 37.5% on references to previous turns and
85.42% across all 192 turns.

| Workload | QCC result | Comparison |
|---|---|---|
| [32-turn document reuse](results/c3_multiturn_32_32k.json) | **15.11 s** per session including ingestion | **10.05×** vs extrapolating Full's first-turn cost across 32 turns |

### Simulated serving under memory pressure

| Workload | QCC result | Comparison |
|---|---|---|
| [Serving simulation](results/p03_serving_native_verify.json) | **6.26×** timely requests/s (95% CI 5.31–7.38) | Llama-3.1-8B summarization, 46 MiB pool, vs Delayed-8 with 8-bit keys and 4-bit values |

The [trace study](benchmarks/README.md#serving-and-hardware) uses measured
GPU costs and 20 traces per workload. Summarization goodput increased
**6.26×** on 8B, **4.74×** on 7B and **3.74×** on 3B. Compared with
Delayed-8, p95 first-token latency fell **69–84%** and p95 completion
time fell **48–66%**. Each cell shows Delayed-8 → QCC.

| Model and pool | p95 first token | p95 completion | On time |
|---|---:|---:|---:|
| Qwen-3B · 24 MiB | 8.301 → 1.363 s | 10.975 → 5.710 s | 34.1% → **98.6%** |
| Qwen-7B · 24 MiB | 17.908 → 5.495 s | 20.284 → 8.670 s | 15.9% → **53.6%** |
| Llama-8B · 46 MiB | 35.468 → 9.308 s | 38.037 → 12.882 s | 7.9% → **27.8%** |

At these pool sizes the BF16 baselines delivered no summaries on time on
7B or 8B. Scoring late answers as zero, Llama-8B earned **3.29×** the
Delayed-8 score (3.52 vs 1.07).

The smallest tested pools delivering at least 95% of summaries on time
were **24 MiB on 3B** and **48 MiB on 7B**. Both save 50% vs Delayed-8
and 99.2% vs Full. Savings vs a 512-slot BF16 cache were 90.6% and 87.5%,
respectively. QCC did not reach 95% on 8B in the tested pools.

## <img src="docs/assets/table.svg" width="22" alt=""/> Benchmark details

### Quality controls

<details>
<summary>Model scale, confidence intervals, RULER and PG19</summary>

| Dimension | Setting | Result |
|---|---|---|
| **32B-scale validation (27 examples)** | `QwQ-32B`, 1× 84 GB RTX 6000D | LongBench **`102.13% @ 163.5×`** (`b=128`) & `96.49% @ 81.8×` (`b=256`); `128K→256K` **`26.28 MiB` (`2,494×`)**, **`0.00%` TPOT drift** (`55.81 ms`) |
| **LongBench 9-task Pareto (`n=90`, paired 95% bootstrap CIs)** | `Qwen2.5-7B` (`16K`, exact global RoPE, same GPU/prompts) | **`97.43% @ 181.0×`** (`2.87 MiB`, worst `88.8%`; vs Full `-1.22 [-3.18, +0.19]` spans 0; beats `SnapKV_512` `+3.17%`, `SnapKV_256` `+3.77 [+0.20, +8.03]`, `SnapKV_128` `+6.29 [+1.75, +11.42]`, `SnapKV256+Per-Channel KIVI (132×)` `+4.41 [+0.85, +8.61]`; ties 3.5× Per-Channel KIVI `-0.21 [-0.95, +0.55]`); **`92.20% @ 362.0×`** (`b=64, 1.44 MiB`) |
| **LongBench 9-task Pareto (`n=90`)** | `Meta-Llama-3.1-8B` (`16K`) | **`95.53% @ 176.9×`** (`6.57 MiB`, worst `79.5%`, beats `SnapKV_256+INT4` `92.95% @ 129×` & `SnapKV_128` `91.69% @ 73×`); **`90.36% @ 353.8×`** (`b=64, 3.29 MiB`) |
| **RULER 32K & 128K PG19 NLL** | `Llama-3.1-8B` / `Llama-3.2-1B` / `Qwen2.5-7B-1M` | RULER 32K (`Llama-8B`): **`95.1%` Full @ `38.5×`** (`vt: 58% > Full 54%`). 128K PG19 NLL: **`1.0150× @ 71.7×`** (1B) · **`1.0183× @ 77.9×`** (`Qwen-7B-1M`) |

| Measurement | Configuration | Result |
|---|---|---:|
| Exactness | every configuration checked | **18–20 of 20 predictions byte-identical to Full-KV** |
| LongBench retrieval | Llama-3.1-8B, `passage_retrieval_en`, 20 rows | **20/20 rows at parity**, mean 1.0000 |
| RULER retention | Llama-3.2-1B, 4,096 attention slots + 512 lexical anchors | **0.950 over retrieval, 0.942 over all four** |

</details>

<details>
<summary>Equal-memory QA, prefix acceptance and replay</summary>

Both arms are measured in the same run, on the same four LongBench QA tasks (hotpotqa, 2wikimqa, qasper, narrativeqa), against the faithful expanded-GQA SnapKV reference implementation:

| measured KV state | setting | result |
|---|---|---|
| **48 MiB** (1B, fp32, n=197) | QCC-768 vs SnapKV-192 | **+0.0305 quality, 95% CI [+0.0065, +0.0562]** |
| **192 MiB** (1B, bf16, 32K, n=788) | QCC-3072 + accept vs SnapKV-768 | **+0.0099 [+0.0026, +0.0174]**; statistically tied with Full-KV (+0.0004) |
| **48 MiB** (1B, bf16, 32K, n=197) | QCC-768 + accept vs 10 selectors + Full-KV | **rank 1 of 11; 0.2408 vs Full-KV 0.2407; 24.35 MiB vs 381.4 MiB (15.7x)** |

The acceptance gate checks candidate caches against a reference answer prefix.

- 1B: **+0.0099 [+0.0031, +0.0175]** (n=788); 3B: **+0.0123 [+0.0019, +0.0241]** (n=300).
- The gate reuses the Full-KV decode pass (80/80 shared, 0 additional answer decodes).
- Replay-selected swap beats simple swap at equal decode cost: **+0.0126 [+0.0008, +0.0277]** (n=200).
- Reproducibility: the replayed plan pool is bit-identical across GPUs and processes (788/788, 300/300, 100/100).

</details>

<details>
<summary>Retrieval anchors, answer lookahead, quantization and archive routing</summary>

Lexical anchors add **20 percentage points** of RULER retention at 4,608
slots. QCC assigns 512 slots to anchors and 4,096 to attention. The control
assigns all 4,608 to attention.

| task | Full-KV | **QCC** | attention-only, same width |
|---|---:|---:|---:|
| `niah_multikey_2` | 0.9000 | **0.8500** | 0.5000 |
| `niah_multikey_3` | 0.1000 | **0.0500** | 0.0000 |
| `niah_single_1` | 1.0000 | **1.0000** | 1.0000 |
| **mean** | 0.6667 | **0.6333** | 0.5000 |
| **retention** | — | **0.950** | **0.750** |

| Component | Controlled result |
|---|---|
| 8-bit keys and 4-bit values | **2.57×** smaller than BF16, −0.11 LongBench points. FP8-E4M3 keys with INT4 values lost 16.5% on the worst task. The asymmetric format handles Qwen key magnitudes up to 420. |
| Triton Split-K attention | Maximum error ≤1.95e−3 vs FP32 for head dimensions 64, 96 and 128. The kernel supports CUDA Graphs and zero-copy page reclamation. |
| First eight output tokens | At 181× compression, retention fell from **97.39% to 53.74%** without lookahead (eight arms, 90 examples; −21.99 points, 95% CI −29.87 to −14.71). Weighted representatives and per-head allocation cover 45×–362× compression. |
| Document routing at 128K | **20/20** lexical, 17/20 dual, 0/20 envelope only. The lexical route uses a 4-byte token ID per position on the host and zero GPU index bytes. |

The [archive implementation](benchmarks/qcc_tier2_recall.py) reverses rotary
position encoding before storing 256-token blocks. It assigns contiguous
positions to recalled blocks. This lets a 128K model query a 2M-token archive.

</details>

### Runtime comparisons

<details>
<summary>CUDA Graph throughput, bandwidth projections and model architectures</summary>

| Dimension | Setting | Result |
|---|---|---|
| **1M–2M decode roofline & batched CUDA Graphs** | On-GPU vs 24 GB PCIe offload (`26.1 GB/s`) | **On-GPU `B=1`**: **`11.56×`** (7B 1M, 100% BF16 weight ceiling), **`17.82×`** (0.5B 1M). **24 GB offload**: **`137×` (7B 1M) / `274×` (7B 2M) / `290×` (8B 1M) / `356×` (1B 1M) / `713×` (1B 2M)**. **`B=64` CUDA Graphs**: **`2,342 tok/s` (7B), `4,773 tok/s` (8B-AWQ), `5,556 tok/s` (1B)** |

The 1M on-GPU comparisons measured decode with a repeated 32K prefix.
Qwen-7B ran on an RTX 6000D (154.90 → 13.40 ms/token, **11.56×**).
Qwen-0.5B ran on an RTX 4090 (46.21 → 2.59 ms/token, **17.82×**).
Only the 24 GB offload ratios use a PCIe bandwidth projection. The batch-64
rates are measured CUDA Graph throughput. The following FP8 estimates use
checkpoint configurations recorded on October 20, 2026. Capacity ratios
compare prompt lengths with retained slots. Decode ratios use a bandwidth
model. Step-5-Preview uses full attention in 23 of 92 layers.

| model | KV/token | KV at max ctx | weights | **KV share** | **decode ratio** | capacity ratio |
|---|---:|---:|---:|---:|---:|---:|
| **Step-5-Preview** | **276 KiB** | **276 GiB** | 40 GiB | **87%** | **7.70×** | 16,384× |
| **MiniMax-M3** | 30 KiB | 30 GiB | 30 GiB | 50% | **2.00×** | 16,384× |
| **Kimi-K3** | 46.5 KiB | 46.5 GiB | 48 GiB | 49% | 1.97× | 16,384× |
| **GLM-5.3** | 39 KiB | 39 GiB | 50 GiB | 44% | 1.78× | 16,384× |
| **Qwen3.8-Flash-Next** | 24 KiB | 6 GiB | 10 GiB | 38% | 1.60× | 4,096× |
| **DeepSeek-V4.1-Flash** | 20 KiB | 20 GiB | 37 GiB | 35% | 1.54× | 16,384× |
| **Llama-3.1-8B** (2024) | 32 KiB | 4 GiB | 8 GiB | 33% | 1.16× | 2,048× |

</details>

<details>
<summary>Native vLLM backend, active-context controls and archived engine timings</summary>

The [vLLM backend](qcc_transformer/vllm_backend.py) gathers selected positions
per head and layer for ragged batches. The reference, eager and captured
paths produced the same token sequences. A float64 check of selection, slot
layout, gathering and two-row attention recorded zero absolute error.

The following timings came from an earlier engine with a known defect.
They await remeasurement and are excluded from the performance highlights.
Both paths used CUDA Graphs on a 24 GB card with the same memory utilization.

| configuration | Full-KV | QCC | ratio |
|---|---:|---:|---:|
| Llama-3.2-1B, 65,720 tokens, batch 8, decode step | 22.20 ms | **4.90 ms** | **4.53×** |
| Llama-3.2-1B, 65,720 tokens, batch 8, end to end `T=2,048` | 69.58 s | **17.97 s** | **3.87×** |
| Llama-3.1-8B-AWQ, 17,900 tokens, batch 6, end to end `T=2,048` | 69.03 s | **39.11 s** | **1.76×** |

The end-to-end rows are whole wall clock: prefill, scheduling, sampling and graph dispatch included.
Repeat-to-repeat spread is 0.1% on the Full-KV side and 0.2% on the QCC side.

Prefill took 9.1 vs 24.9 s for eight 65,720-token requests and matched all
24 checked output tokens. Across 20 contexts of 62,364–91,299 tokens the
recorded QCC time was 17.5 ms/token (SD 0.00), against 27.5–40.0 (SD 2.96).

| Measurement | Configuration | Result |
|---|---|---:|
| **Decode throughput at 110K–129K** | Llama-3.2-1B, same engine, both arms | **104.7× at 110K, 123.7× at 129K** |
| **Throughput at saturation, in-engine** | Llama-3.2-1B, 4,096 vs 64 requests | **62.3×** — 15,125 vs 242.8 tok/s |
| **Throughput at saturation** | Llama-3.2-1B, stock vLLM, 1,024 vs 12–16 requests | **82.2×** — 20,595 vs 250 tok/s |

The 75,003-token joint run reported 27.0× less state, 1.81× faster decode,
1.79× throughput and a score of 1.0000 on both arms. Its timing and memory
boundaries also require remeasurement.

The [stock vLLM controls](docs/EVIDENCE.md) varied active input length
between 1,152 and 130,816 positions. They measured **6.45×** at batch 4
and **3.56×** at batch 1 (3.16 ms against a modeled 3.09 ms weight floor).
These controls isolate input length and exclude cache compilation.

</details>

<details>
<summary>Related systems and published comparisons</summary>

These studies use different hardware, workloads and baselines. The
[benchmark guide](benchmarks/README.md) describes the shared QCC harness
for the direct comparisons above.

| System | KV compression | Speedup | Memory | Context reached | Quality, as stated |
|---|---|---|---|---|---|
| **StreamingLLM** (ICLR'24) | sink + recent window | up to **22.2×** vs sliding-window *recomputation* | — | **4M tokens** | "stable and efficient" |
| **H₂O** (NeurIPS'23) | 20% heavy hitters (**≈5×**) | up to **29×** vs DeepSpeed/Accelerate; **1.9×** lower latency at equal batch | — | — | task-dependent |
| **KIVI** (ICML'24, Per-Channel) | **3.5×** (`INT4`) | memory-bound | `O(L)` | — | `96.9%–97.9%` (`n=90`, same harness) |
| **SnapKV** (NeurIPS'24) | `18×–74×` | **3.6×** generation | **8.2×** efficiency at 16K | 380K on one A100-80GB | `84.2%–94.3%` (`Qwen-7B`, `n=90`) |
| **RocketKV** (ICML'25) | up to **400×** | up to **3.7×** end-to-end | up to **32.6%** peak | — | "negligible accuracy loss" |
| [**Healing**](https://arxiv.org/abs/2612.15818) (offline-trained cache projections) | `27×–47×` | — | — | **2M tokens** | `97.7% @ 27×` · `96.9% @ 47×` |
| [**PACE**](https://arxiv.org/abs/2611.10240) (planner-guided retention and position remapping) | `~420×` (2M) | — | `<0.7 GB` @ 2M | **2M tokens** | 99% / 100% coding checks (1× 24 GB) |

</details>

## <img src="docs/assets/book.svg" width="22" alt=""/> Documentation and contributing

- [Benchmark setup and commands](benchmarks/README.md) · [Aggregate JSON](results/) · [Checksums](results/SHA256SUMS)
- [Technical report](docs/REPORT.md) · [Evidence index](docs/EVIDENCE.md) · [Per-run artifacts](artifacts/)
- [Contribution guide](CONTRIBUTING.md) · [Tests](tests/) · [Issues](https://github.com/Marchematics/qcc-transformer/issues)

## <img src="docs/assets/quote.svg" width="22" alt=""/> Citation

```bibtex
@misc{qcc_transformer,
  title  = {QCC-Transformer: bounded exact-KV decoding for long-context inference},
  author = {Marchematics},
  year   = {2026},
  url    = {https://github.com/Marchematics/qcc-transformer}
}
```

## <img src="docs/assets/scale.svg" width="22" alt=""/> License
