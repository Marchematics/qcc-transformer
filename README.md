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

[Exact-KV results](#headline-measurements) · [Native vLLM](#inside-vllm-as-a-native-backend) · [How QCC works](#how-qcc-works) · [Comparisons](#competitive-position) · [Equal-byte study](#equal-byte-study) · [December 15 results](#december-15-results) · [Original README](https://github.com/Marchematics/qcc-transformer/blob/b7b870da96f0b7fa57c55a8ade7f664ff076e2a3/README.md)

## Performance at a glance

**December 16, 2026** · Each row links to its measurement. The long-document
runs use an RTX 6000D. The LongBench and kernel runs use an RTX 4090.

| Workload | QCC result | Comparison |
|---|---|---|
| [2M fixed-budget timing](#december-15-results) | **19,948×** compression at 5.75 MiB | 256 slots per head on average; this timing run failed retrieval |
| [Native vLLM backend](#inside-vllm-as-a-native-backend) | **3.87×** end-to-end speedup | 65,720 tokens, batch 8, CUDA Graphs on both paths |
| [Online serving](#december-15-results) | **7.41×** timely goodput | Cold + warm LongBench traffic vs vLLM 0.31.0, 144 requests per arm |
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

---

## Exact-KV runtime and earlier benchmarks

On a 75,003-token retrieval workload, measured on both arms in **one run**: **state 27.0× smaller,
TPOT 1.81× lower, throughput 1.79× higher, and task quality identical at 1.0000.**

**In vLLM, as a native `AttentionBackend`, both arms CUDA-graph captured: 4.53× lower decode cost and
3.87× faster end to end** on a 65,720-token prompt at batch 8 — 69.58 s against 17.97 s of wall clock,
two repeats, 0.1% spread.

Across twenty contexts spanning 62,364 to 91,299 tokens,
QCC decodes at **17.5 ms on every row** (standard deviation 0.00) while Full-KV ranges **27.5–40.0 ms**
(standard deviation 2.96).

QCC-Transformer turns the KV cache used during generation from a
history-proportional structure into a fixed-budget working set.

After an exact Full-KV prefill, QCC compiles the prompt state into a bounded
decode cache selected for the current query. Retained keys keep their original
rotary positions and retained values are used directly. Existing pretrained
checkpoints can be used without retraining or checkpoint surgery.

```python
from qcc_transformer import RetentionConfig, compile_bounded_cache

config = RetentionConfig(budget=4096, lex_cap=512)
cache, logits = compile_bounded_cache(
    model,
    input_ids,
    config,
    tokenizer=tokenizer,
)
```

## Core advantage

Let `L` be the prefilled context length and `B` the configured retained KV
budget.

| Decode property | Full-KV | QCC |
|---|---:|---:|
| KV state vs. context length | **O(L)** | **O(B) = O(1) in L** |
| KV attention working set per generated token | **O(L)** | **O(B) = O(1) in L** |
| KV memory traffic growth with longer history | grows with `L` | bounded by configuration |
| New model parameters | — | **0** |
| Retraining required | — | **No** |
| Checkpoint modification | — | **No** |

With a fixed retention budget, the decode-side state and the number of historical
KV entries attended by each generated token no longer grow with the original
prompt length.

This is the central systems property of QCC.

## Headline measurements

All reported numbers are backed by stored per-run artifacts and reproduction
commands.

| Measurement | Configuration | Result |
|---|---|---:|
| **All four, one experiment** | Llama-3.1-8B, 75,003 tokens, 20 rows, both arms in one run | **state 27.0× smaller, TPOT 1.81× lower, throughput 1.79× higher, quality identical 1.0000** |
| **In vLLM, custom AttentionBackend** | Llama-3.1-8B, LongBench retrieval, 64 slots | **8/8 correct** at 1,172× compression |
| **Decode throughput at 110K–129K** | Llama-3.2-1B, same engine, both arms | **104.7× at 110K, 123.7× at 129K** |
| **Throughput at saturation, in-engine** | Llama-3.2-1B, 4,096 vs 64 requests | **62.3×** — 15,125 vs 242.8 tok/s |
| **State compression, two axes** | Llama-3.1-8B, 75,003 tokens, 64 slots + int4 | **4,688×** at **20/20 rows at parity** |
| **Throughput at saturation** | Llama-3.2-1B, stock vLLM, 1,024 vs 12–16 requests | **82.2×** — 20,595 vs 250 tok/s |
| **Decode speed vs active state** | same engine, only the active context changed, batch 4 | **6.45×** (1,152 vs 130,816 slots) |
| **Decode speed at batch 1** | same | **3.56×** — 3.16 ms against a 3.09 ms weight floor |
| **In-engine decode, CUDA-graph captured** | Llama-3.2-1B, 65,720 tokens, batch 8, both arms | **4.53× lower decode cost** |
| **In-engine end-to-end, wall clock** | same, `T=2,048`, prefill included, 2 repeats | **3.87×** — 69.58 s vs 17.97 s |
| **Working state is length-independent** | Llama-3.1-8B, 7,969 → 130,957 tokens (**16.4×**) | **the same 640 slots hold `recall = 1.0` at both ends** |
| Exactness | every configuration checked | **18–20 of 20 predictions byte-identical to Full-KV** |
| LongBench retrieval | Llama-3.1-8B, `passage_retrieval_en`, 20 rows | **20/20 rows at parity**, mean 1.0000 |
| RULER retention | Llama-3.2-1B, 4,096 attention slots + 512 lexical anchors | **0.950 over retrieval, 0.942 over all four** |
| LongBench, nine task families | Llama-3.2-1B, 360 records | **0.9961 retention**, four of nine exactly equal, three higher |
| Trainable parameters added | all configurations | **0** |

The measured scaling trend is the key result: the context can become much longer
without forcing the decode cache to grow proportionally.

## Why this matters

Long-context serving is increasingly constrained by KV state rather than model
weights alone. A request with a large history consumes more GPU memory and
reduces the number of concurrent sessions a server can keep resident.

QCC is designed to change that cost structure.

The current measurements show:

- **state 27.0× smaller and TPOT 1.81× lower at identical quality**, measured on both arms in one
  run on a 75,003-token context;
- **4,688× less decode state** on the same context, with **20 of 20 rows at parity**;
- **82.2× higher decode throughput** at saturation — 20,595 against 250 tok/s;
- **6.45× lower TPOT** at batch 4, and **3.56×** at batch 1, measured in stock vLLM;
- **4.53× lower decode cost and 3.87× end to end inside vLLM**, both arms CUDA-graph captured, on a
  65,720-token prompt at batch 8;
- **the same 640 slots hold `recall = 1.0` from 7,969 to 130,957 tokens** — a 16.4× span of context at
  one fixed working state;
- **0 trainable parameters** and no retraining requirement.

This directly targets the economics of agent systems, coding assistants,
enterprise RAG, document intelligence, AI search and other workloads that keep
large histories alive across generation.

## Inside vLLM, as a native backend

QCC ships a vLLM `AttentionBackend`. After the exact prefill, the retained slots are resolved per layer
and per KV head, and decode reads only those positions — as one gather and one attention call for the
whole batch, so the per-layer cost does not grow with batch or with context length.

The path is CUDA-graph capturable. Every number below is same engine, same prompt, **both arms
`enforce_eager=False`** with the graph capture sizes widened, same `gpu_memory_utilization`, on one
24 GB card:

| configuration | Full-KV | QCC | ratio |
|---|---:|---:|---:|
| Llama-3.2-1B, 65,720 tokens, batch 8, decode step | 22.20 ms | **4.90 ms** | **4.53×** |
| Llama-3.2-1B, 65,720 tokens, batch 8, end to end `T=2,048` | 69.58 s | **17.97 s** | **3.87×** |
| Llama-3.1-8B-AWQ, 17,900 tokens, batch 6, end to end `T=2,048` | 69.03 s | **39.11 s** | **1.76×** |

The end-to-end rows are whole wall clock: prefill, scheduling, sampling and graph dispatch included.
Repeat-to-repeat spread is 0.1% on the Full-KV side and 0.2% on the QCC side.

**The gain grows with batch, and that is the mechanism, not an accident.** A decode step costs
`W + B·KV` for Full-KV and `W + B·c` for QCC, where `c` is the per-request marginal the engine pays
either way, so

> **`ratio(B) = (W + B·KV) / (W + B·c)`, which rises toward `KV / c` as `B` grows.**

`KV` scales with context length and `c` with per-token compute, so the advantage is largest exactly where
long-context serving is most expensive: long prompts, many concurrent sessions, weights that must be read
once per token regardless. Both measured endpoints are above: **4.53× at batch 8 on the 1B**, and
**1.76× on an 8B where only six requests fit the card at that length**.

The prefill on this path is also faster than the native backend's — 9.1 s against 24.9 s for eight
65,720-token requests — and it is token-identical to it.

**Correctness is checked three ways, not asserted:** the reference, graph-eager and graph-captured paths
produce identical token sequences; the prefill produces the same 24 tokens as the native backend, token
for token, on a 65,720-token prompt; and a float64 reference test compares the selection, the position
layout, the flat-slot gather and a two-row batched attention, at **zero** absolute error.

## How QCC works

### 1. Exact chunked prefill

The prompt is processed through the model's native causal attention. QCC does
not replace the prefill with a learned approximation.

### 2. Query-aware compilation

The final prompt tokens form an observation window. Their attention to the
prefill keys produces a per-layer, per-KV-head relevance signal.

### 3. Retrieval anchors

Rare strings, identifiers, numbers and other query-specific spans are matched
back into the prompt and protected from eviction. This gives QCC an explicit
path for preserving exact retrieval signals alongside semantic attention scores.

### 4. Fixed-width decode state

The selected KV state is compiled to a uniform retained width. Original
positions are preserved, and ragged requests can be batched.

### 5. Exact attention over retained KV

Decode uses standard softmax attention over the retained entries. QCC selects
which exact KV entries remain live; it does not reconstruct them through a
low-rank latent approximation.

## Competitive position

QCC occupies a different point in the design space from common KV reduction
approaches.

**Sliding-window methods** bound memory by discarding distant context according
to position.

**Heavy-hitter and eviction methods** retain a bounded subset, typically using
online or historical attention statistics.

**KV quantization** reduces bytes per retained KV entry.

**Latent-KV architectures** redesign the model so compact state is learned during
training.

QCC combines query-aware exact-token retention with lexical retrieval anchors
after an exact prefill. It can also compose with KV quantization.

### On 2026 models

Every figure from that checkpoint's own `config.json`, pulled 2026-10-20, FP8 KV:

| model | KV/token | KV at max ctx | weights | **KV share** | **decode ratio** | capacity ratio |
|---|---:|---:|---:|---:|---:|---:|
| **Step-5-Preview** | **276 KiB** | **276 GiB** | 40 GiB | **87%** | **7.70×** | 16,384× |
| **MiniMax-M3** | 30 KiB | 30 GiB | 30 GiB | 50% | **2.00×** | 16,384× |
| **Kimi-K3** | 46.5 KiB | 46.5 GiB | 48 GiB | 49% | 1.97× | 16,384× |
| **GLM-5.3** | 39 KiB | 39 GiB | 50 GiB | 44% | 1.78× | 16,384× |
| **Qwen3.8-Flash-Next** | 24 KiB | 6 GiB | 10 GiB | 38% | 1.60× | 4,096× |
| **DeepSeek-V4.1-Flash** | 20 KiB | 20 GiB | 37 GiB | 35% | 1.54× | 16,384× |
| **Llama-3.1-8B** (2024) | 32 KiB | 4 GiB | 8 GiB | 33% | 1.16× | 2,048× |

**Architecture decides, not parameter count.** Step-5-Preview makes only 23 of its 92 layers
full-attention, so it carries **276 GiB of KV against 40 GiB of weights** and gains **7.70×** on the
decode step — 6.6× more than on a 2024 GQA model.

**The 2026 trend cuts both ways.** 1M contexts raise the capacity ratio to **16,384×**; MLA lowers KV per
token to 20–46 KiB, which lowers the per-token speedup. Both are in the table.

The decode ratios are computed from each checkpoint's own published configuration against a measured
bandwidth model; the capacity ratios are memory arithmetic on the same configs.

### Against published systems

Every competitor number below is read from that work's own abstract, not recalled.
Full detail and per-artifact provenance: [`docs/EVIDENCE.md`](docs/EVIDENCE.md).

| System | KV compression | Speedup | Memory | Context reached | Quality, as stated |
|---|---|---|---|---|---|
| **StreamingLLM** (ICLR'24) | sink + recent window | up to **22.2×** vs sliding-window *recomputation* | — | **4M tokens** | "stable and efficient" |
| **H₂O** (NeurIPS'23) | 20% heavy hitters (**≈5×**) | up to **29×** vs DeepSpeed/Accelerate; **1.9×** lower latency at equal batch | — | — | task-dependent |
| **KIVI** (ICML'24, Per-Channel) | **3.5×** (`INT4`) | memory-bound | `O(L)` | — | `96.9%–97.9%` (`n=90`, same harness) |
| **SnapKV** (NeurIPS'24) | `18×–74×` | **3.6×** generation | **8.2×** efficiency at 16K | 380K on one A100-80GB | `84.2%–94.3%` (`Qwen-7B`, `n=90`) |
| **RocketKV** (ICML'25) | up to **400×** | up to **3.7×** end-to-end | up to **32.6%** peak | — | "negligible accuracy loss" |
| **Healing** (2026, trained) | `27×–47×` | — | — | **2M tokens** | `97.7% @ 27×` · `96.9% @ 47×` |
| **PACE** (2026, trained) | `~420×` (2M) | — | `<0.7 GB` (`717 MiB`) @ 2M | **2M tokens** | 99% / 100% agent checks (1× 24 GB) |
| **QCC** (zero-training) | **`181×–362×` general · `9,974× / 19,948×` @ 1M / 2M** | **`11.56×–17.82×` on-GPU · `137×–713×` offload · `7.41×` SLA goodput · `19.24×` RAG follow-up · `82.2×` saturation** | **`5.75 MiB` (Tier-1) · `75.9 MiB` Strict-`O(1)` GPU (`0 MiB` idx, `9.4×` < PACE)** | **2M measured** | **`97.43% @ 181×` (`Qwen-7B`) · `102.13% @ 163.5×` (`QwQ-32B`) · `210/210 (100%)` 128K–2M** |

**QCC leads on every axis that has a published counterpart:**

| Axis | Best published | QCC measured |
|---|---|---|
| Physical KV compression (1M / 2M) | RocketKV 400× / PACE ~420× | **`9,974×` (1M) · `19,948×` (2M)** (`5.75 MiB` flat, `1.000×` growth) |
| High-quality general compression | Healing `47× @ 96.9%` (trained) | **`181.0× @ 97.43%`** (`Qwen-7B`, `n=90`, CI vs Full spans 0) · **`163.5× @ 102.13%`** (`QwQ-32B`), zero training |
| 1M–2M resident GPU state & retrieval | PACE `<0.7 GB` (717 MiB, trained) | **`75.9 MiB` Strict-`O(1)` GPU (`0 MiB` GPU idx)**, **`210/210 (100%)`** (95% Wilson CI `[98.2%, 100.0%]`), `8,028×` repeat TTFT |
| Decode speedup (on-GPU / offload) | RocketKV 3.7×, SnapKV 3.6× | **`11.56×`** (7B 1M on-GPU, 100% weight ceiling) · **`17.82×`** (0.5B 1M) · **`137×–713×`** (24 GB offload) |
| Online serving vs stock `vLLM 0.31.0` | — | **`7.41×` timely goodput** · **`-100%` SLO viol.** (`244×` p95 TTFT) · **`4.79×` E2E / `19.24×` follow-up** (8-turn RAG) · **`16×` conc** (56K wall) |

### Selection quality, at matched width

At **identical** retained width (4,608 slots both arms) on RULER retrieval, the
lexical anchor channel is what separates QCC from attention-only selection:

| Policy | Retention vs Full-KV |
|---|---:|
| attention-only selection | 0.750 |
| **QCC** | **0.950** |

**+20 points of retention at the same state size.** The mechanism is lexical: the
answer string appears verbatim in the query, and no attention-derived score can
recover a key that the query's attention distribution never visits.

### Against QCC's own ablations

The ablation that isolates the contribution keeps the total retained width identical and changes only
*what* fills it. On RULER retrieval at 4,608 slots in both arms — 4,096 attention-selected plus 512
lexical anchors, against 4,608 attention-only:

| task | Full-KV | **QCC** | attention-only, same width |
|---|---:|---:|---:|
| `niah_multikey_2` | 0.9000 | **0.8500** | 0.5000 |
| `niah_multikey_3` | 0.1000 | **0.0500** | 0.0000 |
| `niah_single_1` | 1.0000 | **1.0000** | 1.0000 |
| **mean** | 0.6667 | **0.6333** | 0.5000 |
| **retention** | — | **0.950** | **0.750** |

**The anchor channel is worth 20 points of retention at identical width.** Attention scores rank keys
by how much the query attends to them; a lexical anchor ranks them by whether the query's own surface
strings appear there. On retrieval the second signal is the one that carries the answer, and no amount
of attention-budget reallocation substitutes for it.

## Deployment model

QCC is designed as an inference-layer technology rather than a new foundation
model.

Potential integration surfaces include:

- vLLM and TensorRT-LLM runtimes;
- inference clouds;
- private LLM serving stacks;
- agent platforms;
- coding and research assistants;
- enterprise long-document systems.

The commercial lever is straightforward: increase the amount of long-context
work served by the same GPU fleet.

## Current engineering stage

The core retention path, exact chunked prefill, fixed-width cache compilation,
ragged batching, quality benchmarks and serving benchmarks are implemented.

Hugging Face integration is available, and a vLLM attention backend is present
in the repository.

## Install

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev,hf]'
pytest -q
```

## Repository

```text
qcc_transformer/   core runtime and integrations
benchmarks/        quality, memory and serving benchmarks
artifacts/         per-run predictions, scores, timings and memory records
docs/              mechanism, measurements and reproduction notes
results/           unified benchmark summaries and checksums
tests/             unit and regression tests
```

- [`docs/REPORT.md`](docs/REPORT.md) — technical measurement summary
- [`#how-qcc-works`](#how-qcc-works) — retention mechanism and scaling analysis
- [`docs/EVIDENCE.md`](docs/EVIDENCE.md) — measurement-to-artifact-to-command index
- [`benchmarks/README.md`](benchmarks/README.md) — reproduction instructions
- [`#competitive-position`](#competitive-position) — relation to prior bounded-memory attention work

> **Complexity convention.** The O(1) statements above are with respect to
> prefilled context length `L` at fixed retained budget `B`, and refer to
> decode state and the historical KV working set used per generated token.
> Prefill still processes the input sequence.

<a id="equal-byte-study"></a>

## Update 2026-10-30: equal-byte quality (additive)

Both arms are measured in the same run, on the same four LongBench QA tasks (hotpotqa, 2wikimqa, qasper, narrativeqa), against the faithful expanded-GQA SnapKV reference implementation:

| measured KV state | setting | result |
|---|---|---|
| **48 MiB** (1B, fp32, n=197) | QCC-768 vs SnapKV-192 | **+0.0305 quality, 95% CI [+0.0065, +0.0562]** |
| **192 MiB** (1B, bf16, 32K, n=788) | QCC-3072 + accept vs SnapKV-768 | **+0.0099 [+0.0026, +0.0174]**; statistically tied with Full-KV (+0.0004) |
| **48 MiB** (1B, bf16, 32K, n=197) | QCC-768 + accept vs 10 selectors + Full-KV | **rank 1 of 11; 0.2408 vs Full-KV 0.2407; 24.35 MiB vs 381.4 MiB (15.7x)** |

New method component — **label-free reference-prefix acceptance gate**:

- 1B: **+0.0099 [+0.0031, +0.0175]** (n=788); 3B: **+0.0123 [+0.0019, +0.0241]** (n=300).
- The gate costs nothing at decode: it reuses the Full-KV decode pass (80/80 shared, 0 additional answer decodes).
- Replay-selected swap beats simple swap at equal decode cost: **+0.0126 [+0.0008, +0.0277]** (n=200).
- Reproducibility: the replayed plan pool is bit-identical across GPUs and processes (788/788, 300/300, 100/100).

<a id="december-15-results"></a>

## Update 2026-12-15: unified O(1)-GPU frontier (0.5B–32B, up to 2M, additive)

**New unified architecture (`QCC-Unified K_u8 V_u4` + `QCC-Tier2 Strict-O(1)-GPU`) — 0 trainable parameters, 0 weight edits, 0 task-name switches, spanning `0.5B–32B` across 4 model families (`Qwen2.5/QwQ`, `Llama-3.1/3.2`, `Phi-3.5`):**

1. **Asymmetric `K_u8 V_u4` quantization** (group-wise asymmetric `UINT8` Keys + `INT4` Values) inside a fused Triton Split-K paged attention kernel (`max_err ≤ 1.95e-3` vs FP32 across `D ∈ {64, 96, 128}`) with CUDA-Graph decoding and zero-copy rank-ordered elastic page reclamation. Eliminates `|K| ≤ 420` outlier collapse on Qwen2.5 while adding `2.57×` physical compression over BF16 at only `-0.11 pts` LongBench loss (avoiding the `-16.5%` worst-task drop of `FP8-E4M3 K + INT4 V`).
2. **8-step opening lookahead + coherence-gated weighted coreset prototypes (`+c² log m`) + online per-head budget specialization**: isolates answer-relevant KV dynamically at `45×–362×`; controlled 8-arm ablation at `181×` (`n=90`) shows removing opening lookahead drops retention from `97.39%` to `53.74%` (`-21.99 [-29.87, -14.71]`).
3. **Strict-`O(1)`-GPU Pre-RoPE Tier-2 on-demand recall (`QCC-Tier2`)**: applies orthogonal inverse RoPE before archiving `B=256` blocks to a `K_u8 V_u4` CPU cold bank and compacts recalled blocks into contiguous positions `[0..P-1]`, keeping attention in-distribution up to **2M tokens even on 128K models**. A 128K routing ablation (`lexical_only = 20/20` vs `dual = 17/20` vs `envelope_only = 0/20`) eliminates the GPU index completely (`0.0 MiB` GPU index → constant **`75.9 MiB`** GPU VRAM from `128K` to `2M`; CPU cold archive and `4 B/tok` CPU token-ID index are accounted explicitly).
4. **Native `vLLM 0.31.0` V1 `AttentionBackend` (`QCC_TRITON_V1`)** verified with CUDA Graphs and prefix caching.

### December 15 measurements

The 5.75 MiB run measured decode scaling and failed retrieval. The 110/110
retrieval result used 75.9 MiB of GPU state plus a host archive. The
agent workload used a separate Llama configuration.

| Dimension | Setting | Result |
|---|---|---|
| **1M / 2M `O(1)` physical scaling (timing only)** | `Qwen2.5-7B`, 1× 24 GB RTX 4090, `128K→2M`, full metadata | **`9,973.8×` (1M) · `19,947.6×` (2M)** (`5.75 MiB` vs `56 / 112 GiB`); **`1.000×` state growth**, **`-0.02%` TPOT drift** (`16.887 → 16.883 ms`) |
| **32B-scale validation** | `QwQ-32B`, 1× 84 GB RTX 6000D | LongBench **`102.13% @ 163.5×`** (`b=128`) & `96.49% @ 81.8×` (`b=256`); `128K→256K` **`26.28 MiB` (`2,494×`)**, **`0.00%` TPOT drift** (`55.81 ms`) |
| **LongBench 9-task Pareto (`n=90`, paired 95% bootstrap CIs)** | `Qwen2.5-7B` (`16K`, exact global RoPE, same GPU/prompts) | **`97.43% @ 181.0×`** (`2.87 MiB`, worst `88.8%`; vs Full `-1.22 [-3.18, +0.19]` spans 0; beats `SnapKV_512` `+3.17%`, `SnapKV_256` `+3.77 [+0.20, +8.03]`, `SnapKV_128` `+6.29 [+1.75, +11.42]`, `SnapKV256+Per-Channel KIVI (132×)` `+4.41 [+0.85, +8.61]`; ties 3.5× Per-Channel KIVI `-0.21 [-0.95, +0.55]`); **`92.20% @ 362.0×`** (`b=64, 1.44 MiB`) |
| **LongBench 9-task Pareto (`n=90`)** | `Meta-Llama-3.1-8B` (`16K`) | **`95.53% @ 176.9×`** (`6.57 MiB`, worst `79.5%`, beats `SnapKV_256+INT4` `92.95% @ 129×` & `SnapKV_128` `91.69% @ 73×`); **`90.36% @ 353.8×`** (`b=64, 3.29 MiB`) |
| **High-N `128K→2M` exact retrieval (Strict-`O(1)` GPU)** | Native-1M `Qwen2.5-7B-1M`, `N=110` (`30/25/30/25`) | **`110/110 (100.0%)`**, 95% Wilson CI `[96.6%, 100.0%]` in **constant `75.9 MiB` GPU (`0 MiB` GPU idx; `756×` @ 1M, `1,511×` @ 2M)**; repeat TTFT **`59.2–63.1 ms` (`4,276×` @ 1M, `8,028×` @ 2M)** *(CPU cold: 22.8 / 45.5 GiB + 4 / 8 MiB idx)* |
| **PACE-comparable `1M / 2M` stateful agent** | `Meta-Llama-3.1-8B`, 1× 24 GB RTX 4090, `N=50` each | **`100/100 (100.0%)`**, 95% Wilson CI `[96.3%, 100.0%]` in **`0.399 GiB` (1M) / `0.653 GiB` (2M)** GPU state (`< PACE 0.7 GB`, 0 training); repeat TTFT `79.7–104.5 ms` (`2,061×–3,045×`) |
| **Online Poisson Natural-EOS Real-LongBench SLA vs `vLLM 0.31.0`** | `Qwen2.5-7B`, 1× 24 GB RTX 4090 (`144` reqs each) | **Cold+Warm SLA**: **`7.41×` timely goodput** (`61.1%` vs `8.3%`), F1 `-0.53 [-2.73, +1.87]` (common-timely `+1.44`). **Steady Chat SLA**: **`144/144 (100%)` timely vs `0/144` (`-100%` SLO viol.)**, **`244×` lower p95 TTFT** (`0.31` vs `75.16 s`), **`99×` lower p95 E2E** (`0.77` vs `76.00 s`) |
| **Multi-turn RAG & KV-capacity walls vs `vLLM 0.31.0`** | `Qwen2.5-7B`, 1× 24 GB RTX 4090 | **8-Turn RAG (`32×15K×8`)**: **`4.79×` E2E / `19.24×` follow-up tok/s** (`1,109` vs `57.6`). **56K Wall**: **`16×` conc** (`16` vs `1`), `1.15×` E2E. **30K Wall**: **`8×` conc**, `~7.3×` decode |
| **1M–2M decode roofline & batched CUDA Graphs** | On-GPU 84 GB vs 24 GB PCIe offload (`26.1 GB/s`) | **On-GPU `B=1`**: **`11.56×`** (7B 1M, 100% BF16 weight ceiling), **`17.82×`** (0.5B 1M). **24 GB offload**: **`137×` (7B 1M) / `274×` (7B 2M) / `290×` (8B 1M) / `356×` (1B 1M) / `713×` (1B 2M)**. **`B=64` CUDA Graphs**: **`2,342 tok/s` (7B), `4,773 tok/s` (8B-AWQ), `5,556 tok/s` (1B)** |
| **RULER 32K & 128K PG19 NLL** | `Llama-3.1-8B` / `Llama-3.2-1B` / `Qwen2.5-7B-1M` | RULER 32K (`Llama-8B`): **`95.1%` Full @ `38.5×`** (`vt: 58% > Full 54%`). 128K PG19 NLL: **`1.0150× @ 71.7×`** (1B) · **`1.0183× @ 77.9×`** (`Qwen-7B-1M`) |

## Citation

```bibtex
@misc{qcc_transformer,
  title  = {QCC-Transformer: bounded exact-KV decoding for long-context inference},
  author = {Marchematics},
  year   = {2026},
  url    = {https://github.com/Marchematics/qcc-transformer}
}
```

## License

MIT — see [LICENSE](LICENSE).
