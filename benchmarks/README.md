# Benchmark guide

The [results](../results/) directory contains 19 aggregate records from
December 16, 2026. Model paths are reduced to names and example predictions
are omitted. Verify the public files with `python tools/check_release.py`.
The script uses the standard library and reads no model or dataset.

## Running on a GPU worker

Use Linux with CUDA-enabled PyTorch, Triton and Transformers. The 4090
records report Torch 2.14.1+cu130. Set the paths below to existing local
assets on the worker. LongBench needs `dataset2prompt.json`,
`dataset2maxlen.json` and `data/<task>.jsonl`. Keep outputs separate from
the published results.

```bash
python -m pip install -e '.[bench]'
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export QCC_WORK_DIR=/path/to/worker
MODEL="$QCC_WORK_DIR/models/Qwen2.5-7B-Instruct"
LB="$QCC_WORK_DIR/longbench"
OUT="$QCC_WORK_DIR/receipts"
mkdir -p "$OUT"

python benchmarks/bench_p1_longbench_1800.py --model "$MODEL" --lb-dir "$LB" \
  --dev-n 20 --test-n 180 --include-kivi --out "$OUT/longbench.json"

python benchmarks/bench_p01_arms_A_to_I.py --model "$MODEL" --lb-dir "$LB" \
  --dev-n 15 --test-n 45 --b 128 --quant k8v4 --out "$OUT/arms.json"

python benchmarks/bench_p1_hw_efficiency_and_correctness.py --out "$OUT/hardware.json"
```

### Reading the quality tables

The [task list, prompt formatting and scoring](bench_quality_nll.py) are
shared across methods. Each example uses one unpadded prompt capped at
16,384 tokens. Generation stops at EOS or the task limit, capped at 128
tokens. The nine-task runs split each task into 20 calibration and 180 test
examples. The 13-way comparison uses 15 and 45 respectively. The comparison
methods use the implementations in [the shared harness](bench_p01_arms_A_to_I.py).

The harness computes packed storage from per-head lengths and page layout.
It runs quality evaluation with reconstructed values. The attention kernel
benchmark measures packed execution separately.

| Model | Slots | Retained score | Compression, all requests | Compression, continuing requests |
|---|---:|---:|---:|---:|
| [Qwen2.5-7B](../results/p1_lb1800_qwen7b.json) | 512 | 99.40% | 81.8× | 45.8× |
| Qwen2.5-7B | 256 | 98.89% | 163.2× | 91.5× |
| Qwen2.5-7B | adaptive 64/128 | 97.07% | 599.0× | 335.8× |
| [Llama-3.1-8B](../results/p1_lb1800_llama8b.json) | 512 | 99.68% | 65.7× | 40.3× |
| Llama-3.1-8B | 256 | 99.28% | 131.2× | 80.4× |
| Llama-3.1-8B | 64 | 97.16% | 524.6× | 321.2× |

Both compression columns use the same mean dense prompt size. The second
divides by mean retained bytes among requests continuing past token eight.
For longer outputs, the [7B](../results/p1_longgen_qwen7b.json) and
[8B](../results/p1_longgen_llama8b.json) diagnostics cover five generation
caps from 32 to 4,096 tokens at 256 slots, three documents per cap. See
the recorded mean lengths for actual generation.

### Archive and reuse

Supply `models/Qwen2.5-7B-Instruct-1M` and plain text books in
`data/pg19/txt/` under QCC_WORK_DIR. Use a fresh receipts directory for
each run: the matrix driver resumes completed lengths.

```bash
python benchmarks/bench_p02_o1_32mib_matrix.py
python benchmarks/bench_b1_real_1m_full_control.py
python benchmarks/bench_c3_multiturn_32_o1.py --model "$MODEL" \
  --pg19-txt "$QCC_WORK_DIR/data/pg19/txt/pg19_doc.txt" \
  --n-sessions 6 --doc-len 32768 --out "$OUT/reuse.json"
```

The matrix uses up to ten 128-token prompt blocks and 4,096-token ingestion
chunks. Single-fact, multi-fact, two-hop, paraphrase and compound questions
have decode caps of 16, 96, 64, 48 and 64 respectively. Each question runs
individually. At 2M the host index adds 12 MiB to the cold archive. The
[32-turn run](../results/c3_multiturn_32_32k.json) grades 192 turns, with
85.42% cumulative accuracy and 37.5% on previous-turn references.

### Serving and hardware

[Trace simulation](bench_p03_serving_native_verify.py) uses profiled request
costs and GPU verification and packing timings. Each cell compares timely
requests/s with Delayed-8 at 256 slots, using 20 traces of 64 requests.
[Raw aggregates and intervals](../results/p03_serving_native_verify.json)
include the latency percentiles, scores and pool sizes.

| Model | Pool | Steady QA | Steady summarization | Bursty mixed |
|---|---:|---:|---:|---:|
| Qwen2.5-3B | 24 MiB | 1.24× | 3.74× | 2.25× |
| Qwen2.5-7B | 24 MiB | 1.39× | 4.74× | 2.01× |
| Llama-3.1-8B | 46 MiB | 1.55× | 6.26× | 2.57× |

The [hardware harness](bench_p1_hw_efficiency_and_correctness.py) times CUDA
Graph attention against dense attention for a 7B layout. Packing is separate.
Energy uses a 16.5 ms non-attention term. The [batch benchmark](bench_gap2_vllm_qcc_native.py)
reports wall time including prefill and a separate decode rate.
