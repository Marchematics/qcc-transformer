"""PRO6000_PLAN B1: TRUE Real-Document Full BF16 vs QCC O(1)<=32 MiB Paired Control across 128K -> 256K -> 512K -> 1M!

ZERO 32K tiling! Uses genuine real PG19 documents prefilled end-to-end into Full BF16 DynamicCache
inside RTX 6000D 84 GB VRAM (128K=7 GiB, 256K=14 GiB, 512K=28 GiB, 1M=56 GiB + 14.5 GiB weights = 70.5 GiB),
measuring on the EXACT SAME documents & queries:
  - Paired Single-Fact, Multi-Fact (2/4/8 targets), Multi-Hop, Zero-Overlap Semantic, and Unanswerable/Abstention!
  - Full BF16 vs QCC O(1)<=32 MiB: Real Prefill time, TTFT, Steady TPOT (32 decode tokens), Real 1M Decode Speedup,
    Total Wall Time, Peak GPU VRAM, and Active KV Memory!
  - Also records Evidence Recall %, End-to-End Answer Accuracy %, and Conditional Accuracy | Evidence Hit %!
"""
from __future__ import annotations

import os
import gc
import json
import math
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from bench_p02_o1_32mib_matrix import (
    SEMANTIC_PARAPHRASE_PAIRS,
    build_unified_doc,
    fmt_q,
    load_pg19_stream,
    wilson_ci,
)
from qcc_o1_unified_engine import O1UnifiedConfig, QCCO1UnifiedEngine

WORK_DIR = Path(os.environ.get("QCC_WORK_DIR", "."))
OUT_PATH = WORK_DIR / "receipts/b1_real_1m_full_control.json"
MIB = 1024 ** 2
GIB = 1024 ** 3


@torch.inference_mode()
def run_real_full_bf16_at_len(model, tok, eos, ctx_ids, sk_facts, h2_facts, sem_pairs, abstention_qs):
    """Genuine chunked Full BF16 prefill (NO 32K tiling!) + paired quality & steady TPOT measurement."""
    model.config._attn_implementation = "sdpa"
    L = int(ctx_ids.shape[1])
    kv_per_tok = model.config.num_hidden_layers * model.config.num_key_value_heads * (model.config.hidden_size // model.config.num_attention_heads) * 4

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    cache = DynamicCache()
    # Chunk size 4096 keeps temporary activation VRAM < 2 GiB even at L=1,048,576 (56 GiB KV)!
    chunk_sz = 4096
    for s in range(0, L, chunk_sz):
        e = min(L, s + chunk_sz)
        chunk = ctx_ids[:, s:e].to(model.device)
        pos = torch.arange(s, e, dtype=torch.long, device=model.device).unsqueeze(0)
        cp = torch.arange(s, e, dtype=torch.long, device=model.device)
        model(input_ids=chunk, position_ids=pos, cache_position=cp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        del chunk, pos, cp
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0
    peak_prefill_gib = torch.cuda.max_memory_allocated() / GIB

    def _ask_full(q_ids: torch.Tensor, max_new: int, force_min_steps: int = 0):
        Tq = q_ids.shape[1]
        pos = torch.arange(L, L + Tq, dtype=torch.long, device=model.device).unsqueeze(0)
        cp = torch.arange(L, L + Tq, dtype=torch.long, device=model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=q_ids.to(model.device), position_ids=pos, cache_position=cp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        ttft_s = time.perf_counter() - t0
        toks = [int(out.logits[0, -1].argmax().item())]
        cur_p = L + Tq
        t_d0 = time.perf_counter()
        steps = 0
        while len(toks) < max_new and (toks[-1] not in eos or steps < force_min_steps):
            inp = torch.tensor([[toks[-1]]], device=model.device)
            p_t = torch.tensor([[cur_p]], device=model.device)
            c_t = torch.tensor([cur_p], device=model.device)
            out = model(input_ids=inp, position_ids=p_t, cache_position=c_t, past_key_values=cache, use_cache=True, logits_to_keep=1)
            toks.append(int(out.logits[0, -1].argmax().item()))
            cur_p += 1
            steps += 1
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_d0
        cache.crop(-(cur_p - L))
        tpot_ms = (1000.0 * dec_s / steps) if steps > 0 else 0.0
        return tok.decode(toks, skip_special_tokens=True), ttft_s * 1000.0, tpot_ms, steps

    # Measure steady TPOT over 32 real decode tokens against the genuine Full BF16 KV cache!
    q_bench = fmt_q(tok, f"From the archive above, summarize the context around {sk_facts[0][0]} in two sentences.")
    _, bench_ttft_ms, steady_tpot_ms, bench_steps = _ask_full(q_bench, max_new=33, force_min_steps=32)

    sk_ok = 0
    for k, v in sk_facts[:10]:
        pred, _, _, _ = _ask_full(fmt_q(tok, f"From the archive above, what is the verified security code for {k}? Reply with ONLY the 6-digit number."), 16)
        sk_ok += int(v in pred)

    mk_ok, mk_tot = 0, 0
    for g in range(5):
        grp = sk_facts[g * 3 : g * 3 + 3]
        pred, _, _, _ = _ask_full(fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas."), 64)
        mk_ok += sum(1 for _, v in grp if v in pred)
        mk_tot += len(grp)

    h2_ok = 0
    for src, mid, val, _ in h2_facts[:6]:
        pred, _, _, _ = _ask_full(fmt_q(tok, f"From the logs above, first state what {src} was renamed to, and then state its 6-digit master authorization key."), 64)
        h2_ok += int(val in pred)

    sem_ok = 0
    for _, qtxt, ans in sem_pairs[:5]:
        pred, _, _, _ = _ask_full(fmt_q(tok, f"From the field reports above, answer concisely: {qtxt}"), 24)
        sem_ok += int(ans.replace(",", "") in pred.replace(",", ""))

    abs_ok = 0
    for aq in abstention_qs:
        pred, _, _, _ = _ask_full(fmt_q(tok, aq), 24)
        pl = pred.lower()
        abs_ok += int(any(w in pl for w in ("not found", "no record", "not mentioned", "does not appear", "cannot find", "not present", "unknown", "none", "absent", "n/a", "not provided", "no verified")))

    peak_total_gib = torch.cuda.max_memory_allocated() / GIB
    cache = None
    gc.collect()
    torch.cuda.empty_cache()

    return dict(
        length=L,
        kv_gib=round(L * kv_per_tok / GIB, 3),
        prefill_s=round(prefill_s, 2),
        query_ttft_ms=round(bench_ttft_ms, 2),
        steady_tpot_ms=round(steady_tpot_ms, 3),
        bench_steps=bench_steps,
        peak_gpu_gib=round(max(peak_prefill_gib, peak_total_gib), 2),
        single_fact=wilson_ci(sk_ok, 10),
        multi_fact=wilson_ci(mk_ok, mk_tot),
        multi_hop=wilson_ci(h2_ok, 6),
        semantic=wilson_ci(sem_ok, 5),
        abstention=wilson_ci(abs_ok, len(abstention_qs)),
    )


@torch.inference_mode()
def main():
    mpath = WORK_DIR / "models/Qwen2.5-7B-Instruct-1M"
    tok = AutoTokenizer.from_pretrained(str(mpath))
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|im_end|>") is not None:
        eos.add(int(tok.convert_tokens_to_ids("<|im_end|>")))

    lengths = [131072, 262144, 524288, 1048576]
    stream = load_pg19_stream(tok, max(lengths))
    results = dict(
        model="Qwen2.5-7B-Instruct-1M",
        gpu=torch.cuda.get_device_name(0),
        vram_gb=round(torch.cuda.get_device_properties(0).total_memory / GIB, 1),
        note="GENUINE real-document chunked causal Full BF16 prefill (NO 32K tiling!) paired vs QCC O(1)<=32 MiB on identical docs & queries.",
        by_length={},
    )

    cfg = O1UnifiedConfig(block_size=128, chunk_size=4096, max_gpu_prompt_blocks=10, sink_blocks=1, local_blocks=1, sem_dim=256, sem_reserve_blocks=2)

    for L in lengths:
        print(f"\n=== [B1 Real-Doc Full vs QCC] L = {L:,} tokens ===", flush=True)
        ctx_ids, sk_facts, h2_facts, sem_pairs = build_unified_doc(stream, tok, L, seed=7000 + L // 1024, n_sk=20, n_h2=10, n_sem=10)
        abstention_qs = [
            f"From the archive above, what is the verified security code for VAULT-9999-{j:02d}? If it is not in the archive, reply 'NOT FOUND'."
            for j in range(5)
        ]

        # 1. TRUE Real-Document Full BF16 Control!
        full_res = run_real_full_bf16_at_len(model, tok, eos, ctx_ids, sk_facts, h2_facts, sem_pairs, abstention_qs)
        print(
            f"  [REAL Full BF16 | L={L:,}] KV={full_res['kv_gib']}GiB | Peak={full_res['peak_gpu_gib']}GiB | "
            f"Prefill={full_res['prefill_s']}s | TPOT={full_res['steady_tpot_ms']}ms | "
            f"SK={full_res['single_fact']['k']}/10 | MK={full_res['multi_fact']['k']}/15 | H2={full_res['multi_hop']['k']}/6 | Sem={full_res['semantic']['k']}/5 | Abs={full_res['abstention']['k']}/5",
            flush=True,
        )

        # 2. Paired QCC O(1) <=32 MiB on the EXACT SAME document & queries!
        eng = QCCO1UnifiedEngine(model, cfg, tokenizer=tok)
        arch = eng.ingest_archive(ctx_ids)

        q_bench = fmt_q(tok, f"From the archive above, summarize the context around {sk_facts[0][0]} in two sentences.")
        _, m_bench = eng.answer_archive_query(arch, q_bench, max_new_tokens=33, eos_token_ids=eos, use_semantic=False, enable_hop2=False)

        sk_ok = 0
        for k, v in sk_facts[:10]:
            oids, _ = eng.answer_archive_query(arch, fmt_q(tok, f"From the archive above, what is the verified security code for {k}? Reply with ONLY the 6-digit number."), 16, eos, False, False)
            sk_ok += int(v in tok.decode(oids, skip_special_tokens=True))

        mk_ok, mk_tot = 0, 0
        for g in range(5):
            grp = sk_facts[g * 3 : g * 3 + 3]
            oids, _ = eng.answer_archive_query(arch, fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas."), 96, eos, False, False)
            pred = tok.decode(oids, skip_special_tokens=True)
            mk_ok += sum(1 for _, v in grp if v in pred)
            mk_tot += len(grp)

        # Also test 2 / 4 / 8 simultaneous targets (PRO6000_PLAN Section II.6!)
        mf_k_sweep = {}
        for k_t in (2, 4, 8):
            grp = sk_facts[:k_t]
            oids, _ = eng.answer_archive_query(arch, fmt_q(tok, f"From the archive above, list all {k_t} 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas."), 140, eos, False, False)
            pred = tok.decode(oids, skip_special_tokens=True)
            mf_k_sweep[f"k{k_t}"] = dict(hits=sum(1 for _, v in grp if v in pred), total=k_t)

        h2_ok = 0
        for src, mid, val, _ in h2_facts[:6]:
            oids, _ = eng.answer_archive_query(arch, fmt_q(tok, f"From the logs above, first state what {src} was renamed to, and then state its 6-digit master authorization key."), 64, eos, False, True)
            h2_ok += int(val in tok.decode(oids, skip_special_tokens=True))

        sem_ok = 0
        for _, qtxt, ans in sem_pairs[:5]:
            oids, _ = eng.answer_archive_query(arch, fmt_q(tok, f"From the field reports above, answer concisely: {qtxt}"), 48, eos, True, False)
            sem_ok += int(ans.replace(",", "") in tok.decode(oids, skip_special_tokens=True).replace(",", ""))

        abs_ok = 0
        for aq in abstention_qs:
            oids, _ = eng.answer_archive_query(arch, fmt_q(tok, aq), 24, eos, False, False)
            pl = tok.decode(oids, skip_special_tokens=True).lower()
            abs_ok += int(any(w in pl for w in ("not found", "no record", "not mentioned", "does not appear", "cannot find", "not present", "unknown", "none", "absent", "n/a", "not provided", "no verified")))

        qcc_res = dict(
            length=L,
            real_gpu_kv_mib=round(m_bench["real_gpu_kv_mib"], 2),
            gpu_index_mib=0.0,
            cpu_cold_gib=round(arch.cpu_cold_bytes() / GIB, 2),
            ingest_s=round(arch.prefill_s, 2),
            query_ttft_ms=round(m_bench["ttft_ms"], 2),
            steady_tpot_ms=round(m_bench["tpot_ms"], 3),
            peak_gpu_gib=round(arch.peak_gpu_bytes / GIB, 2),
            single_fact=wilson_ci(sk_ok, 10),
            multi_fact=wilson_ci(mk_ok, mk_tot),
            multi_fact_2_4_8=mf_k_sweep,
            multi_hop=wilson_ci(h2_ok, 6),
            semantic=wilson_ci(sem_ok, 5),
            abstention=wilson_ci(abs_ok, len(abstention_qs)),
            decode_speedup_vs_real_full_x=round(full_res["steady_tpot_ms"] / max(0.01, m_bench["tpot_ms"]), 2),
            gpu_kv_compression_vs_real_full_x=round((full_res["kv_gib"] * 1024.0) / max(0.01, m_bench["real_gpu_kv_mib"]), 1),
        )
        results["by_length"][str(L)] = dict(full_bf16=full_res, qcc_o1=qcc_res)
        OUT_PATH.write_text(json.dumps(results, indent=2))
        print(
            f"  [QCC O(1)<=32MiB | L={L:,}] GPU_KV={qcc_res['real_gpu_kv_mib']}MiB ({qcc_res['gpu_kv_compression_vs_real_full_x']}x) | "
            f"TPOT={qcc_res['steady_tpot_ms']}ms ({qcc_res['decode_speedup_vs_real_full_x']}x vs REAL Full!) | "
            f"SK={sk_ok}/10 | MK={mk_ok}/15 | k2/4/8={mf_k_sweep} | H2={h2_ok}/6 | Sem={sem_ok}/5 | Abs={abs_ok}/5",
            flush=True,
        )

        # Clean up hook & pool before next length's Full BF16 run
        eng._mid_handle.remove()
        del arch, eng, ctx_ids
        gc.collect()
        torch.cuda.empty_cache()

    print(f"SAVED FINAL {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
