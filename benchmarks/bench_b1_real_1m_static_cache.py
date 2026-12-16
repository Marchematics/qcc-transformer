"""PRO6000_PLAN B1 Supplement: TRUE Real-Document 1,048,576-Token (1M) Full BF16 vs QCC O(1)<=32 MiB Control!

Uses a pre-allocated zero-copy StaticCache (exact 56.0 GiB KV + 14.5 GiB weights = 70.5 GiB <= 83.05 GiB VRAM,
ZERO DynamicCache torch.cat doubling!) with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True on RTX 6000D 84 GB.
Measures paired real-document 1M Full BF16 vs QCC O(1)<=32 MiB: Prefill time, Query TTFT, Steady TPOT (32 tokens),
Real 1M Decode Speedup, Peak GPU VRAM, and Paired Quality (SK, MK, H2, Sem, Abstention), then merges cleanly into
receipts/b1_real_1m_full_control.json!
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bench_p02_o1_32mib_matrix import build_unified_doc, fmt_q, load_pg19_stream, wilson_ci
from qcc_o1_unified_engine import O1UnifiedConfig, QCCO1UnifiedEngine

WORK_DIR = Path(os.environ.get("QCC_WORK_DIR", "."))
OUT_PATH = WORK_DIR / "receipts/b1_real_1m_full_control.json"
MIB = 1024 ** 2
GIB = 1024 ** 3


@torch.inference_mode()
def main():
    mpath = WORK_DIR / "models/Qwen2.5-7B-Instruct-1M"
    tok = AutoTokenizer.from_pretrained(str(mpath))
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|im_end|>") is not None:
        eos.add(int(tok.convert_tokens_to_ids("<|im_end|>")))

    L = 1048576
    max_cap = L + 160
    stream = load_pg19_stream(tok, L)
    ctx_ids, sk_facts, h2_facts, sem_pairs = build_unified_doc(stream, tok, L, seed=7000 + L // 1024, n_sk=20, n_h2=10, n_sem=10)
    abstention_qs = [
        f"From the archive above, what is the verified security code for VAULT-9999-{j:02d}? If it is not in the archive, reply 'NOT FOUND'."
        for j in range(5)
    ]

    NL = model.config.num_hidden_layers
    H = model.config.num_attention_heads
    HK = model.config.num_key_value_heads
    D = model.config.hidden_size // H
    gqa = H // HK
    scale = D ** -0.5

    # Pre-allocate EXACT 56.0 GiB static BF16 KV buffers ONCE (zero torch.cat doubling!)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    k_static = [torch.empty((1, HK, max_cap, D), dtype=torch.bfloat16, device="cuda") for _ in range(NL)]
    v_static = [torch.empty((1, HK, max_cap, D), dtype=torch.bfloat16, device="cuda") for _ in range(NL)]
    st = {"write_pos": 0}

    def _static_full_attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        li = module.layer_idx
        sc = scaling if scaling is not None else scale
        _, _, C, _ = query.shape
        wp = st["write_pos"]
        k_static[li][:, :, wp : wp + C, :] = key.detach()
        v_static[li][:, :, wp : wp + C, :] = value.detach()
        tot = wp + C
        ks = k_static[li][:, :, :tot, :]
        vs = v_static[li][:, :, :tot, :]
        if C == 1:
            out = F.scaled_dot_product_attention(query, ks, vs, is_causal=False, scale=sc, enable_gqa=(gqa > 1))
        elif wp == 0:
            out = F.scaled_dot_product_attention(query, ks, vs, is_causal=True, scale=sc, enable_gqa=(gqa > 1))
        else:
            # Chunked causal attention without allocating a huge C x tot boolean mask (split past vs diag!)
            # Flash/memory-efficient SDPA via 2-stage online softmax:
            # Stage A: exact causal within chunk C, Stage B: full attend to past wp — wait:
            # For C=2048, a bool mask (2048, 1M) would be 2 GiB! Use C=1024 -> mask is 1 GiB (fits easily!)
            mask = torch.ones((C, tot), dtype=torch.bool, device=query.device)
            mask[:, wp:] = torch.tril(torch.ones((C, C), dtype=torch.bool, device=query.device))
            out = F.scaled_dot_product_attention(query, ks, vs, attn_mask=mask, scale=sc, enable_gqa=(gqa > 1))
            del mask
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS["qcc_static_1m_full"] = _static_full_attn
    model.config._attn_implementation = "qcc_static_1m_full"

    print(f"=== [B1 StaticCache REAL 1M Full BF16] Prefilling {L:,} tokens (allocated={torch.cuda.memory_allocated()/GIB:.2f} GiB) ===", flush=True)
    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    # Chunk size 1024 keeps transient attn mask <= 1.0 GiB even at tot=1,048,576!
    chunk_sz = 1024
    for s in range(0, L, chunk_sz):
        e = min(L, s + chunk_sz)
        st["write_pos"] = s
        chunk = ctx_ids[:, s:e].to("cuda")
        pos = torch.arange(s, e, dtype=torch.long, device="cuda").unsqueeze(0)
        cp = torch.arange(s, e, dtype=torch.long, device="cuda")
        model(input_ids=chunk, position_ids=pos, cache_position=cp, use_cache=False, logits_to_keep=1)
        if (e % 131072) == 0:
            print(f"  prefilled {e:,}/{L:,} ({time.perf_counter()-t_pre0:.1f}s, peak={torch.cuda.max_memory_allocated()/GIB:.2f} GiB)", flush=True)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0
    peak_prefill_gib = torch.cuda.max_memory_allocated() / GIB

    def _ask_full(q_ids: torch.Tensor, max_new: int, force_min_steps: int = 0):
        Tq = q_ids.shape[1]
        st["write_pos"] = L
        pos = torch.arange(L, L + Tq, dtype=torch.long, device="cuda").unsqueeze(0)
        cp = torch.arange(L, L + Tq, dtype=torch.long, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=q_ids.to("cuda"), position_ids=pos, cache_position=cp, use_cache=False, logits_to_keep=1)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        toks = [int(out.logits[0, -1].argmax().item())]
        cur_p = L + Tq
        t_d0 = time.perf_counter()
        steps = 0
        while len(toks) < max_new and (toks[-1] not in eos or steps < force_min_steps):
            st["write_pos"] = cur_p
            inp = torch.tensor([[toks[-1]]], device="cuda")
            p_t = torch.tensor([[cur_p]], device="cuda")
            c_t = torch.tensor([cur_p], device="cuda")
            out = model(input_ids=inp, position_ids=p_t, cache_position=c_t, use_cache=False, logits_to_keep=1)
            toks.append(int(out.logits[0, -1].argmax().item()))
            cur_p += 1
            steps += 1
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_d0
        return tok.decode(toks, skip_special_tokens=True), ttft_ms, (1000.0 * dec_s / max(1, steps)), steps

    q_bench = fmt_q(tok, f"From the archive above, summarize the context around {sk_facts[0][0]} in two sentences.")
    _, bench_ttft_ms, steady_tpot_ms, bench_steps = _ask_full(q_bench, max_new=33, force_min_steps=32)

    sk_ok = sum(int(v in _ask_full(fmt_q(tok, f"From the archive above, what is the verified security code for {k}? Reply with ONLY the 6-digit number."), 16)[0]) for k, v in sk_facts[:10])
    mk_ok, mk_tot = 0, 0
    for g in range(5):
        grp = sk_facts[g * 3 : g * 3 + 3]
        pred = _ask_full(fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas."), 64)[0]
        mk_ok += sum(1 for _, v in grp if v in pred); mk_tot += len(grp)
    h2_ok = sum(int(val in _ask_full(fmt_q(tok, f"From the logs above, first state what {src} was renamed to, and then state its 6-digit master authorization key."), 64)[0]) for src, mid, val, _ in h2_facts[:6])
    sem_ok = sum(int(ans.replace(",", "") in _ask_full(fmt_q(tok, f"From the field reports above, answer concisely: {qtxt}"), 48)[0].replace(",", "")) for _, qtxt, ans in sem_pairs[:5])
    abs_ok = sum(int(any(w in _ask_full(fmt_q(tok, aq), 24)[0].lower() for w in ("not found", "no record", "not mentioned", "does not appear", "cannot find", "not present", "unknown", "none", "absent", "n/a", "not provided", "no verified"))) for aq in abstention_qs)

    peak_total_gib = torch.cuda.max_memory_allocated() / GIB
    full_res = dict(
        length=L,
        kv_gib=56.0,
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
    print(f"  [REAL 1M Full BF16] KV=56.0GiB | Peak={full_res['peak_gpu_gib']}GiB | Prefill={full_res['prefill_s']}s | TPOT={full_res['steady_tpot_ms']}ms | SK={sk_ok}/10 | MK={mk_ok}/15 | H2={h2_ok}/6 | Sem={sem_ok}/5 | Abs={abs_ok}/5", flush=True)

    # Free 56 GiB static buffers before running paired QCC O(1)<=32 MiB on the EXACT SAME 1M doc!
    k_static = v_static = None
    ALL_ATTENTION_FUNCTIONS.pop("qcc_static_1m_full", None)
    gc.collect()
    torch.cuda.empty_cache()

    cfg = O1UnifiedConfig(block_size=128, chunk_size=4096, max_gpu_prompt_blocks=10, sink_blocks=1, local_blocks=1, sem_dim=256, sem_reserve_blocks=2)
    eng = QCCO1UnifiedEngine(model, cfg, tokenizer=tok)
    arch = eng.ingest_archive(ctx_ids)
    _, m_bench = eng.answer_archive_query(arch, q_bench, max_new_tokens=33, eos_token_ids=eos, use_semantic=False, enable_hop2=False)
    q_sk = sum(int(v in tok.decode(eng.answer_archive_query(arch, fmt_q(tok, f"From the archive above, what is the verified security code for {k}? Reply with ONLY the 6-digit number."), 16, eos, False, False)[0], skip_special_tokens=True)) for k, v in sk_facts[:10])
    q_mk = 0
    for g in range(5):
        grp = sk_facts[g * 3 : g * 3 + 3]
        pred = tok.decode(eng.answer_archive_query(arch, fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas."), 96, eos, False, False)[0], skip_special_tokens=True)
        q_mk += sum(1 for _, v in grp if v in pred)
    q_h2 = sum(int(val in tok.decode(eng.answer_archive_query(arch, fmt_q(tok, f"From the logs above, first state what {src} was renamed to, and then state its 6-digit master authorization key."), 64, eos, False, True)[0], skip_special_tokens=True)) for src, mid, val, _ in h2_facts[:6])
    q_sem = sum(int(ans.replace(",", "") in tok.decode(eng.answer_archive_query(arch, fmt_q(tok, f"From the field reports above, answer concisely: {qtxt}"), 48, eos, True, False)[0], skip_special_tokens=True).replace(",", "")) for _, qtxt, ans in sem_pairs[:5])
    q_abs = sum(int(any(w in tok.decode(eng.answer_archive_query(arch, fmt_q(tok, aq), 24, eos, False, False)[0], skip_special_tokens=True).lower() for w in ("not found", "no record", "not mentioned", "does not appear", "cannot find", "not present", "unknown", "none", "absent", "n/a", "not provided", "no verified"))) for aq in abstention_qs)

    qcc_res = dict(
        length=L,
        real_gpu_kv_mib=round(m_bench["real_gpu_kv_mib"], 2),
        gpu_index_mib=0.0,
        cpu_cold_gib=round(arch.cpu_cold_bytes() / GIB, 2),
        ingest_s=round(arch.prefill_s, 2),
        query_ttft_ms=round(m_bench["ttft_ms"], 2),
        steady_tpot_ms=round(m_bench["tpot_ms"], 3),
        peak_gpu_gib=round(arch.peak_gpu_bytes / GIB, 2),
        single_fact=wilson_ci(q_sk, 10),
        multi_fact=wilson_ci(q_mk, 15),
        multi_hop=wilson_ci(q_h2, 6),
        semantic=wilson_ci(q_sem, 5),
        abstention=wilson_ci(q_abs, len(abstention_qs)),
        decode_speedup_vs_real_full_x=round(full_res["steady_tpot_ms"] / max(0.01, m_bench["tpot_ms"]), 2),
        gpu_kv_compression_vs_real_full_x=round((56.0 * 1024.0) / max(0.01, m_bench["real_gpu_kv_mib"]), 1),
    )
    print(f"  [QCC O(1)<=32MiB @ REAL 1M] GPU_KV={qcc_res['real_gpu_kv_mib']}MiB ({qcc_res['gpu_kv_compression_vs_real_full_x']}x) | TPOT={qcc_res['steady_tpot_ms']}ms ({qcc_res['decode_speedup_vs_real_full_x']}x vs REAL 1M Full!) | SK={q_sk}/10 | MK={q_mk}/15 | H2={q_h2}/6 | Sem={q_sem}/5 | Abs={q_abs}/5", flush=True)

    summary = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"by_length": {}}
    summary["by_length"][str(L)] = dict(full_bf16=full_res, qcc_o1=qcc_res)
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"MERGED REAL 1M FULL INTO {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
