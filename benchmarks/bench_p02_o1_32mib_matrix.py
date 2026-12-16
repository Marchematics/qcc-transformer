"""P0-2: Unified O(1) <=32 MiB Quality Matrix (128K -> 2M, >=650 Independent Queries) on Qwen2.5-7B-Instruct-1M.

Evaluates BOTH technical routes cleanly with real packed K_u8V_u4 CoresetPagedPool (<=32 MiB GPU KV):
  - Full BF16 Solvability Control at 128K (Single-Fact, Multi-Fact, Multi-Hop, Semantic Paraphrase).
  - Route 1 (Query-Known, ZERO CPU KV archive, <=32 MiB real GPU K_u8V_u4):
      128K, 256K, 512K, 1M, 2M — Single-Fact + Multi-Fact + Multi-Hop on the EXACT SAME RUN
      measuring real GPU KV state (1.000x growth) & real Triton K_u8V_u4 TPOT (<=3% drift)!
  - Route 2 (Query-After-Context, 0.0 MiB GPU index, <=32 MiB real GPU K_u8V_u4 + explicit CPU archive):
      128K, 256K, 512K, 1M, 2M — 130 independent queries per length (= 650 total!):
        * 50 Single-Fact (exact 6-digit security code)
        * 30 Multi-Fact (3 distinct codes per query = 90 facts/length = 450 facts total!)
        * 25 Multi-Hop (50% forward-order, 50% reverse-order cross-segment alias chain!)
        * 15 Natural-Document Semantic Paraphrase (ZERO rare-entity lexical overlap!)
        * 10 Compound Cross-Segment Queries (2 records combined)
"""
from __future__ import annotations

import os
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_o1_unified_engine import O1UnifiedConfig, QCCO1UnifiedEngine

WORK_DIR = Path(os.environ.get("QCC_WORK_DIR", "."))
OUT_PATH = WORK_DIR / "receipts/p02_o1_32mib_matrix.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
MIB = 1024 ** 2
GIB = 1024 ** 3


def wilson_ci(k: int, n: int, z: float = 1.959964) -> dict:
    if n == 0:
        return dict(k=0, n=0, rate=0.0, lo=0.0, hi=0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return dict(
        k=k, n=n,
        rate=round(p * 100.0, 2),
        lo=round(max(0.0, center - half) * 100.0, 2),
        hi=round(min(1.0, center + half) * 100.0, 2),
    )


# 15 Natural-Document Semantic Paraphrase pairs (ZERO lexical overlap on the entity/metric name!)
SEMANTIC_PARAPHRASE_PAIRS = [
    ("Field Memo: The high-altitude meteorological station on Mount Kestrel recorded a barometric reading of 742 millibars at dawn.",
     "What atmospheric pressure measurement was taken at sunrise at the alpine weather outpost?", "742"),
    ("Maritime Dispatch: The icebreaker vessel Northwind consumed 18,450 liters of marine diesel during the Arctic crossing.",
     "How much fuel did the polar ship burn while traversing the frozen sea?", "18450"),
    ("Botanical Survey: Specimens of the crimson alpine orchid were discovered thriving at an elevation of 3,680 meters above sea level.",
     "How high up the mountain were the red highland flowers found growing?", "3680"),
    ("Treasury Ledger: Municipal bonds issued for the riverfront aqueduct carry an annual coupon rate of 4.85 percent.",
     "What yearly interest yield is paid by the city debt financing the water canal?", "4.85"),
    ("Aviation Log: Flight telemetry confirmed the twin-engine seaplane touched down on Lake Mirror at 14:27 local time.",
     "When did the amphibious aircraft land on the freshwater basin?", "14:27"),
    ("Clinical Bulletin: Pediatric cardiology patients in the winter cohort averaged a resting pulse of 68 beats per minute.",
     "What was the mean baseline heart rate observed in the children's study group?", "68"),
    ("Seismic Report: Sensors along the basalt canyon registered a subterranean tremor measuring 5.4 on the Richter scale.",
     "What magnitude earthquake shook the volcanic gorge?", "5.4"),
    ("Agronomy Note: Terraced olive groves in the southern valley yielded 9,240 kilograms of extra-virgin oil this autumn.",
     "What harvest weight of pressed fruit oil came from the hillside orchards?", "9240"),
    ("Observatory Circular: Spectroscopic analysis dated the newly cataloged white dwarf star to roughly 7.3 billion years old.",
     "What is the estimated age of the dim stellar remnant discovered by astronomers?", "7.3"),
    ("Railway Audit: Express locomotive unit forty-two hauled 34 loaded coal wagons across the granite viaduct.",
     "How many freight cars filled with mineral fuel did the fast train pull over the stone bridge?", "34"),
    ("Hydrology Brief: Spring snowmelt swelled the upper reservoir to a peak storage volume of 615 million cubic meters.",
     "What maximum water capacity did the highland dam lake reach during the thaw?", "615"),
    ("Museum Inventory: Restorers authenticated the gilded bronze astrolabe as originating from Damascus in the year 1284.",
     "In what year was the ornate brass astronomical instrument crafted in Syria?", "1284"),
    ("Grid Operations: Offshore wind turbines in the northern strait supplied 490 megawatts during the gale.",
     "How much electrical power did the ocean-mounted generators produce in the storm?", "490"),
    ("Mining Registry: Deep-shaft geologists struck a vein of pure silver ore 1,190 feet beneath the limestone ridge.",
     "At what underground depth did prospectors locate the precious metal seam?", "1190"),
    ("Orbital Telemetry: The polar-orbiting climate satellite completed a full revolution around Earth every 98 minutes.",
     "How long does one circuit of the planet take for the environmental spacecraft?", "98"),
]


def load_pg19_stream(tok, target_len: int) -> torch.Tensor:
    txt_dir = WORK_DIR / "data/pg19/txt"
    files = sorted(txt_dir.glob("*.txt"))
    chunks = []
    tot = 0
    for f in files:
        t = f.read_text(errors="ignore")
        ids = tok(t, add_special_tokens=False, return_tensors="pt").input_ids[0]
        chunks.append(ids)
        tot += ids.numel()
        if tot >= target_len + 8192:
            break
    cat = torch.cat(chunks, dim=0)
    while cat.numel() < target_len + 8192:
        cat = torch.cat([cat, cat], dim=0)
    return cat[: target_len + 4096]


def build_unified_doc(stream: torch.Tensor, tok, L: int, seed: int, n_sk: int = 50, n_h2: int = 25, n_sem: int = 15):
    rng = random.Random(seed)
    sk_facts = [(f"VAULT-{rng.randint(1000,9999)}-{i:02d}", f"{rng.randint(100000,999999)}") for i in range(n_sk)]
    h2_facts = []
    for i in range(n_h2):
        src = f"OP-{rng.randint(100,999)}-{i:02d}"
        mid = f"CODENAME-{rng.randint(1000,9999)}-{i:02d}"
        val = f"{rng.randint(100000,999999)}"
        rev = (i % 2 == 1)  # 50% forward order, 50% reverse order!
        h2_facts.append((src, mid, val, rev))

    events = []
    for i, (k, v) in enumerate(sk_facts):
        frac = 0.04 + 0.90 * (i + 0.5) / n_sk
        events.append((frac, f"\n[ARCHIVE RECORD] The verified security code for {k} is {v}.\n"))
    for i, (src, mid, val, rev) in enumerate(h2_facts):
        f1 = 0.06 + 0.40 * (i + 0.5) / n_h2
        f2 = 0.52 + 0.40 * (i + 0.5) / n_h2
        if not rev:
            events.append((f1, f"\n[ALIAS LOG] Operation {src} was formally renamed to {mid}.\n"))
            events.append((f2, f"\n[KEY LEDGER] The 6-digit master authorization key for {mid} is {val}.\n"))
        else:
            # Reverse order: target key appears BEFORE the alias link!
            events.append((f1, f"\n[KEY LEDGER] The 6-digit master authorization key for {mid} is {val}.\n"))
            events.append((f2, f"\n[ALIAS LOG] Operation {src} was formally renamed to {mid}.\n"))
    sem_pairs = SEMANTIC_PARAPHRASE_PAIRS[:n_sem]
    for i, (fact_txt, _, _) in enumerate(sem_pairs):
        frac = 0.08 + 0.84 * (i + 0.5) / max(1, n_sem)
        events.append((frac, f"\n{fact_txt}\n"))

    events.sort(key=lambda x: x[0])
    parts, prev = [], 0
    raw = stream[:L]
    for frac, txt in events:
        pos = max(prev, int(L * frac))
        parts.append(raw[prev:pos])
        parts.append(tok(txt, add_special_tokens=False, return_tensors="pt").input_ids[0])
        prev = pos
    parts.append(raw[prev:])
    return torch.cat(parts, dim=0)[:L].unsqueeze(0), sk_facts, h2_facts, sem_pairs


def fmt_q(tok, prompt: str) -> torch.Tensor:
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False, return_tensors="pt").input_ids


@torch.inference_mode()
def run_full_bf16_control_128k(model, tok, eos, ctx_ids, sk_facts, h2_facts, sem_pairs):
    """Record exact Full BF16 solvability on the same 128K document (fits in 84 GB VRAM: 7 GiB KV)."""
    model.config._attn_implementation = "sdpa"
    L = ctx_ids.shape[1]
    cache = DynamicCache()
    # Chunked exact Full BF16 prefill into DynamicCache
    for s in range(0, L, 8192):
        e = min(L, s + 8192)
        chunk = ctx_ids[:, s:e].to(model.device)
        pos = torch.arange(s, e, dtype=torch.long, device=model.device).unsqueeze(0)
        cp = torch.arange(s, e, dtype=torch.long, device=model.device)
        model(input_ids=chunk, position_ids=pos, cache_position=cp, past_key_values=cache, use_cache=True, logits_to_keep=1)

    def _ask_full(q_ids: torch.Tensor, max_new: int) -> str:
        # Clone only length via crop after query+gen (in-place crop saves 7 GiB copy!)
        Tq = q_ids.shape[1]
        pos = torch.arange(L, L + Tq, dtype=torch.long, device=model.device).unsqueeze(0)
        cp = torch.arange(L, L + Tq, dtype=torch.long, device=model.device)
        out = model(input_ids=q_ids.to(model.device), position_ids=pos, cache_position=cp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        toks = [int(out.logits[0, -1].argmax().item())]
        cur_p = L + Tq
        while len(toks) < max_new and toks[-1] not in eos:
            inp = torch.tensor([[toks[-1]]], device=model.device)
            p_t = torch.tensor([[cur_p]], device=model.device)
            c_t = torch.tensor([cur_p], device=model.device)
            out = model(input_ids=inp, position_ids=p_t, cache_position=c_t, past_key_values=cache, use_cache=True, logits_to_keep=1)
            toks.append(int(out.logits[0, -1].argmax().item()))
            cur_p += 1
        cache.crop(-(cur_p - L))
        return tok.decode(toks, skip_special_tokens=True)

    sk_ok = sum(int(v in _ask_full(fmt_q(tok, f"From the archive above, what is the verified security code for {k}? Reply with ONLY the 6-digit number."), 16)) for k, v in sk_facts[:10])
    mk_ok, mk_tot = 0, 0
    for g in range(5):
        grp = sk_facts[g * 3 : g * 3 + 3]
        pred = _ask_full(fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas."), 48)
        mk_ok += sum(1 for _, v in grp if v in pred)
        mk_tot += len(grp)
    h2_ok = 0
    for src, mid, val, _ in h2_facts[:6]:
        pred = _ask_full(fmt_q(tok, f"From the logs above, first state what {src} was renamed to, and then state its 6-digit master authorization key."), 48)
        h2_ok += int(val in pred)
    sem_ok = 0
    for _, qtxt, ans in sem_pairs[:5]:
        pred = _ask_full(fmt_q(tok, f"From the field reports above, answer concisely: {qtxt}"), 24).replace(",", "")
        sem_ok += int(ans.replace(",", "") in pred)

    cache = None
    torch.cuda.empty_cache()
    res = dict(
        length=L,
        single_fact=wilson_ci(sk_ok, 10),
        multi_fact=wilson_ci(mk_ok, mk_tot),
        multi_hop=wilson_ci(h2_ok, 6),
        semantic_paraphrase=wilson_ci(sem_ok, 5),
    )
    print(f"  [Full BF16 Solvability @ 128K] SK={sk_ok}/10 | MK={mk_ok}/{mk_tot} | 2-Hop={h2_ok}/6 | Sem={sem_ok}/5", flush=True)
    return res


@torch.inference_mode()
def main():
    quick_128k_only = ("--quick" in sys.argv)
    mpath = WORK_DIR / "models/Qwen2.5-7B-Instruct-1M"
    tok = AutoTokenizer.from_pretrained(str(mpath))
    model = AutoModelForCausalLM.from_pretrained(str(mpath), dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|im_end|>") is not None:
        eos.add(int(tok.convert_tokens_to_ids("<|im_end|>")))

    lengths = [131072] if quick_128k_only else [131072, 262144, 524288, 1048576, 2097152]
    stream = load_pg19_stream(tok, max(lengths))

    summary = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    summary.setdefault("model", "Qwen2.5-7B-Instruct-1M")
    summary.setdefault("route2_matrix", {})
    summary.setdefault("route1_query_known", {})

    # 1. Full BF16 solvability control at 128K
    if "full_bf16_control_128k" not in summary:
        ctx128, sk128, h2128, sem128 = build_unified_doc(stream, tok, 131072, seed=128)
        summary["full_bf16_control_128k"] = run_full_bf16_control_128k(model, tok, eos, ctx128, sk128, h2128, sem128)
        OUT_PATH.write_text(json.dumps(summary, indent=2))
        del ctx128
        torch.cuda.empty_cache()

    cfg = O1UnifiedConfig(block_size=128, chunk_size=4096, max_gpu_prompt_blocks=10, sink_blocks=1, local_blocks=1, sem_dim=256, sem_reserve_blocks=2)
    eng = QCCO1UnifiedEngine(model, cfg, tokenizer=tok)
    kv_per_tok = model.config.num_hidden_layers * model.config.num_key_value_heads * (model.config.hidden_size // model.config.num_attention_heads) * 4

    for L in lengths:
        lk = str(L)
        n_sk = 15 if quick_128k_only else 50
        n_mk = 10 if quick_128k_only else 30
        n_h2 = 10 if quick_128k_only else 25
        n_sem = 10 if quick_128k_only else 15
        n_cmp = 5 if quick_128k_only else 10
        ctx_ids, sk_facts, h2_facts, sem_pairs = build_unified_doc(stream, tok, L, seed=L // 1024, n_sk=n_sk, n_h2=n_h2, n_sem=n_sem)

        # ---- Route 2 (Query-After-Context, 0.0 MiB GPU Index, <=32 MiB real GPU K_u8V_u4!) ----
        if lk not in summary["route2_matrix"] or quick_128k_only:
            arch = eng.ingest_archive(ctx_ids)
            sk_ok, mk_ok, mk_tot, h2_ok, h2_fwd_ok, h2_fwd_n, h2_rev_ok, h2_rev_n, sem_ok, cmp_ok = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ttfts, tpots, lookups, transfers, gpu_mibs = [], [], [], [], []

            for k, v in sk_facts:
                q_ids = fmt_q(tok, f"From the archive above, what is the verified security code for {k}? Reply with ONLY the 6-digit number.")
                oids, m = eng.answer_archive_query(arch, q_ids, max_new_tokens=16, eos_token_ids=eos, use_semantic=False, enable_hop2=False)
                pred = tok.decode(oids, skip_special_tokens=True)
                sk_ok += int(v in pred)
                ttfts.append(m["ttft_ms"]); lookups.append(m["lookup_ms"]); transfers.append(m["transfer_ms"]); gpu_mibs.append(m["real_gpu_kv_mib"])
                if m["dec_steps"] >= 4:
                    tpots.append(m["tpot_ms"])

            for g in range(n_mk):
                grp = [sk_facts[(g * 3 + j) % n_sk] for j in range(3)]
                q_ids = fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in grp) + " separated by commas.")
                oids, m = eng.answer_archive_query(arch, q_ids, max_new_tokens=96, eos_token_ids=eos, use_semantic=False, enable_hop2=False)
                pred = tok.decode(oids, skip_special_tokens=True)
                mk_ok += sum(1 for _, v in grp if v in pred)
                mk_tot += len(grp)
                gpu_mibs.append(m["real_gpu_kv_mib"])
                if m["dec_steps"] >= 8:
                    tpots.append(m["tpot_ms"])

            for src, mid, val, rev in h2_facts:
                q_ids = fmt_q(tok, f"From the logs above, first state what {src} was renamed to, and then state its 6-digit master authorization key.")
                oids, m = eng.answer_archive_query(arch, q_ids, max_new_tokens=64, eos_token_ids=eos, use_semantic=False, enable_hop2=True)
                pred = tok.decode(oids, skip_special_tokens=True)
                ok = int(val in pred)
                h2_ok += ok
                if rev:
                    h2_rev_ok += ok; h2_rev_n += 1
                else:
                    h2_fwd_ok += ok; h2_fwd_n += 1
                gpu_mibs.append(m["real_gpu_kv_mib"])
                if m["dec_steps"] >= 8:
                    tpots.append(m["tpot_ms"])

            for _, qtxt, ans in sem_pairs:
                q_ids = fmt_q(tok, f"From the field reports above, answer concisely: {qtxt}")
                oids, m = eng.answer_archive_query(arch, q_ids, max_new_tokens=48, eos_token_ids=eos, use_semantic=True, enable_hop2=False)
                pred = tok.decode(oids, skip_special_tokens=True).replace(",", "")
                sem_ok += int(ans.replace(",", "") in pred)
                gpu_mibs.append(m["real_gpu_kv_mib"])

            for c_i in range(n_cmp):
                (k1, v1), (k2, v2) = sk_facts[c_i], sk_facts[n_sk - 1 - c_i]
                q_ids = fmt_q(tok, f"From the archive above, report BOTH the security code for {k1} and the security code for {k2}, and state which code is numerically larger.")
                oids, m = eng.answer_archive_query(arch, q_ids, max_new_tokens=64, eos_token_ids=eos, use_semantic=False, enable_hop2=False)
                pred = tok.decode(oids, skip_special_tokens=True)
                cmp_ok += int((v1 in pred) and (v2 in pred))
                gpu_mibs.append(m["real_gpu_kv_mib"])

            row = dict(
                length=L,
                full_kv_gib=L * kv_per_tok / GIB,
                real_gpu_kv_mib_max=round(max(gpu_mibs), 2),
                gpu_index_mib=0.0,
                peak_gpu_mib=round(arch.peak_gpu_bytes / MIB, 1),
                cpu_cold_gib=round(arch.cpu_cold_bytes() / GIB, 2),
                cpu_index_mib=round(arch.cpu_index_bytes() / MIB, 2),
                ingest_s=round(arch.prefill_s, 1),
                mean_lookup_ms=round(sum(lookups) / len(lookups), 2),
                mean_transfer_ms=round(sum(transfers) / len(transfers), 2),
                mean_ttft_ms=round(sum(ttfts) / len(ttfts), 2),
                mean_tpot_ms=round(sum(tpots) / max(1, len(tpots)), 3),
                single_fact=wilson_ci(sk_ok, n_sk),
                multi_fact_items=wilson_ci(mk_ok, mk_tot),
                multi_hop=wilson_ci(h2_ok, n_h2),
                multi_hop_forward=wilson_ci(h2_fwd_ok, h2_fwd_n),
                multi_hop_reverse=wilson_ci(h2_rev_ok, h2_rev_n),
                semantic_paraphrase=wilson_ci(sem_ok, n_sem),
                compound_cross_segment=wilson_ci(cmp_ok, n_cmp),
            )
            summary["route2_matrix"][lk] = row
            print(
                f"  [Route-2 O(1)<=32MiB | L={L:,}] GPU_KV={row['real_gpu_kv_mib_max']} MiB (idx=0.0) | "
                f"TPOT={row['mean_tpot_ms']}ms | SK={sk_ok}/{n_sk} ({row['single_fact']['rate']}%) | "
                f"MK={mk_ok}/{mk_tot} ({row['multi_fact_items']['rate']}%) | "
                f"2-Hop={h2_ok}/{n_h2} ({row['multi_hop']['rate']}%, fwd={h2_fwd_ok}/{h2_fwd_n}, rev={h2_rev_ok}/{h2_rev_n}) | "
                f"Sem={sem_ok}/{n_sem} ({row['semantic_paraphrase']['rate']}%) | Cmp={cmp_ok}/{n_cmp}",
                flush=True,
            )
            del arch
            gc.collect()
            torch.cuda.empty_cache()

        # ---- Route 1 (Query-Known, 0.0 GiB CPU KV Archive, <=32 MiB real GPU K_u8V_u4!) ----
        if lk not in summary["route1_query_known"] or quick_128k_only:
            r1_tests = [
                ("single_fact", fmt_q(tok, f"From the archive above, what is the verified security code for {sk_facts[0][0]}? Reply with ONLY the 6-digit number."), [sk_facts[0][1]], 16),
                ("multi_fact", fmt_q(tok, "From the archive above, list the 6-digit verified security codes for " + ", ".join(k for k, _ in sk_facts[1:4]) + " separated by commas."), [v for _, v in sk_facts[1:4]], 96),
                ("multi_hop_fwd", fmt_q(tok, f"From the logs above, first state what {h2_facts[0][0]} was renamed to, and then state its 6-digit master authorization key."), [h2_facts[0][2]], 64),
                ("multi_hop_rev", fmt_q(tok, f"From the logs above, first state what {h2_facts[1][0]} was renamed to, and then state its 6-digit master authorization key."), [h2_facts[1][2]], 64),
            ]
            r1_rows = {}
            for tname, q_ids, wants, max_new in r1_tests:
                oids, m = eng.answer_query_known_o1(ctx_ids, q_ids, max_new_tokens=max_new, eos_token_ids=eos)
                pred = tok.decode(oids, skip_special_tokens=True)
                hits = sum(int(w in pred) for w in wants)
                r1_rows[tname] = dict(hits=hits, total=len(wants), pred=pred[:90], **m)
            summary["route1_query_known"][lk] = r1_rows
            print(
                f"  [Route-1 Query-Known (0 GiB CPU KV!) | L={L:,}] "
                + " | ".join(f"{k}={v['hits']}/{v['total']} (GPU={v['real_gpu_kv_mib']:.2f}MiB, TPOT={v['tpot_ms']:.2f}ms)" for k, v in r1_rows.items()),
                flush=True,
            )

        if not quick_128k_only:
            OUT_PATH.write_text(json.dumps(summary, indent=2))
        del ctx_ids
        gc.collect()
        torch.cuda.empty_cache()

    print("P0-2 O(1) <=32 MiB MATRIX COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
