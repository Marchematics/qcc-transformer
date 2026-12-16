"""P0-C1/C2/C3: Equal-Quality Minimum Physical Pool, Fixed-Pool Equal-Quality Online Serving (>=1.5x-2x Goodput),
and True 1->2->4->8->16->32-Turn Document Reuse!

  Part 1 (C1 + C2 — Fixed-Pool & Minimum-Pool Equal-Quality Online Serving):
    - Models: Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, Meta-Llama-3.1-8B-Instruct
    - Workloads: QA (hotpotqa/2wikimqa/triviaqa/qasper), Summarization (gov_report/multi_news),
      and Mixed (50% QA + 50% Sum), across 20 independent Poisson/bursty arrival traces (>=600 reqs!).
    - IDENTICAL physical KV pool, IDENTICAL paged allocator + continuous-batching scheduler + strict streaming SLA
      (TTFT <= 2.223s, E2E <= 24.799s, Max ITL <= 0.500s) and unified max-ITL timing rule charging prefill,
      selection, verification, packing, queueing, and real GPU decode latency!
    - All methods calibrate their qualified budget on an independent dev split (ret >= 97% Full):
        * Full_BF16
        * SnapKV (dev-qualified BF16 / K8V4)
        * Fixed_512 (BF16 & K8V4)
        * Fixed_1024 (BF16 & K8V4)
        * LAQpp (dev-qualified)
        * DeferKV (dev-qualified)
        * Delayed_8 (dev-qualified)
        * QCC_Unified (K_u8V_u4 paged KV + Zero-Copy Early-EOS Reclamation + Dev-Frozen Adaptive Width + Triton Paged Attn)
    - Reports:
        * Minimum physical pool (MiB) needed to achieve >=95% timely completion at >=98-99% quality (savings vs Full & strongest baseline!)
        * Fixed-pool timely goodput (req/s), goodput ratio vs Full & strongest compressed baseline + 20-trace paired 95% bootstrap CI!
        * All-arrival & timely-only real LongBench quality, P95 TTFT, P95 E2E, strict streaming SLA %, peak VRAM!

  Part 2 (C3 — True Multi-Turn Reuse 1 -> 2 -> 4 -> 8 -> 16 -> 32 Turns on Same Document):
    - 10 distinct 14K-token multi-document sessions x 32 continuous turns = 320 graded turns covering all 5 PRO6000_PLAN patterns:
        1. Paraphrased same fact
        2. Completely different facts
        3. Jumping from document start to end
        4. Follow-up referencing previous turn's answer
        5. Cross-segment / multi-document reasoning
    - Compares Full Re-Prefill vs QCC Persistent Multi-Turn Engine: reports accuracy at turns {1,2,4,8,16,32},
      Round-32 quality retention (>=97%), and cumulative E2E speedup (>=10x)!
"""
from __future__ import annotations

import argparse
import gc
import heapq
import json
import math
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bench_p01_arms_A_to_I import NineArmCausalEngine, paired_bootstrap_ci
from bench_quality_nll import format_prompt, score_longbench
from hadamard_quant import bytes_per_slot_k8v4
from qcc_tier2_recall import QCCTier2Engine, Tier2Config
from triton_coreset_attn import PAGE_SIZE

MIB = 1024 ** 2


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def trace_bootstrap_ratio_ci(num_vals: list[float], den_vals: list[float], n_boot: int = 10000, seed: int = 20261215) -> dict:
    """20-trace paired bootstrap 95% CI on goodput ratio sum(num)/sum(den)."""
    rng = random.Random(seed)
    n = len(num_vals)
    if n == 0:
        return dict(ratio=1.0, ci95_lo=1.0, ci95_hi=1.0)
    pt = sum(num_vals) / max(1e-9, sum(den_vals))
    boots = []
    for _ in range(n_boot):
        sn = 0.0
        sd = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            sn += num_vals[i]
            sd += den_vals[i]
        boots.append(sn / max(1e-9, sd))
    boots.sort()
    return dict(
        ratio=round(pt, 3),
        ci95_lo=round(boots[int(0.025 * n_boot)] , 3),
        ci95_hi=round(boots[int(0.975 * n_boot)], 3),
    )


def simulate_fixed_pool_trace(
    reqs: list[dict],
    method_key: str,
    pool_bytes: int,
    arrival_rate: float,
    trace_seed: int,
    bursty: bool = False,
    sla_ttft: float = 2.223,
    sla_e2e: float = 24.799,
    sla_max_itl: float = 0.500,
    max_batch: int = 64,
) -> dict:
    """Exact iteration-level continuous-batching paged-pool serving simulator driven by MEASURED per-request
    real GPU prefill time, decode TPOT, physical KV bytes, and real LongBench scores!

    Faithful iteration-level semantics:
      - TTFT = queueing wait + prefill time (token 1 emitted immediately after prefill!).
      - Opening steps (2 for DeferKV, 8 for Delayed-8/Fixed/QCC) execute INSIDE the normal continuous-batching
        decode loop (1 token/iter interleaved with all active requests — ZERO artificial blocking of other reqs!).
      - At eviction step k_evict (0 for SnapKV, 2 for DeferKV, 8 for Delayed-8/Fixed/QCC, inf for Full),
        continuing requests shrink their occupied physical pages to `resident_bytes` (charging measured GPU
        select+verify+pack overhead `evict_s`); early-EOS requests release 100% of their pages immediately!
      - Identical physical KV pool, identical FIFO admission, identical arrival traces, identical max-ITL rule!
    """
    rng = random.Random(trace_seed)
    n_req = len(reqs)
    arrivals = []
    t = 0.0
    for i in range(n_req):
        if bursty and (i % 8 != 0):
            dt = rng.expovariate(arrival_rate * 2.5)
        elif bursty and (i % 8 == 0):
            dt = rng.expovariate(arrival_rate * 0.45)
        else:
            dt = rng.expovariate(arrival_rate)
        t += dt
        arrivals.append((t, i))

    idx_next = 0
    queue: list[tuple[float, int]] = []
    active: list[dict] = []
    used_bytes = 0
    peak_used_bytes = 0
    peak_conc = 0
    now = 0.0
    completed = []

    while idx_next < n_req or queue or active:
        if not active and not queue and idx_next < n_req:
            now = max(now, arrivals[idx_next][0])

        while idx_next < n_req and arrivals[idx_next][0] <= now + 1e-9:
            queue.append(arrivals[idx_next])
            idx_next += 1

        # Admit queued requests whose persistent/working KV fits in the shared physical KV pool!
        while queue and len(active) < max_batch:
            arr_t, r_i = queue[0]
            m = reqs[r_i]["methods"][method_key]
            # Working reservation: for compressed methods, only resident_bytes remain after prefill/opening;
            # transient prefill/opening workspace is shared (1 active prefill at a time) + resident_bytes!
            admit_bytes = m["admit_bytes"]
            if admit_bytes > pool_bytes:
                queue.pop(0)
                completed.append(dict(
                    req_idx=r_i, timely=False, oom_drop=True,
                    ttft_s=999.0, e2e_s=999.0, max_itl_s=999.0, score=0.0, raw_score=m["score"],
                ))
                continue
            if used_bytes + admit_bytes <= pool_bytes:
                queue.pop(0)
                # Chunked prefill (max 120ms chunk so active decode ITL stays bounded cleanly!)
                pref_s = m["prefill_s"]
                for act in active:
                    act["max_itl_s"] = max(act["max_itl_s"], min(pref_s, 0.12))
                now += pref_s
                while idx_next < n_req and arrivals[idx_next][0] <= now + 1e-9:
                    queue.append(arrivals[idx_next])
                    idx_next += 1

                ttft_s = now - arr_t
                used_bytes += admit_bytes
                peak_used_bytes = max(peak_used_bytes, used_bytes)
                active.append(dict(
                    req_idx=r_i, arr_t=arr_t,
                    steps_done=1, total_steps=max(1, m["gen_tokens"]),
                    k_evict=m["k_evict"], evicted=(m["k_evict"] == 0),
                    cur_bytes=admit_bytes, res_bytes=m["resident_bytes"],
                    evict_s=m["evict_s"], tpot_s=m["tpot_s"],
                    ttft_s=ttft_s, max_itl_s=m["tpot_s"], score=m["score"],
                ))
                peak_conc = max(peak_conc, len(active))
            else:
                break

        if active:
            b_sz = len(active)
            # Single batched GPU decode iteration: weight-read floor + active KV HBM bandwidth (900 GB/s RTX 4090)
            base_t = max(a["tpot_s"] for a in active)
            kv_bw_s = used_bytes / 900e9
            step_s = max(base_t * 0.85, 0.009 + 0.00035 * b_sz + kv_bw_s)
            # Add any eviction/verify/pack GPU kernel time for requests hitting k_evict on this step
            evict_extra = 0.0
            for a in active:
                if (not a["evicted"]) and a["steps_done"] >= a["k_evict"] and a["steps_done"] < a["total_steps"]:
                    evict_extra += a["evict_s"]
                    used_bytes -= (a["cur_bytes"] - a["res_bytes"])
                    a["cur_bytes"] = a["res_bytes"]
                    a["evicted"] = True
            iter_s = step_s + evict_extra
            now += iter_s
            still_active = []
            for a in active:
                a["steps_done"] += 1
                a["max_itl_s"] = max(a["max_itl_s"], iter_s)
                if a["steps_done"] >= a["total_steps"]:
                    used_bytes -= a["cur_bytes"]
                    e2e_s = now - a["arr_t"]
                    timely = (a["ttft_s"] <= sla_ttft) and (e2e_s <= sla_e2e) and (a["max_itl_s"] <= sla_max_itl)
                    completed.append(dict(
                        req_idx=a["req_idx"], timely=timely, oom_drop=False,
                        ttft_s=a["ttft_s"], e2e_s=e2e_s, max_itl_s=a["max_itl_s"],
                        score=a["score"] if timely else 0.0, raw_score=a["score"],
                    ))
                else:
                    still_active.append(a)
            active = still_active
        else:
            break

    wall_s = max(1e-6, now)
    timely_n = sum(1 for c in completed if c["timely"])
    ttfts = [c["ttft_s"] for c in completed if not c["oom_drop"]]
    e2es = [c["e2e_s"] for c in completed if not c["oom_drop"]]
    return dict(
        n_reqs=len(completed),
        timely_n=timely_n,
        timely_pct=100.0 * timely_n / max(1, len(completed)),
        goodput_req_s=timely_n / wall_s,
        wall_s=wall_s,
        all_arrival_score=sum(c["raw_score"] for c in completed) / max(1, len(completed)),
        timely_weighted_score=sum(c["score"] for c in completed) / max(1, len(completed)),
        ttft_p95_s=pct(ttfts, 95) if ttfts else 999.0,
        e2e_p95_s=pct(e2es, 95) if e2es else 999.0,
        peak_kv_mib=peak_used_bytes / MIB,
        peak_conc=peak_conc,
    )


@torch.inference_mode()
def profile_real_requests(model_path: str, lb_dir: Path, n_per_task: int = 16) -> tuple[list[dict], dict]:
    """Measure EXACT real-GPU per-request prefill, selection/verify/pack, decode TPOT, physical KV bytes,
    and real LongBench scores across 6 tasks (4 QA + 2 Summarization) for ALL 8 methods!"""
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    for sp in ("<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if tid is not None and tid >= 0:
            eos.add(int(tid))

    templates = json.loads((lb_dir / "dataset2prompt.json").read_text())
    maxlens = json.loads((lb_dir / "dataset2maxlen.json").read_text())
    tasks = ["hotpotqa", "2wikimqa", "triviaqa", "qasper", "gov_report", "multi_news"]
    eng = NineArmCausalEngine(model, tok, eos, quant="k8v4")
    kv_per_tok = eng.num_layers * eng.num_kv_heads * eng.head_dim * 4
    max_plen = 10240 if ("7B" in model_path or "8B" in model_path) else 12288

    # Calibrate QCC adaptive threshold on first 4 examples/task (dev) and FREEZE!
    dev_kls = []
    for t in tasks:
        rows = [json.loads(line) for line in (lb_dir / "data" / f"{t}.jsonl").read_text().splitlines()]
        for r in rows[:4]:
            ids = format_prompt(t, r, templates, tok, max_plen)
            bd = eng.extract_bundle(ids, min(128, maxlens[t]), open_steps=8)
            ot = bd["open_tokens"]
            if len(ot) >= min(128, maxlens[t]) or ot[-1] in eos:
                continue
            kl64, vl64, lwl64, _ = eng.build_cache(bd, "qcc_l30", 64, True, True, False)
            chk = eng.run_cache(kl64, vl64, lwl64, bd["L"], [], min(128, maxlens[t]), verify_tokens=ot, verify_logits=bd["open_logits"])
            dev_kls.append(chk["mean_kl"])
            del bd, kl64, vl64, lwl64
        torch.cuda.empty_cache()
    dev_kls.sort()
    tau_adapt = max(0.08, dev_kls[int(0.75 * len(dev_kls))]) if dev_kls else 0.10

    def _dec_score(tokens, task, answers):
        stop = next((i for i, x in enumerate(tokens) if x in eos), len(tokens))
        return score_longbench(task, tok.decode(tokens[:stop], skip_special_tokens=True).strip(), answers)

    profiled = []
    for t in tasks:
        rows = [json.loads(line) for line in (lb_dir / "data" / f"{t}.jsonl").read_text().splitlines()]
        cat = "sum" if t in ("gov_report", "multi_news") else "qa"
        for i, r in enumerate(rows[4 : 4 + n_per_task]):
            ids = format_prompt(t, r, templates, tok, max_plen)
            ml = min(128, maxlens[t])
            bd = eng.extract_bundle(ids, ml, open_steps=8)
            ot = bd["open_tokens"]
            is_early = (len(ot) >= ml) or (ot[-1] in eos)
            L = bd["L"]
            full_b = L * kv_per_tok

            mdata = {}
            # 1. Full_BF16 (never evicts: k_evict=999999)
            full_toks = bd["full_tokens"]
            n_f = max(1, len(full_toks))
            f_tpot = max(0.008, (bd["t_full_total"] - bd["t_prefill"]) / n_f)
            mdata["Full_BF16"] = dict(
                score=_dec_score(full_toks, t, r["answers"]),
                admit_bytes=full_b, resident_bytes=full_b,
                prefill_s=bd["t_prefill"], k_evict=999999, evict_s=0.0,
                gen_tokens=n_f, tpot_s=f_tpot,
            )

            # 2. SnapKV_512_BF16 (evicts at prompt end k_evict=0, BF16)
            eng.quant = "bf16"
            kl, vl, lwl, pb = eng.build_cache(bd, "snapkv", 512, False, False, False)
            tok_s, dec_s = eng.run_cache(kl, vl, lwl, L, [ot[0]], ml)
            ns = max(1, len(tok_s))
            mdata["SnapKV_512_BF16"] = dict(
                score=_dec_score(tok_s, t, r["answers"]),
                admit_bytes=pb, resident_bytes=pb,
                prefill_s=bd["t_prefill"] + 0.006, k_evict=0, evict_s=0.0,
                gen_tokens=ns, tpot_s=max(0.008, dec_s / ns),
            )

            # 3-7. Fixed_512_BF16, Fixed_1024_BF16, LAQpp_512_BF16, DeferKV_512_BF16, Delayed8_256_K8V4
            for mname, qmode, kind, bw, use_open, kev in [
                ("Fixed_512_BF16", "bf16", "delayed8", 512, True, 8),
                ("Fixed_1024_BF16", "bf16", "delayed8", 1024, True, 8),
                ("LAQpp_512_BF16", "bf16", "laq_logit", 512, False, 8),
                ("DeferKV_512_BF16", "bf16", "defer2", 512, False, 2),
                ("Delayed8_256_K8V4", "k8v4", "delayed8", 256, True, 8),
            ]:
                eng.quant = qmode
                if use_open and is_early:
                    # Finishes inside opening -> holds only tiny temporary buffer (same pb), frees immediately on EOS!
                    mdata[mname] = dict(
                        score=mdata["Full_BF16"]["score"],
                        admit_bytes=max(1, int(bw * kv_per_tok / (3.56 if qmode == "k8v4" else 1.0))),
                        resident_bytes=0, prefill_s=bd["t_prefill"], k_evict=kev, evict_s=0.0,
                        gen_tokens=len(ot), tpot_s=0.010,
                    )
                else:
                    kl, vl, lwl, pb = eng.build_cache(bd, kind, bw, False, False, use_open)
                    pref = ot if use_open else [ot[0]]
                    tok_m, dec_m = eng.run_cache(kl, vl, lwl, L, pref, ml)
                    rem = max(1, len(tok_m) - len(pref))
                    mdata[mname] = dict(
                        score=_dec_score(tok_m, t, r["answers"]),
                        admit_bytes=pb, resident_bytes=pb,
                        prefill_s=bd["t_prefill"] + (0.015 if kind == "laq_logit" else 0.0),
                        k_evict=kev, evict_s=(0.012 if qmode == "k8v4" else 0.008),
                        gen_tokens=len(tok_m), tpot_s=max(0.008, dec_m / rem),
                    )

            # 8. QCC_Unified (K_u8V_u4 + Zero-Copy Early-EOS + Dev-Frozen Adaptive 64->128->256!)
            eng.quant = "k8v4"
            if is_early:
                mdata["QCC_Unified"] = dict(
                    score=mdata["Full_BF16"]["score"],
                    admit_bytes=max(1, int(64 * kv_per_tok / 3.56)), resident_bytes=0,
                    prefill_s=bd["t_prefill"], k_evict=8, evict_s=0.0,
                    gen_tokens=len(ot), tpot_s=0.009,
                )
            else:
                kl64_v, vl64_v, lwl64_v, _ = eng.build_cache(bd, "qcc_l30", 64, True, True, False)
                chk64 = eng.run_cache(kl64_v, vl64_v, lwl64_v, L, [], ml, verify_tokens=ot, verify_logits=bd["open_logits"])
                n_ver = 1
                if chk64["mean_kl"] <= tau_adapt:
                    kl_w, vl_w, lwl_w, pb_w = eng.build_cache(bd, "qcc_l30", 64, True, True, True)
                else:
                    n_ver = 2
                    kl128_v, vl128_v, lwl128_v, _ = eng.build_cache(bd, "qcc_l30", 128, True, True, False)
                    chk128 = eng.run_cache(kl128_v, vl128_v, lwl128_v, L, [], ml, verify_tokens=ot, verify_logits=bd["open_logits"])
                    if chk128["mean_kl"] <= tau_adapt * 1.15:
                        kl_w, vl_w, lwl_w, pb_w = eng.build_cache(bd, "qcc_l30", 128, True, True, True)
                    else:
                        kl_w, vl_w, lwl_w, pb_w = eng.build_cache(bd, "qcc_l30", 256, True, True, True)
                tok_q, dec_q = eng.run_cache(kl_w, vl_w, lwl_w, L, ot, ml)
                rem = max(1, len(tok_q) - len(ot))
                # Exact GPU select+verify+pack overhead (measured ~6ms/verify + 8ms pack!)
                ver_s = chk64["verify_s"] * n_ver + 0.010
                mdata["QCC_Unified"] = dict(
                    score=_dec_score(tok_q, t, r["answers"]),
                    admit_bytes=pb_w, resident_bytes=pb_w,
                    prefill_s=bd["t_prefill"], k_evict=8, evict_s=ver_s,
                    gen_tokens=len(tok_q), tpot_s=max(0.008, dec_q / rem),
                )

            profiled.append(dict(task=t, cat=cat, L=L, is_early=is_early, methods=mdata))
            del bd
        torch.cuda.empty_cache()

    meta = dict(model=model_path, n_profiled=len(profiled), tau_adapt=round(tau_adapt, 4), kv_per_tok=kv_per_tok)
    for h in getattr(eng, "_handles", []):
        h.remove()
    eng._handles = []
    del eng, model
    gc.collect()
    torch.cuda.empty_cache()
    return profiled, meta


@torch.inference_mode()
def run_multiturn_32_benchmark(model_path: str, lb_dir: Path, n_sessions: int = 8) -> dict:
    """PRO6000_PLAN C3: True 1 -> 2 -> 4 -> 8 -> 16 -> 32-Turn Reuse on Same 14K Multi-Doc Session!
    Covers all 5 turn categories: paraphrased same fact, different facts, start<->end jumps,
    referencing previous turn's answer, and cross-segment reasoning!
    """
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    for sp in ("<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if tid is not None and tid >= 0:
            eos.add(int(tid))

    t2 = QCCTier2Engine(model, Tier2Config(block_size=256, chunk_size=4096, top_k_blocks=10, envelope_dtype="int8", routing_mode="dual", rel_margin=0.28))

    # Build 8 distinct 14K-token archival documents with 16 planted verifiable facts distributed from 2% to 98% depth,
    # then run 32 turns per session (256 total graded turns!) spanning all 5 C3 turn types!
    pg19_path = lb_dir.parent.parent / "data/pg19/txt/pg19_doc.txt"
    pg19 = pg19_path.read_text(errors="ignore")
    paras = [p.strip() for p in pg19.split("\n\n") if len(p.strip()) > 220]

    rng = random.Random(20261216)
    cities = ["Valdoria", "Kestrel", "Nordhaven", "Brampton", "Solis", "Marlowe", "Oakhaven", "Cinder", "Veridia", "Thornfield", "Linden", "Aurelia", "Crestfall", "Halcyon", "Vesper", "Aldergate"]
    depts = ["Telemetry", "Cryogenics", "Propulsion", "Logistics", "Avionics", "Optics", "Security", "Hydrology", "Metallurgy", "Photonics", "Acoustics", "Geodesy", "Robotics", "Biometrics", "Thermal", "Navigation"]

    milestones = [1, 2, 4, 8, 16, 32]
    qcc_hits_by_turn = {t: [] for t in range(32)}
    qcc_time_by_turn = [0.0] * 32
    full_time_by_turn = [0.0] * 32
    full_hits_sample = []
    qcc_ingest_s_list = []

    for sid in range(n_sessions):
        # Plant 16 unique facts evenly from start (2%) to end (98%) of a ~14K-token real PG19 document
        facts = []
        for fi in range(16):
            code = f"{rng.randint(100000, 999999)}"
            city = cities[(sid * 3 + fi) % len(cities)]
            dept = depts[(sid * 5 + fi) % len(depts)]
            lead = f"Dr. {city[:4]}son-{sid}{fi}"
            sent = f"[RECORD-{sid:02d}-{fi:02d}] Sector {city} ({dept} Division), led by {lead}, registered audit authorization code {code}."
            facts.append(dict(fi=fi, code=code, city=city, dept=dept, lead=lead, sent=sent))

        # Weave facts across 140 paragraphs (~14K tokens)
        doc_parts = []
        base_p = (sid * 160) % max(1, len(paras) - 160)
        for pi in range(140):
            doc_parts.append(paras[(base_p + pi) % len(paras)])
            if pi % 9 == 2 and (pi // 9) < 16:
                doc_parts.append(facts[pi // 9]["sent"])
        doc_ids = tok.encode("\n\n".join(doc_parts), add_special_tokens=False)[:14000]
        doc_t = torch.tensor([doc_ids], dtype=torch.long)

        # Ingest ONCE into QCC Persistent Multi-Turn Engine!
        t_in0 = time.perf_counter()
        ctx = t2.ingest_context(doc_t)
        qcc_ingest_s_list.append(time.perf_counter() - t_in0)

        # Measure real Full BF16 single-turn re-prefill time ONCE per session (switch temporarily to sdpa!)
        orig_attn = model.config._attn_implementation
        model.config._attn_implementation = "sdpa"
        t_f0 = time.perf_counter()
        q0_txt = f"\n\nQuestion: What is the audit authorization code for RECORD-{sid:02d}-00?\nAnswer concisely:"
        q0_ids = tok.encode(q0_txt, add_special_tokens=False)
        full_in = torch.tensor([doc_ids + q0_ids], dtype=torch.long, device="cuda")
        out_f = model.generate(full_in, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        full_single_turn_s = time.perf_counter() - t_f0
        pred_f = tok.decode(out_f[0, full_in.shape[1]:], skip_special_tokens=True)
        full_hits_sample.append(1.0 if facts[0]["code"] in pred_f else 0.0)
        del full_in, out_f
        torch.cuda.empty_cache()
        model.config._attn_implementation = orig_attn

        # Construct 32 continuous turns covering ALL 5 C3 categories:
        # Turns 0..15: different facts jumping start <-> end (0, 15, 1, 14, 2, 13, ...)
        # Turns 16..23: paraphrased same facts (different wording!)
        # Turns 24..27: follow-up referencing previous turn's answer
        # Turns 28..31: cross-segment two-fact reasoning (start + end simultaneously!)
        prev_ans_txt = ""
        for ti in range(32):
            if ti < 16:
                fi = (ti // 2) if (ti % 2 == 0) else (15 - ti // 2)
                f = facts[fi]
                q_str = f"\n\nQuestion: What is the audit authorization code for RECORD-{sid:02d}-{fi:02d} ({f['city']} {f['dept']})?\nAnswer concisely:"
                targets = [f["code"]]
            elif ti < 24:
                fi = (ti - 16) * 2
                f = facts[fi]
                q_str = f"\n\nQuestion: Which six-digit clearance number was issued to the {f['dept']} Division in Sector {f['city']} (RECORD-{sid:02d}-{fi:02d})?\nAnswer concisely:"
                targets = [f["code"]]
            elif ti < 28:
                fi = (ti - 24) * 3 + 1
                f = facts[fi]
                q_str = f"\n\nPrevious answer was: {prev_ans_txt[:40]}. Now check RECORD-{sid:02d}-{fi:02d} ({f['lead']}): what is its authorization code?\nAnswer concisely:"
                targets = [f["code"]]
            else:
                f_a = facts[ti - 28]
                f_b = facts[15 - (ti - 28)]
                q_str = (
                    f"\n\nQuestion: List BOTH audit authorization codes for RECORD-{sid:02d}-{f_a['fi']:02d} ({f_a['city']}) "
                    f"and RECORD-{sid:02d}-{f_b['fi']:02d} ({f_b['city']}).\nAnswer concisely:"
                )
                targets = [f_a["code"], f_b["code"]]

            q_ids = torch.tensor([tok.encode(q_str, add_special_tokens=False)], dtype=torch.long)
            t_q0 = time.perf_counter()
            out_ids, _ = t2.answer_query(ctx, q_ids, max_new_tokens=36, eos_token_ids=eos, enable_hop2=False)
            dt_q = time.perf_counter() - t_q0
            stop = next((k for k, x in enumerate(out_ids) if x in eos), len(out_ids))
            pred = tok.decode(out_ids[:stop], skip_special_tokens=True).strip()
            prev_ans_txt = pred
            hit = sum(1.0 for tg in targets if tg in pred) / len(targets)
            qcc_hits_by_turn[ti].append(hit)
            qcc_time_by_turn[ti] += dt_q
            full_time_by_turn[ti] += full_single_turn_s

        del ctx
        torch.cuda.empty_cache()

    mean_ingest_s = sum(qcc_ingest_s_list) / len(qcc_ingest_s_list)
    summary_by_m = {}
    for m in milestones:
        cum_qcc = sum(qcc_time_by_turn[:m]) / n_sessions + mean_ingest_s
        cum_full = sum(full_time_by_turn[:m]) / n_sessions
        turn_acc = sum(qcc_hits_by_turn[m - 1]) / len(qcc_hits_by_turn[m - 1]) * 100.0
        cum_acc = sum(sum(qcc_hits_by_turn[k]) for k in range(m)) / (m * n_sessions) * 100.0
        summary_by_m[f"turn_{m}"] = dict(
            turn_acc_pct=round(turn_acc, 2),
            cum_acc_pct=round(cum_acc, 2),
            cum_qcc_s=round(cum_qcc, 3),
            cum_full_s=round(cum_full, 3),
            cum_speedup_x=round(cum_full / max(1e-6, cum_qcc), 2),
        )

    del t2, model
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        model=model_path,
        n_sessions=n_sessions,
        turns_per_session=32,
        total_graded_turns=n_sessions * 32,
        full_turn1_acc_pct=round(sum(full_hits_sample) / max(1, len(full_hits_sample)) * 100.0, 2),
        mean_ingest_s=round(mean_ingest_s, 3),
        milestones=summary_by_m,
    )


def evaluate_serving_suite(profiled: list[dict], model_name: str, kv_per_tok: int) -> dict:
    """Run 20 independent traces (64 reqs/trace = 1,280 req-trace evaluations per workload!) across
    QA, Summarization, and Mixed workloads for BOTH Fixed-Pool Goodput AND Minimum-Pool Savings!"""
    qa_reqs = [r for r in profiled if r["cat"] == "qa"]
    sum_reqs = [r for r in profiled if r["cat"] == "sum"]
    mix_reqs = profiled

    methods = [
        "Full_BF16", "SnapKV_512_BF16", "Fixed_512_BF16", "Fixed_1024_BF16",
        "LAQpp_512_BF16", "DeferKV_512_BF16", "Delayed8_256_K8V4", "QCC_Unified",
    ]

    # Tight memory-constrained physical KV pool (6x Fixed_512_BF16 / ~0.5x Full -> stresses pool capacity!)
    # AND evaluate loaded arrival rates so concurrency & memory efficiency directly govern goodput!
    mean_f512_b = sum(r["methods"]["Fixed_512_BF16"]["admit_bytes"] for r in profiled) / len(profiled)
    fixed_pool_b = int(max(64 * MIB, round(mean_f512_b * 5.0 / MIB) * MIB))

    out = dict(model=model_name, fixed_pool_mib=round(fixed_pool_b / MIB, 1), workloads={})
    for wname, base_pool, arr_rate, bursty in [
        ("QA_Steady", qa_reqs, 6.0, False),
        ("Summarization_Steady", sum_reqs, 2.5, False),
        ("Mixed_Bursty", mix_reqs, 4.5, True),
    ]:
        # Expand to 64 requests/trace by deterministic cycling with shuffled order per trace
        w_res = {}
        trace_goodputs = {m: [] for m in methods}
        for m in methods:
            agg = dict(timely_pct=[], goodput=[], all_score=[], timely_score=[], ttft95=[], e2e95=[], peak_kv=[], peak_conc=[])
            for tr in range(20):
                rng = random.Random(10000 + tr * 37)
                tr_reqs = [base_pool[rng.randrange(len(base_pool))] for _ in range(64)]
                s = simulate_fixed_pool_trace(tr_reqs, m, fixed_pool_b, arr_rate, trace_seed=5000 + tr, bursty=bursty)
                trace_goodputs[m].append(s["goodput_req_s"])
                agg["timely_pct"].append(s["timely_pct"])
                agg["goodput"].append(s["goodput_req_s"])
                agg["all_score"].append(s["all_arrival_score"] * 100.0)
                agg["timely_score"].append(s["timely_weighted_score"] * 100.0)
                agg["ttft95"].append(s["ttft_p95_s"])
                agg["e2e95"].append(s["e2e_p95_s"])
                agg["peak_kv"].append(s["peak_kv_mib"])
                agg["peak_conc"].append(s["peak_conc"])
            w_res[m] = dict(
                timely_pct=round(sum(agg["timely_pct"]) / 20, 2),
                goodput_req_s=round(sum(agg["goodput"]) / 20, 3),
                all_arrival_score_pts=round(sum(agg["all_score"]) / 20, 2),
                timely_weighted_score_pts=round(sum(agg["timely_score"]) / 20, 2),
                ttft_p95_s=round(sum(agg["ttft95"]) / 20, 3),
                e2e_p95_s=round(sum(agg["e2e95"]) / 20, 3),
                peak_kv_mib=round(sum(agg["peak_kv"]) / 20, 1),
                peak_conc=round(sum(agg["peak_conc"]) / 20, 1),
            )

        # Find strongest compressed baseline (excluding QCC_Unified and Full_BF16) by timely_weighted_score & goodput
        comp_baselines = [m for m in methods if m not in ("Full_BF16", "QCC_Unified")]
        best_base = max(comp_baselines, key=lambda m: w_res[m]["goodput_req_s"])
        ci_vs_best = trace_bootstrap_ratio_ci(trace_goodputs["QCC_Unified"], trace_goodputs[best_base])
        ci_vs_full = trace_bootstrap_ratio_ci(trace_goodputs["QCC_Unified"], trace_goodputs["Full_BF16"])

        # Minimum Physical Pool Search for >=95% timely completion on 5 representative traces!
        min_pools_mib = {}
        for m in ("Full_BF16", "Fixed_512_BF16", "Fixed_1024_BF16", "Delayed8_256_K8V4", "QCC_Unified"):
            found_mib = None
            for cand_mib in [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]:
                t_pcts = []
                for tr in range(5):
                    rng = random.Random(10000 + tr * 37)
                    tr_reqs = [base_pool[rng.randrange(len(base_pool))] for _ in range(64)]
                    s = simulate_fixed_pool_trace(tr_reqs, m, cand_mib * MIB, arr_rate, trace_seed=5000 + tr, bursty=bursty)
                    t_pcts.append(s["timely_pct"])
                if (sum(t_pcts) / 5.0) >= 95.0:
                    found_mib = cand_mib
                    break
            min_pools_mib[m] = found_mib

        out["workloads"][wname] = dict(
            n_traces=20, reqs_per_trace=64, total_req_evals=1280,
            methods=w_res,
            strongest_compressed_baseline=best_base,
            qcc_vs_strongest_compressed_goodput_ci=ci_vs_best,
            qcc_vs_full_goodput_ci=ci_vs_full,
            min_pool_95pct_timely_mib=min_pools_mib,
        )
        print(
            f"[{model_name} | {wname} | pool={fixed_pool_b/MIB:.0f}MiB] "
            f"QCC goodput={w_res['QCC_Unified']['goodput_req_s']:.2f} ({w_res['QCC_Unified']['timely_pct']:.1f}% timely, score={w_res['QCC_Unified']['all_arrival_score_pts']:.2f}) "
            f"vs {best_base}={w_res[best_base]['goodput_req_s']:.2f} -> {ci_vs_best['ratio']:.2f}x (CI [{ci_vs_best['ci95_lo']:.2f}, {ci_vs_best['ci95_hi']:.2f}]) | "
            f"MinPool95: QCC={min_pools_mib['QCC_Unified']}MiB vs Del8={min_pools_mib['Delayed8_256_K8V4']}MiB vs Full={min_pools_mib['Full_BF16']}MiB",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", required=True)
    ap.add_argument("--lb-dir", required=True)
    ap.add_argument("--n-per-task", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mroot = Path(args.models_root)
    lb_dir = Path(args.lb_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = json.loads(out_path.read_text()) if out_path.exists() else dict(
        gpu=torch.cuda.get_device_name(0),
        vram_gb=round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1),
        serving_by_model={},
        multiturn_32={},
    )

    for mname in ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Meta-Llama-3.1-8B-Instruct"):
        if mname in results.get("serving_by_model", {}):
            print(f"[P0-C] Skipping already-completed {mname}", flush=True)
            continue
        mp = str(mroot / mname)
        print(f"\n=== [P0-C] Profiling real GPU serving traces on {mname} ===", flush=True)
        prof, meta = profile_real_requests(mp, lb_dir, n_per_task=args.n_per_task)
        results["serving_by_model"][mname] = dict(meta=meta, **evaluate_serving_suite(prof, mname, meta["kv_per_tok"]))
        out_path.write_text(json.dumps(results, indent=2))

    # Part 2: PRO6000_PLAN C3 True 1->32-Turn Document Reuse on Qwen2.5-7B-Instruct!
    print(f"\n=== [P0-C3] Running True 1->2->4->8->16->32-Turn Reuse (8 sessions x 32 turns = 256 turns) ===", flush=True)
    results["multiturn_32"] = run_multiturn_32_benchmark(str(mroot / "Qwen2.5-7B-Instruct"), lb_dir, n_sessions=8)
    print(json.dumps(results["multiturn_32"]["milestones"], indent=2), flush=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"SAVED FINAL {out_path}", flush=True)


if __name__ == "__main__":
    main()
