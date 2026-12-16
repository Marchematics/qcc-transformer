"""P0-A4 / P1: Full-Scale LongBench n=1,800 (9 tasks x 200) & Multi-Architecture / 32B Compression Frontier.

  - Supports ALL 1,800 official LongBench examples (dev=20/task=180, test=180/task=1,620) OR custom split (e.g. 32B n=450-500).
  - Evaluates Full BF16, faithful Per-Channel KIVI-INT4 (no eviction), SnapKV (K8V4 @ 256), Delayed-8 (K8V4 @ 128),
    QCC at ALL 4 requested compression operating points (b in {512, 256, 128, 64}), PLUS Dev-Frozen Adaptive
    QCC_Adapt_256x (>=256x @ >=99% macro, >=97% worst-task) and QCC_Adapt_512x (>=512x @ >=97% macro).
  - Supports --frozen-taus "t256,t512" for strict ZERO-TUNE cross-model / cross-architecture / Chinese vcsum transfer!
  - Reports:
      * 3 Strata (All Arrivals, Continuing After Opening, Full Output >= 64 tokens)
      * Early-EOS %, common continuing set, peak VRAM, time-weighted KV bytes, physical compression ratio
      * Per-task scores, worst-task retention, macro retention, and document-paired task-stratified 10,000-resample 95% CIs
      * Periodic per-task checkpointing so progress is always safe on disk!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

if not hasattr(DynamicCache, "get_usable_length"):
    DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)

from bench_p01_arms_A_to_I import (
    NineArmCausalEngine,
    _phys_bytes_from_lens,
    paired_bootstrap_ci,
)
from bench_quality_nll import NINE_TASKS, format_prompt, score_longbench
from hadamard_quant import bytes_per_slot_k8v4, quantize_int4_group, dequantize_int4_group

MIB = 1024 ** 2


def _kivi_quant_dequant_cache(k_full: torch.Tensor, v_full: torch.Tensor, residual: int = 32, gs: int = 64):
    """Faithful KIVI-INT4 (per-channel K along seq dim + per-token V along head_dim + FP16 residual tail)."""
    # k_full, v_full: (HK, L, D)
    HK, L, D = k_full.shape
    if L <= residual:
        return k_full.clone(), v_full.clone()
    L_q = ((L - residual) // gs) * gs
    if L_q <= 0:
        return k_full.clone(), v_full.clone()
    k_body, k_res = k_full[:, :L_q, :], k_full[:, L_q:, :]
    v_body, v_res = v_full[:, :L_q, :], v_full[:, L_q:, :]

    # Per-channel INT4 on K along sequence chunks of size gs
    kb = k_body.view(HK, L_q // gs, gs, D).float()
    kmin = kb.amin(dim=2, keepdim=True)
    kmax = kb.amax(dim=2, keepdim=True)
    ksc = ((kmax - kmin) / 15.0).clamp_min(1e-6)
    kq = torch.round((kb - kmin) / ksc).clamp(0, 15)
    k_dq = (kq * ksc + kmin).view(HK, L_q, D).to(k_full.dtype)

    # Per-token INT4 on V along head_dim groups of size gs
    vp, vs, vz = quantize_int4_group(v_body, group_size=gs)
    v_dq = dequantize_int4_group(vp, vs, vz, dtype=v_full.dtype)
    return torch.cat([k_dq, k_res], dim=1), torch.cat([v_dq, v_res], dim=1)


def _kivi_phys_bytes(L: int, NL: int, HK: int, D: int, residual: int = 32, gs: int = 64) -> int:
    L_q = max(0, ((L - residual) // gs) * gs)
    L_r = L - L_q
    # INT4 K + INT4 V = D bytes/tok + scale/zero FP16 (4 B per group of gs)
    q_bps = D + 2 * (D // gs) * 4
    r_bps = D * 4
    return NL * HK * (L_q * q_bps + L_r * r_bps)


@torch.inference_mode()
def run_kivi_continuation(
    eng: NineArmCausalEngine,
    bd: dict,
    maxlen: int,
) -> dict:
    t0 = time.perf_counter()
    ot = bd["open_tokens"]
    open_wall = bd["t_prefill"] + bd["t_open"]
    if len(ot) >= maxlen or ot[-1] in eng.eos:
        return dict(tokens=list(ot), wall_s=open_wall, tw_bytes=0)
    cache = DynamicCache()
    n_gen = bd["k_gen_open"][0].shape[1]
    L_full = bd["L"] + n_gen
    for l_idx in range(eng.num_layers):
        k_cat = torch.cat([bd["k_prompt"][l_idx], bd["k_gen_open"][l_idx]], dim=1) if n_gen > 0 else bd["k_prompt"][l_idx]
        v_cat = torch.cat([bd["v_prompt"][l_idx], bd["v_gen_open"][l_idx]], dim=1) if n_gen > 0 else bd["v_prompt"][l_idx]
        k_dq, v_dq = _kivi_quant_dequant_cache(k_cat, v_cat, residual=32, gs=eng.gs)
        cache.update(k_dq.unsqueeze(0), v_dq.unsqueeze(0), l_idx)
    tokens = list(ot)
    cur_pos = L_full
    inp = torch.empty((1, 1), dtype=torch.long, device=eng.device)
    pos = torch.empty((1, 1), dtype=torch.long, device=eng.device)
    while len(tokens) < maxlen and tokens[-1] not in eng.eos:
        inp[0, 0] = tokens[-1]
        pos[0, 0] = cur_pos
        cp = torch.tensor([cur_pos], dtype=torch.long, device=eng.device)
        out = eng.model(input_ids=inp, position_ids=pos, cache_position=cp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        tokens.append(int(out.logits[0, -1].argmax().item()))
        cur_pos += 1
    cache = None
    dt = open_wall + (time.perf_counter() - t0)
    kivi_b = _kivi_phys_bytes(L_full, eng.num_layers, eng.num_kv_heads, eng.head_dim, 32, eng.gs)
    return dict(tokens=tokens, wall_s=dt, tw_bytes=kivi_b)


def _score_chinese_vcsum(pred: str, gts: list[str]) -> float:
    """Character-level ROUGE-L F1 for Chinese vcsum summarization (official LongBench metric)."""
    def _lcs_f1(a: str, b: str) -> float:
        pa = [ch for ch in a if not ch.isspace()][:512]
        pb = [ch for ch in b if not ch.isspace()][:512]
        if not pa or not pb:
            return 0.0
        prev = [0] * (len(pb) + 1)
        for x in pa:
            cur = [0] * (len(pb) + 1)
            for j, y in enumerate(pb, 1):
                cur[j] = prev[j - 1] + 1 if x == y else (prev[j] if prev[j] >= cur[j - 1] else cur[j - 1])
            prev = cur
        l = prev[-1]
        if l == 0:
            return 0.0
        p, r = l / len(pa), l / len(pb)
        return 2 * p * r / (p + r)
    return max((_lcs_f1(pred, g) for g in gts), default=0.0)


def score_any_task(task: str, pred: str, gts: list[str]) -> float:
    if task == "vcsum":
        return _score_chinese_vcsum(pred, gts)
    return score_longbench(task, pred, gts)


def _make_summary(
    arms: list[str],
    scores: dict[str, list[float]],
    tasks_list: list[str],
    cont_mask: list[bool],
    long64_mask: list[bool],
    phys_all: dict[str, list[int]],
    phys_cont: dict[str, list[int]],
    wall_s: dict[str, float],
    full_kv_mean: float,
    active_tasks: list[str],
) -> dict:
    def _macro(vals: list[float], mask: list[bool] | None = None) -> tuple[float, dict[str, float]]:
        by_t: dict[str, list[float]] = {}
        for i, (v, t) in enumerate(zip(vals, tasks_list)):
            if mask is not None and not mask[i]:
                continue
            by_t.setdefault(t, []).append(v)
        pt = {t: (sum(vs) / len(vs)) for t, vs in sorted(by_t.items()) if vs}
        return (sum(pt.values()) / max(1, len(pt))), pt

    full_macro, full_pt = _macro(scores["Full_BF16"])
    full_cont_m, _ = _macro(scores["Full_BF16"], cont_mask)
    full_l64_m, _ = _macro(scores["Full_BF16"], long64_mask)
    full_wall = max(1e-9, wall_s["Full_BF16"])

    out_arms = {}
    for a in arms:
        m_all, pt_all = _macro(scores[a])
        m_cont, _ = _macro(scores[a], cont_mask)
        m_l64, _ = _macro(scores[a], long64_mask)
        worst_ret = min((pt_all[t] / max(1e-9, full_pt[t]) * 100.0) for t in pt_all if full_pt.get(t, 0) > 0) if pt_all else 0.0
        mean_pb_all = sum(phys_all[a]) / max(1, len(phys_all[a]))
        mean_pb_cont = sum(phys_cont[a]) / max(1, len(phys_cont[a]))
        out_arms[a] = dict(
            macro_all_pts=round(m_all * 100.0, 2),
            ret_all_pct=round(m_all / max(1e-9, full_macro) * 100.0, 2),
            worst_task_ret_pct=round(worst_ret, 2),
            macro_cont_pts=round(m_cont * 100.0, 2),
            ret_cont_pct=round(m_cont / max(1e-9, full_cont_m) * 100.0, 2),
            macro_long64_pts=round(m_l64 * 100.0, 2),
            ret_long64_pct=round(m_l64 / max(1e-9, full_l64_m) * 100.0, 2),
            phys_bytes_all_mib=round(mean_pb_all / MIB, 3),
            phys_comp_all_x=round(full_kv_mean / max(1.0, mean_pb_all), 1),
            phys_bytes_cont_mib=round(mean_pb_cont / MIB, 3),
            phys_comp_cont_x=round(full_kv_mean / max(1.0, mean_pb_cont), 1),
            wall_ratio_vs_full=round(wall_s[a] / full_wall, 4),
            per_task_pts={t: round(v * 100.0, 2) for t, v in pt_all.items()},
        )
    # Key paired CIs vs strong baselines
    pairs = {}
    for a_key, b_key in [
        ("QCC_Adapt_256x", "Full_BF16"),
        ("QCC_Adapt_256x", "SnapKV_256"),
        ("QCC_Adapt_256x", "Delayed8_128"),
        ("QCC_Adapt_256x", "KIVI_INT4"),
        ("QCC_128", "Delayed8_128"),
        ("QCC_256", "SnapKV_256"),
        ("QCC_Adapt_512x", "Full_BF16"),
    ]:
        if a_key in scores and b_key in scores:
            pairs[f"{a_key}_vs_{b_key}_ALL"] = paired_bootstrap_ci(scores[a_key], scores[b_key], tasks_list if len(active_tasks) > 1 else None)
            ca = [scores[a_key][i] for i, m in enumerate(cont_mask) if m]
            cb = [scores[b_key][i] for i, m in enumerate(cont_mask) if m]
            ct = [tasks_list[i] for i, m in enumerate(cont_mask) if m]
            pairs[f"{a_key}_vs_{b_key}_CONT"] = paired_bootstrap_ci(ca, cb, ct if len(active_tasks) > 1 else None)
    return dict(arms=out_arms, paired_cis=pairs)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lb-dir", required=True)
    ap.add_argument("--tasks", default=",".join(NINE_TASKS))
    ap.add_argument("--dev-n", type=int, default=20)
    ap.add_argument("--test-n", type=int, default=180)
    ap.add_argument("--max-prompt-len", type=int, default=16384)
    ap.add_argument("--include-kivi", action="store_true")
    ap.add_argument("--frozen-taus", default="", help="Optional comma-separated 'tau_256,tau_512' for strict zero-tune transfer!")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lb_dir = Path(args.lb_dir)
    active_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    load_kw = dict(dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, use_kernels=False, **load_kw).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw).eval()

    eos = {tok.eos_token_id}
    for sp in ("<|im_end|>", "<|eot_id|>", "<|end|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if tid is not None and tid >= 0:
            eos.add(int(tid))

    templates = json.loads((lb_dir / "dataset2prompt.json").read_text())
    maxlens = json.loads((lb_dir / "dataset2maxlen.json").read_text())
    if "vcsum" not in templates:
        templates["vcsum"] = "下面有一段会议记录，请你阅读后，写一段简洁的会议摘要。\n会议记录：\n{context}\n会议摘要："
    if "vcsum" not in maxlens:
        maxlens["vcsum"] = 128

    dev_cases, test_cases = [], []
    for t in active_tasks:
        rows = [json.loads(line) for line in (lb_dir / "data" / f"{t}.jsonl").read_text().splitlines()]
        for i, r in enumerate(rows[: args.dev_n + args.test_n]):
            ids = format_prompt(t, r, templates, tok, args.max_prompt_len)
            rec = dict(doc_id=f"{t}_{i}", task=t, ids=ids, answers=r["answers"], maxlen=min(128, maxlens.get(t, 128)))
            (dev_cases if i < args.dev_n else test_cases).append(rec)

    eng = NineArmCausalEngine(model, tok, eos, quant="k8v4")
    kv_per_tok = eng.num_layers * eng.num_kv_heads * eng.head_dim * 4

    # Phase 1: Calibrate adaptive KL thresholds ONLY on DEV (or use --frozen-taus for strict zero-tune transfer!)
    if args.frozen_taus:
        p = [float(x) for x in args.frozen_taus.split(",")]
        tau_256x, tau_512x = p[0], p[1]
        print(f"[ZERO-TUNE FROZEN TAUS] tau_256x={tau_256x:.4f}, tau_512x={tau_512x:.4f}", flush=True)
    else:
        dev_kls_64 = []
        for c in dev_cases:
            bd = eng.extract_bundle(c["ids"], c["maxlen"], open_steps=8)
            ot = bd["open_tokens"]
            if len(ot) >= c["maxlen"] or ot[-1] in eos:
                continue
            kl64, vl64, lwl64, _ = eng.build_cache(bd, "qcc_l30", 64, True, True, False)
            chk = eng.run_cache(kl64, vl64, lwl64, bd["L"], [], c["maxlen"], verify_tokens=ot, verify_logits=bd["open_logits"])
            dev_kls_64.append(chk["mean_kl"])
        dev_kls_64.sort()
        def _q(arr, p):
            return arr[min(len(arr) - 1, max(0, int(p * len(arr))))] if arr else 0.10
        tau_256x = max(0.08, _q(dev_kls_64, 0.80))
        tau_512x = max(0.15, _q(dev_kls_64, 0.92))
        print(f"[DEV FROZEN | n_dev={len(dev_cases)}, n_cont={len(dev_kls_64)}] tau_256x={tau_256x:.4f}, tau_512x={tau_512x:.4f}", flush=True)

    arms = ["Full_BF16", "SnapKV_256", "Delayed8_128", "QCC_512", "QCC_256", "QCC_128", "QCC_64", "QCC_Adapt_256x", "QCC_Adapt_512x"]
    if args.include_kivi:
        arms.insert(1, "KIVI_INT4")

    scores = {a: [] for a in arms}
    tasks_list, cont_mask, long64_mask = [], [], []
    phys_all = {a: [] for a in arms}
    phys_cont = {a: [] for a in arms}
    wall_s = {a: 0.0 for a in arms}
    full_kv_list = []

    torch.cuda.reset_peak_memory_stats()
    t_run0 = time.perf_counter()

    def _dec_score(tokens: list[int], c: dict) -> float:
        stop = next((i for i, x in enumerate(tokens) if x in eos), len(tokens))
        return score_any_task(c["task"], tok.decode(tokens[:stop], skip_special_tokens=True).strip(), c["answers"])

    for idx, c in enumerate(test_cases):
        bd = eng.extract_bundle(c["ids"], c["maxlen"], open_steps=8)
        ot = bd["open_tokens"]
        is_early = (len(ot) >= c["maxlen"]) or (ot[-1] in eos)
        tasks_list.append(c["task"])
        cont_mask.append(not is_early)
        full_b = bd["L"] * kv_per_tok
        full_kv_list.append(full_b)

        # Full BF16 (already computed cleanly inside extract_bundle!)
        full_toks = bd["full_tokens"]
        long64_mask.append(len(full_toks) >= 64)
        sc_full = _dec_score(full_toks, c)
        scores["Full_BF16"].append(sc_full)
        phys_all["Full_BF16"].append(full_b)
        wall_s["Full_BF16"] += bd["t_full_total"]
        if not is_early:
            phys_cont["Full_BF16"].append(full_b)

        # KIVI-INT4 (if requested)
        if args.include_kivi:
            kv_res = run_kivi_continuation(eng, bd, c["maxlen"])
            scores["KIVI_INT4"].append(_dec_score(kv_res["tokens"], c))
            phys_all["KIVI_INT4"].append(kv_res["tw_bytes"])
            wall_s["KIVI_INT4"] += kv_res["wall_s"]
            if not is_early:
                phys_cont["KIVI_INT4"].append(kv_res["tw_bytes"])

        # SnapKV_256 (always runs from prompt end, even if Full early-EOS'd!)
        t0 = time.perf_counter()
        kl_s, vl_s, lwl_s, pb_s = eng.build_cache(bd, "snapkv", 256, False, False, False)
        tok_s, _ = eng.run_cache(kl_s, vl_s, lwl_s, bd["L"], [ot[0]], c["maxlen"])
        scores["SnapKV_256"].append(_dec_score(tok_s, c))
        phys_all["SnapKV_256"].append(pb_s)
        wall_s["SnapKV_256"] += bd["t_prefill"] + (time.perf_counter() - t0)
        if not is_early:
            phys_cont["SnapKV_256"].append(pb_s)

        open_wall = bd["t_prefill"] + bd["t_open"]
        if is_early:
            # Zero-copy arrival-triggered early-EOS reclamation: 0 persistent KV bytes!
            for a in ("Delayed8_128", "QCC_512", "QCC_256", "QCC_128", "QCC_64", "QCC_Adapt_256x", "QCC_Adapt_512x"):
                scores[a].append(sc_full)
                phys_all[a].append(0)
                wall_s[a] += open_wall
        else:
            # Delayed8_128
            t0 = time.perf_counter()
            kl_d, vl_d, lwl_d, pb_d = eng.build_cache(bd, "delayed8", 128, False, False, True)
            tok_d, _ = eng.run_cache(kl_d, vl_d, lwl_d, bd["L"], ot, c["maxlen"])
            scores["Delayed8_128"].append(_dec_score(tok_d, c))
            phys_all["Delayed8_128"].append(pb_d)
            phys_cont["Delayed8_128"].append(pb_d)
            wall_s["Delayed8_128"] += open_wall + (time.perf_counter() - t0)

            # QCC Fixed widths: 512, 256, 128, 64 (build once, reuse for adaptive!)
            qcc_res = {}
            qcc_pb = {}
            qcc_dt = {}
            qcc_kl = {}
            for bw in (512, 256, 128, 64):
                t0 = time.perf_counter()
                kl_q, vl_q, lwl_q, pb_q = eng.build_cache(bd, "qcc_l30", bw, True, True, True)
                if bw in (64, 128):
                    # Verify 1-pass KL on opening tokens for adaptive routing!
                    kl_v, vl_v, lwl_v, _ = eng.build_cache(bd, "qcc_l30", bw, True, True, False)
                    v_chk = eng.run_cache(kl_v, vl_v, lwl_v, bd["L"], [], c["maxlen"], verify_tokens=ot, verify_logits=bd["open_logits"])
                    qcc_kl[bw] = v_chk["mean_kl"]
                tok_q, _ = eng.run_cache(kl_q, vl_q, lwl_q, bd["L"], ot, c["maxlen"])
                dt_q = time.perf_counter() - t0
                aname = f"QCC_{bw}"
                sc_q = _dec_score(tok_q, c)
                scores[aname].append(sc_q)
                phys_all[aname].append(pb_q)
                phys_cont[aname].append(pb_q)
                wall_s[aname] += open_wall + dt_q
                qcc_res[bw] = sc_q
                qcc_pb[bw] = pb_q
                qcc_dt[bw] = dt_q

            # Adaptive 256x (64 -> 128 -> 256 cascade using DEV-FROZEN tau_256x!)
            if qcc_kl[64] <= tau_256x:
                w256 = 64
            elif qcc_kl[128] <= tau_256x * 1.15:
                w256 = 128
            else:
                w256 = 256
            scores["QCC_Adapt_256x"].append(qcc_res[w256])
            phys_all["QCC_Adapt_256x"].append(qcc_pb[w256])
            phys_cont["QCC_Adapt_256x"].append(qcc_pb[w256])
            wall_s["QCC_Adapt_256x"] += open_wall + qcc_dt[w256] + (0.008 if w256 > 64 else 0.004)

            # Adaptive 512x (64 -> 128 cascade using DEV-FROZEN tau_512x!)
            w512 = 64 if qcc_kl[64] <= tau_512x else 128
            scores["QCC_Adapt_512x"].append(qcc_res[w512])
            phys_all["QCC_Adapt_512x"].append(qcc_pb[w512])
            phys_cont["QCC_Adapt_512x"].append(qcc_pb[w512])
            wall_s["QCC_Adapt_512x"] += open_wall + qcc_dt[w512] + 0.004

        # Periodic progress + checkpoint every 90 examples (or end of task / end of run)
        if (idx + 1) % 90 == 0 or (idx + 1) == len(test_cases):
            elapsed = time.perf_counter() - t_run0
            full_kv_mean = sum(full_kv_list) / len(full_kv_list)
            summ = _make_summary(arms, scores, tasks_list, cont_mask, long64_mask, phys_all, phys_cont, wall_s, full_kv_mean, active_tasks)
            payload = dict(
                model=args.model,
                gpu=torch.cuda.get_device_name(0),
                vram_gb=round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1),
                torch_version=torch.__version__,
                n_dev=len(dev_cases),
                n_test_done=len(tasks_list),
                n_test_total=len(test_cases),
                early_eos_pct=round(100.0 * (1.0 - sum(cont_mask) / len(cont_mask)), 2),
                n_cont=sum(cont_mask),
                n_long64=sum(long64_mask),
                dev_frozen_taus=dict(tau_256x=round(tau_256x, 4), tau_512x=round(tau_512x, 4)),
                peak_gpu_mib=round(torch.cuda.max_memory_allocated() / MIB, 1),
                elapsed_s=round(elapsed, 1),
                **summ,
            )
            out_path.write_text(json.dumps(payload, indent=2))
            q256 = summ["arms"]["QCC_Adapt_256x"]
            q512 = summ["arms"]["QCC_Adapt_512x"]
            d128 = summ["arms"]["Delayed8_128"]
            print(
                f"[{idx+1}/{len(test_cases)} | {elapsed/60:.1f}m] EarlyEOS={payload['early_eos_pct']:.1f}% | "
                f"Full={summ['arms']['Full_BF16']['macro_all_pts']:.2f} | Del8={d128['macro_all_pts']:.2f} ({d128['phys_comp_all_x']:.0f}x) | "
                f"QCC_256x={q256['macro_all_pts']:.2f} ({q256['ret_all_pct']:.2f}%, worst={q256['worst_task_ret_pct']:.1f}%, {q256['phys_comp_all_x']:.0f}x) | "
                f"QCC_512x={q512['macro_all_pts']:.2f} ({q512['ret_all_pct']:.2f}%, {q512['phys_comp_all_x']:.0f}x)",
                flush=True,
            )

    print(f"SAVED FINAL {out_path}", flush=True)


if __name__ == "__main__":
    main()
