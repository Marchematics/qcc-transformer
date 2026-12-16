"""Suite 1: Unified General Quality (LongBench 9-task), Query-Agnostic Multi-Query Reuse,
and 128K PG19 NLL on GPU 0 using ONE frozen QCC-Unified implementation (zero task switches).
"""
from __future__ import annotations

import json
import math
import os
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from qcc_unified import QCCConfig, QCCUnifiedEngine

CACHE_DIR = Path(os.environ.get("QCC_WORK_DIR", ".")) / "cache"
DATA_DIR = Path(os.environ.get("QCC_WORK_DIR", ".")) / "data"
NINE_TASKS = [
    "hotpotqa",
    "2wikimqa",
    "qasper",
    "narrativeqa",
    "gov_report",
    "multi_news",
    "samsum",
    "triviaqa",
    "passage_retrieval_en",
]


def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _qa_f1(pred: str, gt: str) -> float:
    pt = _normalize(pred).split()
    gt_t = _normalize(gt).split()
    if not pt or not gt_t:
        return float(pt == gt_t)
    common = sum((Counter(pt) & Counter(gt_t)).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(gt_t)
    return 2 * p * r / (p + r)


def _rouge_l(pred: str, gt: str) -> float:
    pt = _normalize(pred).split()
    gt_t = _normalize(gt).split()
    if not pt or not gt_t:
        return 0.0
    # Fast LCS via DP on bounded token length
    pt = pt[:512]
    gt_t = gt_t[:512]
    prev = [0] * (len(gt_t) + 1)
    for a in pt:
        cur = [0] * (len(gt_t) + 1)
        for j, b in enumerate(gt_t, 1):
            cur[j] = prev[j - 1] + 1 if a == b else (prev[j] if prev[j] >= cur[j - 1] else cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p = lcs / len(pt)
    r = lcs / len(gt_t)
    return 2 * p * r / (p + r)


def _retrieval_score(pred: str, gt: str) -> float:
    m_gt = re.findall(r"Paragraph\s+(\d+)", gt)
    if not m_gt:
        return _qa_f1(pred, gt)
    nums = re.findall(r"\d+", pred)
    if not nums:
        return 0.0
    target = m_gt[0]
    matches = sum(1 for n in nums if n == target)
    return matches / len(nums)


def score_longbench(task: str, pred: str, answers: list[str]) -> float:
    pred = pred.strip()
    if task in ("triviaqa", "samsum"):
        pred = pred.lstrip("\n").split("\n")[0]
    fn = {
        "hotpotqa": _qa_f1,
        "2wikimqa": _qa_f1,
        "qasper": _qa_f1,
        "narrativeqa": _qa_f1,
        "triviaqa": _qa_f1,
        "gov_report": _rouge_l,
        "multi_news": _rouge_l,
        "samsum": _rouge_l,
        "passage_retrieval_en": _retrieval_score,
    }[task]
    return max((fn(pred, a) for a in answers), default=0.0)


def format_prompt(task: str, row: dict, templates: dict, tok, max_input: int) -> torch.Tensor:
    text = templates[task].format(**row)
    # Use native instruct chat template when available (matches official Qwen2.5/Llama-3 LongBench eval)
    if task not in ("triviaqa", "samsum") and hasattr(tok, "apply_chat_template") and tok.chat_template:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, truncation=False, return_tensors="pt").input_ids
    if ids.shape[1] > max_input:
        half = max_input // 2
        ids = torch.cat([ids[:, :half], ids[:, -(max_input - half) :]], dim=1)
    return ids


@torch.inference_mode()
def run_full_greedy(model, input_ids: torch.Tensor, max_new: int, eos_ids: set[int]) -> tuple[list[int], float]:
    """Exact BF16 Full-KV baseline using native PyTorch SDPA."""
    orig_impl = model.config._attn_implementation
    model.config._attn_implementation = "sdpa"
    try:
        cache = DynamicCache()
        ids = input_ids.to(model.device)
        L = ids.shape[1]
        chunk = 2048
        logits = None
        for s in range(0, L, chunk):
            e = min(L, s + chunk)
            out = model(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits
        tok = int(logits[0, -1].argmax().item())
        out_ids = [tok]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while len(out_ids) < max_new and out_ids[-1] not in eos_ids:
            nxt_in = torch.tensor([[out_ids[-1]]], device=model.device, dtype=torch.long)
            out = model(input_ids=nxt_in, past_key_values=cache, use_cache=True, logits_to_keep=1)
            out_ids.append(int(out.logits[0, -1].argmax().item()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        cache = None
        return out_ids, dt
    finally:
        model.config._attn_implementation = orig_impl


@torch.inference_mode()
def run_full_nll(model, prefix_ids: torch.Tensor, suffix_ids: torch.Tensor) -> float:
    orig_impl = model.config._attn_implementation
    model.config._attn_implementation = "sdpa"
    try:
        cache = DynamicCache()
        p = prefix_ids.to(model.device)
        s = suffix_ids.to(model.device)
        for i in range(0, p.shape[1], 2048):
            model(input_ids=p[:, i : min(p.shape[1], i + 2048)], past_key_values=cache, use_cache=True, logits_to_keep=1)
        out = model(input_ids=s[:, :-1], past_key_values=cache, use_cache=True)
        logits = out.logits[0].float()
        targets = s[0, 1:]
        nll = (torch.logsumexp(logits, dim=-1) - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).mean().item()
        cache = None
        return float(nll)
    finally:
        model.config._attn_implementation = orig_impl


def bench_longbench(model_name: str, budgets: list[int], per_task: int = 8, max_input: int = 16384):
    path = CACHE_DIR / "models" / model_name
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    eos = {tok.eos_token_id}
    for extra in ("<|eot_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            eos.add(tid)

    templates = json.loads((CACHE_DIR / "longbench/dataset2prompt.json").read_text())
    maxlens = json.loads((CACHE_DIR / "longbench/dataset2maxlen.json").read_text())

    # Load identical unpadded cases per task
    cases = []
    for task in NINE_TASKS:
        rows = [json.loads(line) for line in (CACHE_DIR / "longbench/data" / f"{task}.jsonl").read_text().splitlines()][:per_task]
        for idx, r in enumerate(rows):
            ids = format_prompt(task, r, templates, tok, max_input)
            cases.append(dict(task=task, idx=idx, ids=ids, answers=r["answers"], maxlen=min(128, maxlens[task])))

    mcfg = model.config
    L_layers = mcfg.num_hidden_layers
    HK = getattr(mcfg, "num_key_value_heads", mcfg.num_attention_heads)
    D = getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads)

    results = {"model": model_name, "per_task": per_task, "max_input": max_input, "arms": {}}

    # 1. Full BF16 baseline
    full_scores = {t: [] for t in NINE_TASKS}
    full_kv_bytes = []
    for c in cases:
        out_ids, _ = run_full_greedy(model, c["ids"], c["maxlen"], eos)
        pred = tok.decode(out_ids, skip_special_tokens=True)
        sc = score_longbench(c["task"], pred, c["answers"])
        full_scores[c["task"]].append(sc)
        full_kv_bytes.append(c["ids"].shape[1] * L_layers * HK * D * 4)
    full_task_means = {t: sum(v) / len(v) for t, v in full_scores.items()}
    full_macro = sum(full_task_means.values()) / len(NINE_TASKS)
    mean_full_kv = sum(full_kv_bytes) / len(full_kv_bytes)
    results["arms"]["full"] = dict(macro=full_macro, task_means=full_task_means, mean_kv_mib=mean_full_kv / (1024 ** 2))
    print(f"[Full BF16 | {model_name}] macro={full_macro*100:.2f}, mean_full_KV={mean_full_kv/(1024**2):.2f} MiB", flush=True)

    # 2. QCC-Unified at each budget (ONE frozen config across all 9 tasks, decoded via CUDA Graph!)
    from cuda_graph_decoder import CUDAGraphDecoder
    from triton_coreset_attn import CoresetPagedPool, PAGE_SIZE

    for b in budgets:
        cfg = QCCConfig(target_slots=b, chunk_size=2048, use_surprisal=False)
        eng = QCCUnifiedEngine(model, cfg)
        max_head_len = int(b * cfg.max_head_ratio) + 256
        max_pages = (max_head_len + PAGE_SIZE - 1) // PAGE_SIZE
        pool = CoresetPagedPool(
            eng.num_layers, eng.num_heads, eng.num_kv_heads, eng.head_dim,
            total_blocks=eng.num_layers * eng.num_kv_heads * (max_pages + 2),
            max_reqs=2, max_pages_per_head=max_pages, group_size=eng.group_size,
            device=eng.device, dtype=eng.dtype,
        )
        decoder = CUDAGraphDecoder(eng, pool, batch_sizes=[1], max_len_bound=max_head_len)
        arm_scores = {t: [] for t in NINE_TASKS}
        arm_bytes = []
        for c in cases:
            st = eng.prefill(c["ids"], has_query_at_end=True)
            rid = 0
            eng.load_into_pool(pool, rid, st)
            cur_tok = int(st.last_logits[0].argmax().item())
            out_ids = [cur_tok]
            cur_pos = st.seq_len
            while len(out_ids) < c["maxlen"] and cur_tok not in eos:
                cur_tok = decoder.step([rid], [cur_tok], [cur_pos])[0]
                out_ids.append(cur_tok)
                cur_pos += 1
            pool.free_req(rid)
            stop = next((i for i, x in enumerate(out_ids) if x in eos), len(out_ids))
            pred = tok.decode(out_ids[:stop], skip_special_tokens=True)
            sc = score_longbench(c["task"], pred, c["answers"])
            arm_scores[c["task"]].append(sc)
            arm_bytes.append(st.physical_bytes())
        del decoder, pool
        torch.cuda.empty_cache()
        task_means = {t: sum(v) / len(v) for t, v in arm_scores.items()}
        macro = sum(task_means.values()) / len(NINE_TASKS)
        mean_phys = sum(arm_bytes) / len(arm_bytes)
        comp = mean_full_kv / mean_phys
        retained = macro / max(full_macro, 1e-9)
        worst_ret = min(task_means[t] / max(full_task_means[t], 1e-9) for t in NINE_TASKS if full_task_means[t] > 0.05)
        results["arms"][f"qcc_{b}"] = dict(
            target_slots=b,
            macro=macro,
            retained_pct=retained * 100.0,
            worst_task_retained_pct=worst_ret * 100.0,
            compression_x=comp,
            mean_phys_mib=mean_phys / (1024 ** 2),
            task_means=task_means,
        )
        print(
            f"[QCC-Unified b={b} | {model_name}] macro={macro*100:.2f} ({retained*100:.2f}% of Full, worst={worst_ret*100:.1f}%), "
            f"phys={mean_phys/(1024**2):.2f} MiB ({comp:.1f}x physical)",
            flush=True,
        )

    del model
    torch.cuda.empty_cache()
    return results


def bench_pg19_128k_nll(model_name: str, budgets: list[int], prefix_len: int = 131072, suffix_len: int = 256):
    path = CACHE_DIR / "models" / model_name
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    text = (DATA_DIR / "pg19/txt/pg19_doc.txt").read_text(errors="ignore")
    ids = tok(text, truncation=False, return_tensors="pt").input_ids
    assert ids.shape[1] >= prefix_len + suffix_len, ids.shape
    prefix = ids[:, :prefix_len]
    suffix = ids[:, prefix_len : prefix_len + suffix_len]

    mcfg = model.config
    full_kv = prefix_len * mcfg.num_hidden_layers * getattr(mcfg, "num_key_value_heads", mcfg.num_attention_heads) * getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads) * 4

    full_nll = run_full_nll(model, prefix, suffix)
    print(f"[PG19 {prefix_len} NLL | {model_name}] Full NLL={full_nll:.5f} (Full KV={full_kv/(1024**2):.1f} MiB)", flush=True)
    out = {"model": model_name, "prefix_len": prefix_len, "suffix_len": suffix_len, "full_nll": full_nll, "full_kv_mib": full_kv / (1024 ** 2), "qcc": {}}

    for b in budgets:
        cfg = QCCConfig(target_slots=b, chunk_size=2048, use_surprisal=False)
        eng = QCCUnifiedEngine(model, cfg)
        st = eng.prefill(prefix, has_query_at_end=False)
        q_nll = eng.score_suffix_nll(st, suffix)
        ratio = q_nll / full_nll
        comp = full_kv / st.physical_bytes()
        out["qcc"][str(b)] = dict(
            nll=q_nll,
            ratio=ratio,
            phys_mib=st.physical_bytes() / (1024 ** 2),
            compression_x=comp,
            prefill_s=st.prefill_s,
            peak_alloc_mib=st.peak_alloc_bytes / (1024 ** 2),
        )
        print(
            f"[PG19 {prefix_len} NLL | QCC b={b}] NLL={q_nll:.5f} (ratio={ratio:.4f}x), "
            f"phys={st.physical_bytes()/(1024**2):.2f} MiB ({comp:.1f}x), prefill={st.prefill_s:.1f}s, peak={st.peak_alloc_bytes/(1024**2):.0f} MiB",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    return out


def bench_query_agnostic_reuse(model_name: str, target_slots: int = 256, ctx_len: int = 32768, n_queries: int = 8):
    """Compress a 32K PG19 context with 8 distinct embedded facts BEFORE seeing ANY query,
    then answer all 8 queries by reusing the compressed state!"""
    path = CACHE_DIR / "models" / model_name
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    eos = {tok.eos_token_id}
    for extra in ("<|eot_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(extra)
        if isinstance(tid, int) and tid >= 0:
            eos.add(tid)

    raw_text = (DATA_DIR / "pg19/txt/pg19_doc.txt").read_text(errors="ignore")
    base_ids = tok(raw_text, truncation=False, return_tensors="pt").input_ids[0, :ctx_len]

    facts = [
        ("Helios-1", "492817"),
        ("Boreal-2", "813504"),
        ("Cinder-3", "629140"),
        ("Dorian-4", "175392"),
        ("Eos-5", "904628"),
        ("Fable-6", "358174"),
        ("Gale-7", "761209"),
        ("Hesper-8", "240983"),
    ][:n_queries]

    # Splice each unique fact at evenly spaced positions across the 32K PG19 book!
    parts = []
    stride = ctx_len // (n_queries + 1)
    prev = 0
    for idx, (k_name, val) in enumerate(facts):
        pos = (idx + 1) * stride
        parts.append(base_ids[prev:pos])
        needle_ids = tok(f"\n[ARCHIVE NOTE: The authorization code for station {k_name} is {val}.]\n", add_special_tokens=False, return_tensors="pt").input_ids[0]
        parts.append(needle_ids)
        prev = pos
    parts.append(base_ids[prev:])
    ctx_ids = torch.cat(parts, dim=0)[:ctx_len].unsqueeze(0)

    cfg = QCCConfig(target_slots=target_slots, chunk_size=2048)
    eng = QCCUnifiedEngine(model, cfg)
    t_comp = time.perf_counter()
    ctx_state = eng.prefill(ctx_ids, has_query_at_end=False)
    comp_s = time.perf_counter() - t_comp

    mcfg = model.config
    full_kv = ctx_len * mcfg.num_hidden_layers * getattr(mcfg, "num_key_value_heads", mcfg.num_attention_heads) * getattr(mcfg, "head_dim", mcfg.hidden_size // mcfg.num_attention_heads) * 4
    comp_x = full_kv / ctx_state.physical_bytes()

    qcc_hits = 0
    full_hits = 0
    qcc_ttfts = []
    full_ttfts = []
    for k_name, val in facts:
        q_text = f"\nQuestion: Based on the archive note, what is the authorization code for station {k_name}? Reply with only the 6-digit number:\nAnswer:"
        q_ids = tok(q_text, add_special_tokens=False, return_tensors="pt").input_ids

        # QCC reuse (NO re-prefill of the 32K document!)
        torch.cuda.synchronize()
        tq0 = time.perf_counter()
        q_state = eng.prefill(q_ids, state=ctx_state.clone(), has_query_at_end=True)
        torch.cuda.synchronize()
        qcc_ttfts.append(time.perf_counter() - tq0)
        q_out, _ = eng.generate_single(q_state, max_new_tokens=16, eos_token_ids=eos)
        q_ans = tok.decode(q_out, skip_special_tokens=True).strip()
        if val in q_ans:
            qcc_hits += 1

        # Full cold baseline
        full_in = torch.cat([ctx_ids, q_ids], dim=1)
        torch.cuda.synchronize()
        tf0 = time.perf_counter()
        f_out, _ = run_full_greedy(model, full_in, 16, eos)
        torch.cuda.synchronize()
        full_ttfts.append(time.perf_counter() - tf0)
        f_ans = tok.decode(f_out, skip_special_tokens=True).strip()
        if val in f_ans:
            full_hits += 1

    mean_q_ttft = sum(qcc_ttfts) / len(qcc_ttfts)
    mean_f_ttft = sum(full_ttfts) / len(full_ttfts)
    print(
        f"[Query-Agnostic Reuse {ctx_len} | {model_name} b={target_slots}] "
        f"Full={full_hits}/{n_queries}, QCC={qcc_hits}/{n_queries}, "
        f"phys={ctx_state.physical_bytes()/(1024**2):.2f} MiB ({comp_x:.1f}x), "
        f"repeat_TTFT={mean_q_ttft*1000:.1f}ms vs Full {mean_f_ttft*1000:.1f}ms ({mean_f_ttft/mean_q_ttft:.1f}x faster!)",
        flush=True,
    )
    del model
    torch.cuda.empty_cache()
    return dict(
        model=model_name,
        ctx_len=ctx_len,
        target_slots=target_slots,
        compression_x=comp_x,
        phys_mib=ctx_state.physical_bytes() / (1024 ** 2),
        full_hits=full_hits,
        qcc_hits=qcc_hits,
        n_queries=n_queries,
        qcc_repeat_ttft_ms=mean_q_ttft * 1000.0,
        full_cold_ttft_ms=mean_f_ttft * 1000.0,
        repeat_ttft_speedup=mean_f_ttft / max(mean_q_ttft, 1e-6),
        compress_once_s=comp_s,
    )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    out_dir = Path("runs/suite1")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    if mode == "pilot":
        summary["longbench_qwen3b"] = bench_longbench("Qwen2.5-3B-Instruct", budgets=[512, 256, 128], per_task=6, max_input=16384)
        summary["reuse_llama1b"] = bench_query_agnostic_reuse("Llama-3.2-1B-Instruct", target_slots=512, ctx_len=32768, n_queries=8)
        summary["nll_llama1b"] = bench_pg19_128k_nll("Llama-3.2-1B-Instruct", budgets=[512, 256], prefix_len=131072, suffix_len=256)
    elif mode == "full":
        summary["longbench_qwen3b"] = bench_longbench("Qwen2.5-3B-Instruct", budgets=[512, 256, 128], per_task=15, max_input=16384)
        summary["longbench_llama1b"] = bench_longbench("Llama-3.2-1B-Instruct", budgets=[512, 256], per_task=15, max_input=16384)
        summary["longbench_qwen7b"] = bench_longbench("Qwen2.5-7B-Instruct", budgets=[512, 256], per_task=10, max_input=16384)
        summary["reuse_qwen3b"] = bench_query_agnostic_reuse("Qwen2.5-3B-Instruct", target_slots=512, ctx_len=32768, n_queries=8)
        summary["nll_llama1b"] = bench_pg19_128k_nll("Llama-3.2-1B-Instruct", budgets=[1024, 512, 256], prefix_len=131072, suffix_len=256)
    (out_dir / f"{mode}.json").write_text(json.dumps(summary, indent=2))
    print("SAVED", out_dir / f"{mode}.json", flush=True)
