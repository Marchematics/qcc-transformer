"""PRO6000_PLAN Section II.3: Long Generation & Long Reasoning Stability (32 -> 128 -> 512 -> 2,048 -> 4,096 tokens).

Tests whether QCC KV cache compression induces late-stage evidence loss, n-gram repetition loops,
or premature EOS during sustained long-form generation and multi-step chain-of-thought reasoning
on Qwen2.5-7B-Instruct-1M and DeepSeek-R1-Distill-Llama-8B!
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from bench_p01_arms_A_to_I import NineArmCausalEngine

MIB = 1024 ** 2


def ngram_rep_rate(tokens: list[int], n: int = 4) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return round(100.0 * (1.0 - len(set(grams)) / len(grams)), 2)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pg19-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    for sp in ("<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if tid is not None and tid >= 0:
            eos.add(int(tid))

    eng = NineArmCausalEngine(model, tok, eos, quant="k8v4")
    kv_per_tok = eng.num_layers * eng.num_kv_heads * eng.head_dim * 4

    # Load 8K-token PG19 base context and plant 6 distinct verifiable facts distributed across the prompt
    files = sorted(Path(args.pg19_dir).glob("*.txt"))
    base_txt = "\n\n".join(f.read_text(errors="ignore")[:25000] for f in files[:3])
    paras = [p.strip() for p in base_txt.split("\n\n") if len(p.strip()) > 180]

    rng = random.Random(20261216)
    budgets_gen = [
        ("short_32", 32, "Give ONLY the 6-digit security code for ALPHA-7721."),
        ("multihop_128", 128, "Verify and explain the relationship between ALPHA-7721, BETA-3394, and GAMMA-8812, citing all three exact 6-digit codes."),
        ("summary_512", 512, "Write a thorough 4-section analytical report summarizing the document themes and explicitly verify ALL SIX archival codes (ALPHA-7721, BETA-3394, GAMMA-8812, DELTA-5510, EPSILON-9043, ZETA-1168) in the final conclusion."),
        ("longgen_2048", 2048, "Write an exhaustive multi-chapter technical monograph analyzing every major event in the text above. Include at least 8 numbered sections with detailed prose, and in the FINAL section (Section 8: Audit Verification), reproduce ALL SIX exact 6-digit codes (ALPHA-7721, BETA-3394, GAMMA-8812, DELTA-5510, EPSILON-9043, ZETA-1168) accurately."),
        ("reasoning_4096", 4096, "Conduct an exhaustive step-by-step audit and deep reasoning trace over the entire archive above. Walk carefully through every section, cross-check numerical consistency, compute the sum of the last two digits of each of the six codes (ALPHA-7721, BETA-3394, GAMMA-8812, DELTA-5510, EPSILON-9043, ZETA-1168), and list all six full 6-digit codes in your final audit table."),
    ]

    results = dict(model=args.model, gpu=torch.cuda.get_device_name(0), by_output_len={})

    for bname, max_new, instr in budgets_gen:
        # Run 3 independent seeds per output length bucket
        full_lens, full_reps, full_hits, full_tpots = [], [], [], []
        qcc_lens, qcc_reps, qcc_hits, qcc_tpots, qcc_comps = [], [], [], [], []
        premature_eos_qcc = 0

        for s_i in range(3):
            codes = [f"{rng.randint(100000, 999999)}" for _ in range(6)]
            keys = ["ALPHA-7721", "BETA-3394", "GAMMA-8812", "DELTA-5510", "EPSILON-9043", "ZETA-1168"]
            parts = []
            off = s_i * 40
            for pi in range(60):
                parts.append(paras[(off + pi) % len(paras)])
                if pi % 10 == 3 and (pi // 10) < 6:
                    k_i = pi // 10
                    parts.append(f"[ARCHIVE AUDIT {keys[k_i]}]: Official verified 6-digit code = {codes[k_i]}.")
            doc_str = "\n\n".join(parts)
            doc_ids = tok.encode(doc_str, add_special_tokens=False)[:7500]
            doc_clean = tok.decode(doc_ids, skip_special_tokens=True)
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": f"{doc_clean}\n\n{instr}"}],
                tokenize=False, add_generation_prompt=True,
            )
            inp_ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
            want_codes = codes[:1] if max_new == 32 else (codes[:3] if max_new == 128 else codes)

            # Full BF16
            bd = eng.extract_bundle(inp_ids, max_new, open_steps=8)
            ftoks = bd["full_tokens"]
            f_txt = tok.decode(ftoks, skip_special_tokens=True)
            f_hit = sum(1 for c in want_codes if c in f_txt) / len(want_codes)
            f_tpot = 1000.0 * (bd["t_full_total"] - bd["t_prefill"]) / max(1, len(ftoks))
            full_lens.append(len(ftoks))
            full_reps.append(ngram_rep_rate(ftoks, 4))
            full_hits.append(f_hit)
            full_tpots.append(f_tpot)

            # QCC K_u8V_u4 (b=256 slots -> ~120x prompt KV compression!)
            ot = bd["open_tokens"]
            if len(ot) >= max_new or ot[-1] in eos:
                qtoks = list(ot)
                q_tpot = f_tpot
                pb_q = bd["L"] * kv_per_tok
            else:
                kl, vl, lwl, pb_q = eng.build_cache(bd, "qcc_l30", 256, True, True, True)
                qtoks, dec_s = eng.run_cache(kl, vl, lwl, bd["L"], ot, max_new)
                q_tpot = 1000.0 * dec_s / max(1, len(qtoks) - len(ot))
            q_txt = tok.decode(qtoks, skip_special_tokens=True)
            q_hit = sum(1 for c in want_codes if c in q_txt) / len(want_codes)
            qcc_lens.append(len(qtoks))
            qcc_reps.append(ngram_rep_rate(qtoks, 4))
            qcc_hits.append(q_hit)
            qcc_tpots.append(q_tpot)
            qcc_comps.append((bd["L"] * kv_per_tok) / max(1, pb_q))
            if len(qtoks) < 0.5 * len(ftoks) and len(ftoks) >= 32:
                premature_eos_qcc += 1

        row = dict(
            max_new_tokens=max_new,
            n_docs=3,
            full_mean_len=round(sum(full_lens) / 3, 1),
            qcc_mean_len=round(sum(qcc_lens) / 3, 1),
            full_evidence_ret_pct=round(sum(full_hits) / 3 * 100.0, 2),
            qcc_evidence_ret_pct=round(sum(qcc_hits) / 3 * 100.0, 2),
            full_rep4_pct=round(sum(full_reps) / 3, 2),
            qcc_rep4_pct=round(sum(qcc_reps) / 3, 2),
            qcc_premature_eos_rate_pct=round(premature_eos_qcc / 3 * 100.0, 1),
            full_tpot_ms=round(sum(full_tpots) / 3, 2),
            qcc_tpot_ms=round(sum(qcc_tpots) / 3, 2),
            prompt_kv_comp_x=round(sum(qcc_comps) / 3, 1),
        )
        results["by_output_len"][bname] = row
        out_path.write_text(json.dumps(results, indent=2))
        print(
            f"[{bname} (cap={max_new})] Full: len={row['full_mean_len']} ev={row['full_evidence_ret_pct']}% rep4={row['full_rep4_pct']}% tpot={row['full_tpot_ms']}ms | "
            f"QCC ({row['prompt_kv_comp_x']}x): len={row['qcc_mean_len']} ev={row['qcc_evidence_ret_pct']}% rep4={row['qcc_rep4_pct']}% premEOS={row['qcc_premature_eos_rate_pct']}% tpot={row['qcc_tpot_ms']}ms",
            flush=True,
        )

    print(f"SAVED FINAL {out_path}", flush=True)


if __name__ == "__main__":
    main()
