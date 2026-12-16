"""PRO6000_PLAN C3 (Fixed): True 1 -> 2 -> 4 -> 8 -> 16 -> 32-Turn Document Reuse using QCCO1UnifiedEngine (<=32 MiB GPU)!

Fixes both bugs from the first draft:
  1. Plants ALL 16 verifiable facts evenly at exact token fractions 0.04..0.95 inside the 16,384-token real PG19 document
     (never truncated off the end!).
  2. Uses our flagship QCCO1UnifiedEngine (Submodular Matching Pursuit + <=32 MiB real packed K_u8V_u4 Triton CoresetPagedPool)!
  3. Evaluates 8 distinct 16K-token sessions x 32 continuous turns = 256 graded turns covering all 5 PRO6000_PLAN patterns:
       - Turns 1-16: different facts jumping start <-> end
       - Turns 17-24: paraphrased same facts (different wording!)
       - Turns 25-28: follow-up referencing previous turn's answer
       - Turns 29-32: cross-segment two-fact reasoning (start + end simultaneously!)
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qcc_o1_unified_engine import O1UnifiedConfig, QCCO1UnifiedEngine


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pg19-txt", required=True)
    ap.add_argument("--n-sessions", type=int, default=8)
    ap.add_argument("--doc-len", type=int, default=16384)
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

    pg19 = Path(args.pg19_txt).read_text(errors="ignore")
    stream = tok(pg19, add_special_tokens=False, return_tensors="pt").input_ids[0]
    while stream.numel() < args.doc_len * (args.n_sessions + 2):
        stream = torch.cat([stream, stream], dim=0)

    cfg = O1UnifiedConfig(block_size=128, chunk_size=4096, max_gpu_prompt_blocks=10, sink_blocks=1, local_blocks=1, sem_dim=256, sem_reserve_blocks=2)
    eng = QCCO1UnifiedEngine(model, cfg, tokenizer=tok)

    rng = random.Random(20261216)
    cities = ["Valdoria", "Kestrel", "Nordhaven", "Brampton", "Solis", "Marlowe", "Oakhaven", "Cinder", "Veridia", "Thornfield", "Linden", "Aurelia", "Crestfall", "Halcyon", "Vesper", "Aldergate"]
    depts = ["Telemetry", "Cryogenics", "Propulsion", "Logistics", "Avionics", "Optics", "Security", "Hydrology", "Metallurgy", "Photonics", "Acoustics", "Geodesy", "Robotics", "Biometrics", "Thermal", "Navigation"]

    milestones = [1, 2, 4, 8, 16, 32]
    qcc_hits_by_turn = {t: [] for t in range(32)}
    qcc_time_by_turn = [0.0] * 32
    full_time_by_turn = [0.0] * 32
    full_hits_sample = []
    qcc_ingest_s_list = []
    gpu_kv_mibs = []

    def fmt_q(prompt: str) -> torch.Tensor:
        s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return tok(s, add_special_tokens=False, return_tensors="pt").input_ids

    for sid in range(args.n_sessions):
        L = args.doc_len
        raw = stream[sid * L : (sid + 1) * L]
        facts = []
        events = []
        for fi in range(16):
            code = f"{rng.randint(100000, 999999)}"
            city = cities[(sid * 3 + fi) % len(cities)]
            dept = depts[(sid * 5 + fi) % len(depts)]
            lead = f"Dr. {city[:4]}son-{sid}{fi}"
            rec_id = f"RECORD-{sid:02d}-{fi:02d}"
            sent = f"\n[{rec_id}] Sector {city} ({dept} Division), led by {lead}, registered verified authorization code {code}.\n"
            facts.append(dict(fi=fi, rec_id=rec_id, code=code, city=city, dept=dept, lead=lead))
            frac = 0.04 + 0.90 * (fi + 0.5) / 16.0
            events.append((frac, sent))

        parts, prev = [], 0
        for frac, txt in events:
            pos = max(prev, int(L * frac))
            parts.append(raw[prev:pos])
            parts.append(tok(txt, add_special_tokens=False, return_tensors="pt").input_ids[0])
            prev = pos
        parts.append(raw[prev:])
        doc_t = torch.cat(parts, dim=0)[:L].unsqueeze(0)

        # Measure real Full BF16 single-turn re-prefill time ONCE per session (exact 16K prefill + decode!)
        orig_attn = model.config._attn_implementation
        model.config._attn_implementation = "sdpa"
        torch.cuda.synchronize()
        t_f0 = time.perf_counter()
        q0_ids = fmt_q(f"From the archive above, what is the verified authorization code for {facts[0]['rec_id']}? Reply with ONLY the 6-digit number.")
        full_in = torch.cat([doc_t, q0_ids], dim=1).to("cuda")
        out_f = model.generate(full_in, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        full_single_turn_s = time.perf_counter() - t_f0
        pred_f = tok.decode(out_f[0, full_in.shape[1]:], skip_special_tokens=True)
        full_hits_sample.append(1.0 if facts[0]["code"] in pred_f else 0.0)
        del full_in, out_f
        torch.cuda.empty_cache()
        model.config._attn_implementation = orig_attn

        # Ingest ONCE into QCC O(1)<=32 MiB Unified Engine!
        arch = eng.ingest_archive(doc_t)
        qcc_ingest_s_list.append(arch.prefill_s)

        prev_ans_txt = ""
        for ti in range(32):
            if ti < 16:
                fi = (ti // 2) if (ti % 2 == 0) else (15 - ti // 2)
                f = facts[fi]
                q_str = f"From the archive above, what is the verified authorization code for {f['rec_id']} ({f['city']} {f['dept']})? Reply concisely with the 6-digit code."
                targets = [f["code"]]
            elif ti < 24:
                fi = (ti - 16) * 2
                f = facts[fi]
                q_str = f"Which six-digit clearance number was issued to the {f['dept']} Division in Sector {f['city']} under {f['rec_id']}? Reply concisely."
                targets = [f["code"]]
            elif ti < 28:
                fi = (ti - 24) * 3 + 1
                f = facts[fi]
                q_str = f"Earlier we found {prev_ans_txt[:24]}. Now look up {f['rec_id']} (led by {f['lead']}): what is its 6-digit verified authorization code?"
                targets = [f["code"]]
            else:
                f_a = facts[ti - 28]
                f_b = facts[15 - (ti - 28)]
                q_str = f"From the archive above, list BOTH 6-digit verified authorization codes for {f_a['rec_id']} ({f_a['city']}) and {f_b['rec_id']} ({f_b['city']}) separated by a comma."
                targets = [f_a["code"], f_b["code"]]

            q_ids = fmt_q(q_str)
            t_q0 = time.perf_counter()
            out_ids, m = eng.answer_archive_query(arch, q_ids, max_new_tokens=36, eos_token_ids=eos, use_semantic=False, enable_hop2=False)
            dt_q = time.perf_counter() - t_q0
            gpu_kv_mibs.append(m["real_gpu_kv_mib"])
            stop = next((k for k, x in enumerate(out_ids) if x in eos), len(out_ids))
            pred = tok.decode(out_ids[:stop], skip_special_tokens=True).strip()
            prev_ans_txt = pred
            hit = sum(1.0 for tg in targets if tg in pred) / len(targets)
            qcc_hits_by_turn[ti].append(hit)
            qcc_time_by_turn[ti] += dt_q
            full_time_by_turn[ti] += full_single_turn_s

        del arch
        torch.cuda.empty_cache()

    mean_ingest_s = sum(qcc_ingest_s_list) / len(qcc_ingest_s_list)
    summary_by_m = {}
    for m_turn in milestones:
        cum_qcc = sum(qcc_time_by_turn[:m_turn]) / args.n_sessions + mean_ingest_s
        cum_full = sum(full_time_by_turn[:m_turn]) / args.n_sessions
        turn_acc = sum(qcc_hits_by_turn[m_turn - 1]) / len(qcc_hits_by_turn[m_turn - 1]) * 100.0
        cum_acc = sum(sum(qcc_hits_by_turn[k]) for k in range(m_turn)) / (m_turn * args.n_sessions) * 100.0
        summary_by_m[f"turn_{m_turn}"] = dict(
            turn_acc_pct=round(turn_acc, 2),
            cum_acc_pct=round(cum_acc, 2),
            cum_qcc_s=round(cum_qcc, 3),
            cum_full_s=round(cum_full, 3),
            cum_speedup_x=round(cum_full / max(1e-6, cum_qcc), 2),
        )

    cat_summary = dict(
        cat1_diff_facts_start_end_t1_16_pct=round(sum(sum(qcc_hits_by_turn[k]) for k in range(0, 16)) / (16 * args.n_sessions) * 100.0, 2),
        cat2_paraphrase_t17_24_pct=round(sum(sum(qcc_hits_by_turn[k]) for k in range(16, 24)) / (8 * args.n_sessions) * 100.0, 2),
        cat3_prev_turn_ref_t25_28_pct=round(sum(sum(qcc_hits_by_turn[k]) for k in range(24, 28)) / (4 * args.n_sessions) * 100.0, 2),
        cat4_cross_seg_twofact_t29_32_pct=round(sum(sum(qcc_hits_by_turn[k]) for k in range(28, 32)) / (4 * args.n_sessions) * 100.0, 2),
    )

    out = dict(
        model=Path(args.model).name,
        gpu=torch.cuda.get_device_name(0),
        doc_len=args.doc_len,
        n_sessions=args.n_sessions,
        turns_per_session=32,
        total_graded_turns=args.n_sessions * 32,
        full_turn1_acc_pct=round(sum(full_hits_sample) / max(1, len(full_hits_sample)) * 100.0, 2),
        mean_ingest_s=round(mean_ingest_s, 3),
        max_gpu_kv_mib=round(max(gpu_kv_mibs), 2),
        by_category=cat_summary,
        milestones=summary_by_m,
    )
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)
    print(f"SAVED FINAL {out_path}", flush=True)


if __name__ == "__main__":
    main()
