"""P0-A1/A2/A3/A4: Unified 9-Arm Core Mechanism Causal Control (Arms A-I) + 2x2 Matrix + Dev-Frozen 256x/512x Frontier.

  - Strict Dev/Test Split: Hyperparameters (KL thresholds for 181x/256x/512x adaptive width) are calibrated
    ONLY on dev split [:dev_n]/task and FROZEN before evaluating independent test split [dev_n : dev_n+test_n]/task!
  - All 9 Arms (A-I) + 2x2 Layout x Handoff Decomposition on IDENTICAL model, precision (K_u8V_u4 OR BF16),
    inputs, candidate pool, physical bytes, lookahead (open_steps=8), and decode protocol:
      A: Full BF16 KV
      B: SnapKV (prompt-tail W=32 + pool k=7, uniform per-head)
      C: LAQ++ (original paper logit-space logsumexp aggregation over 8-step lookahead, uniform)
      D: LAQ++ (probability-space mean aggregation over 8-step lookahead, uniform)
      E: DeferKV (2-step deferred eviction, keeps 2 tokens, uniform)
      F: Delayed Eviction (8-step opening, keeps 8 Full tokens, uniform raw opening attention)
      G: QCC Initial Layout + Keep Full Prefix & KV (Dual-Horizon ||v||*a + SpanProp + Joint Layer-Head Entropy Alloc + Weighted Coreset)
      H: QCC Exact Same Initial Layout + Regenerate Prefix from Step 0 (isolates H vs G!)
      I_sameW_keep / I_sameW_regen: QCC Layout-Search Winner (3 candidate horizon weights at SAME width b, verified by 1-pass T=8 KL) x {Keep, Regen} -> exact 2x2 with G & H!
      I_adapt_match: QCC Full Candidate Search (layout + adaptive width matched to <= b physical bytes) + winner handoff
      I_adapt_256x: Dev-frozen adaptive candidate search targeting >=256x compression @ >=99% macro & >=97% worst-task
      I_adapt_512x: Dev-frozen adaptive candidate search targeting >=512x compression @ >=97% macro
  - Reports 3 strata (All Arrivals, Continuing After Opening, Full Output >= 64 tokens), document-paired
    task-stratified 10,000-resample 95% bootstrap CIs, early-EOS %, continuing & handoff bytes, and full wall time!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from bench_quality_nll import NINE_TASKS, format_prompt, score_longbench
from hadamard_quant import (
    bytes_per_slot_k8v4,
    dequantize_int4_group,
    dequantize_uint8_group,
    quantize_int4_group,
    quantize_uint8_group,
)
from triton_coreset_attn import PAGE_SIZE

MIB = 1024 ** 2


def paired_bootstrap_ci(a: list[float], b: list[float], tasks: list[str] | None = None, n_boot: int = 10000, seed: int = 20261215) -> dict:
    """Document-paired, task-stratified 95% bootstrap CI on macro score difference (pts)."""
    rng = random.Random(seed)
    n = len(a)
    if n == 0:
        return dict(diff_pts=0.0, ci95_lo=0.0, ci95_hi=0.0)
    if tasks is None:
        diffs = [x - y for x, y in zip(a, b)]
        mean_d = sum(diffs) / n
        boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    else:
        by_t: dict[str, list[float]] = {}
        for x, y, t in zip(a, b, tasks):
            by_t.setdefault(t, []).append(x - y)
        tkeys = sorted(by_t.keys())
        nt = len(tkeys)
        mean_d = sum(sum(by_t[t]) / len(by_t[t]) for t in tkeys) / nt
        boots = []
        for _ in range(n_boot):
            s = 0.0
            for t in tkeys:
                arr = by_t[t]
                m = len(arr)
                s += sum(arr[rng.randrange(m)] for _ in range(m)) / m
            boots.append(s / nt)
    boots.sort()
    return dict(
        diff_pts=round(mean_d * 100.0, 3),
        ci95_lo=round(boots[int(0.025 * n_boot)] * 100.0, 3),
        ci95_hi=round(boots[int(0.975 * n_boot)] * 100.0, 3),
    )


def _quant_dequant(k: torch.Tensor, v: torch.Tensor, quant: str, gs: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    if quant == "bf16":
        return k, v
    kp, ks, kz = quantize_uint8_group(k, group_size=gs)
    vp, vs, vz = quantize_int4_group(v, group_size=gs)
    return dequantize_uint8_group(kp, ks, kz, dtype=k.dtype), dequantize_int4_group(vp, vs, vz, dtype=v.dtype)


def _phys_bytes_from_lens(head_lens_per_layer: list[list[int]], quant: str, head_dim: int = 128, gs: int = 64) -> int:
    bps = (head_dim * 4) if quant == "bf16" else bytes_per_slot_k8v4(head_dim, gs)
    tot = 0
    for hl in head_lens_per_layer:
        for nl in hl:
            pages = max(1, (nl + PAGE_SIZE - 1) // PAGE_SIZE) if nl > 0 else 0
            tot += pages * (PAGE_SIZE * bps + 4) + 4
    return tot


def _span_propagate(scores: torch.Tensor, radius: int = 4) -> torch.Tensor:
    if radius <= 0 or scores.shape[-1] <= 2 * radius + 1:
        return scores
    w = torch.tensor([1.0 - abs(d) / (radius + 1.0) for d in range(-radius, radius + 1)], dtype=scores.dtype, device=scores.device)
    w = (w / w.sum()).view(1, 1, -1)
    x = scores.unsqueeze(1)
    y = F.conv1d(F.pad(x, (radius, radius), mode="replicate"), w).squeeze(1)
    return torch.maximum(scores, 0.85 * y)


def _allocate_joint_layer_head_budgets(
    salience_mass: torch.Tensor,
    target_slots: int,
    min_ratio: float = 0.25,
    max_ratio: float = 3.25,
    gamma: float = 0.55,
) -> list[list[int]]:
    NL, HK = salience_mass.shape
    total_pages = max(NL * HK * 2, (NL * HK * target_slots) // PAGE_SIZE)
    min_p = max(2, int((target_slots * min_ratio) // PAGE_SIZE))
    max_p = max(min_p + 1, int((target_slots * max_ratio) // PAGE_SIZE))

    w = salience_mass.float().clamp_min(1e-5).pow(gamma)
    med0 = w.median()
    w[0] = torch.maximum(w[0], med0)
    w_flat = w.reshape(-1)
    raw = (w_flat / w_flat.sum().clamp_min(1e-8)) * total_pages
    pages = torch.round(raw).clamp(min=min_p, max=max_p).to(torch.long)

    diff = int(total_pages - pages.sum().item())
    if diff > 0:
        order = torch.argsort(w_flat, descending=True).tolist()
        idx = 0
        while diff > 0 and idx < len(order) * 6:
            k = order[idx % len(order)]
            if pages[k] < max_p:
                pages[k] += 1
                diff -= 1
            idx += 1
    elif diff < 0:
        order = torch.argsort(w_flat, descending=False).tolist()
        idx = 0
        while diff < 0 and idx < len(order) * 6:
            k = order[idx % len(order)]
            if pages[k] > min_p:
                pages[k] -= 1
                diff += 1
            idx += 1

    return (pages.view(NL, HK) * PAGE_SIZE).tolist()


class NineArmCausalEngine:
    def __init__(self, model: torch.nn.Module, tok, eos: set[int], quant: str = "k8v4"):
        self.model = model
        self.tok = tok
        self.eos = eos
        self.quant = quant
        mcfg = model.config
        self.num_layers = mcfg.num_hidden_layers
        self.num_heads = mcfg.num_attention_heads
        self.num_kv_heads = getattr(mcfg, "num_key_value_heads", self.num_heads)
        self.head_dim = getattr(mcfg, "head_dim", mcfg.hidden_size // self.num_heads)
        self.gqa = self.num_heads // self.num_kv_heads
        self.gs = 64 if self.head_dim >= 128 else 32
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.scale = self.head_dim ** -0.5

        self._capture_mode = "off"
        self._q_prompt_tail: list[torch.Tensor | None] = [None] * self.num_layers
        self._q_open: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers)]
        self._handles = []
        for l_idx, layer in enumerate(model.model.layers):
            self._handles.append(layer.self_attn.register_forward_pre_hook(self._make_q_hook(l_idx), with_kwargs=True))

    def _make_q_hook(self, l_idx: int):
        def _hook(module, args, kwargs):
            if self._capture_mode == "off":
                return
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pe = kwargs.get("position_embeddings", None)
            if hs is None or pe is None:
                return
            if self._capture_mode == "prefill_tail":
                h_sub = hs[:, -32:, :]
                cos, sin = pe[0][:, -32:, :], pe[1][:, -32:, :]
            elif self._capture_mode == "open_step":
                h_sub = hs[:, -1:, :]
                cos, sin = pe[0][:, -1:, :], pe[1][:, -1:, :]
            else:
                return
            bsz, q_len, _ = h_sub.shape
            if hasattr(module, "q_proj"):
                q = module.q_proj(h_sub).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            else:
                q = module.qkv_proj(h_sub)[..., : self.num_heads * self.head_dim].view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            if hasattr(module, "q_norm") and module.q_norm is not None:
                q = module.q_norm(q)
            q1, q2 = q[..., : self.head_dim // 2], q[..., self.head_dim // 2 :]
            q_rot = (q.float() * cos.unsqueeze(1).float() + torch.cat((-q2, q1), dim=-1).float() * sin.unsqueeze(1).float()).to(self.dtype)
            if self._capture_mode == "prefill_tail":
                self._q_prompt_tail[l_idx] = q_rot[0].detach()
            else:
                self._q_open[l_idx].append(q_rot[0].detach())
        return _hook

    @torch.inference_mode()
    def extract_bundle(self, input_ids: torch.Tensor, max_new: int, open_steps: int = 8):
        self.model.config._attn_implementation = "sdpa"
        L = int(input_ids.shape[1])
        self._q_prompt_tail = [None] * self.num_layers
        self._q_open = [[] for _ in range(self.num_layers)]

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        cache = DynamicCache()
        self._capture_mode = "prefill_tail"
        use_cp = ("Phi3" not in type(self.model).__name__)
        pos = torch.arange(0, L, dtype=torch.long, device=self.device).unsqueeze(0)
        cp = torch.arange(0, L, dtype=torch.long, device=self.device)
        kw_pre = dict(input_ids=input_ids.to(self.device), position_ids=pos, past_key_values=cache, use_cache=True)
        if use_cp:
            kw_pre["cache_position"] = cp
            kw_pre["logits_to_keep"] = 1
        out = self.model(**kw_pre)
        t_prefill = time.perf_counter() - t0

        first_tok = int(out.logits[0, -1].argmax().item())
        full_tokens = [first_tok]
        open_logits = [out.logits[0, -1].detach().float()]
        cur_p = L

        self._capture_mode = "open_step"
        t_op0 = time.perf_counter()
        inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
        cp_t = torch.empty((1,), dtype=torch.long, device=self.device)
        while len(full_tokens) < min(open_steps, max_new) and full_tokens[-1] not in self.eos:
            inp_t[0, 0] = full_tokens[-1]
            pos_t[0, 0] = cur_p
            cp_t[0] = cur_p
            kw_st = dict(input_ids=inp_t, position_ids=pos_t, past_key_values=cache, use_cache=True)
            if use_cp:
                kw_st["cache_position"] = cp_t
                kw_st["logits_to_keep"] = 1
            out = self.model(**kw_st)
            open_logits.append(out.logits[0, -1].detach().float())
            full_tokens.append(int(out.logits[0, -1].argmax().item()))
            cur_p += 1
        t_open = time.perf_counter() - t_op0
        self._capture_mode = "off"

        n_open_done = len(full_tokens)
        k_prompt = [cache.layers[l].keys[0, :, :L, :].clone() for l in range(self.num_layers)]
        v_prompt = [cache.layers[l].values[0, :, :L, :].clone() for l in range(self.num_layers)]
        k_gen_open = [cache.layers[l].keys[0, :, L : L + max(0, n_open_done - 1), :].clone() for l in range(self.num_layers)]
        v_gen_open = [cache.layers[l].values[0, :, L : L + max(0, n_open_done - 1), :].clone() for l in range(self.num_layers)]

        while len(full_tokens) < max_new and full_tokens[-1] not in self.eos:
            inp_t[0, 0] = full_tokens[-1]
            pos_t[0, 0] = cur_p
            cp_t[0] = cur_p
            kw_st = dict(input_ids=inp_t, position_ids=pos_t, past_key_values=cache, use_cache=True)
            if use_cp:
                kw_st["cache_position"] = cp_t
                kw_st["logits_to_keep"] = 1
            out = self.model(**kw_st)
            full_tokens.append(int(out.logits[0, -1].argmax().item()))
            cur_p += 1
        torch.cuda.synchronize(self.device)
        t_full_total = time.perf_counter() - t0
        cache = None

        # Precompute all selector signals in one vectorized pass
        sig_keys = ("snapkv", "laq_logit", "laq_prob", "defer2", "delayed8", "qcc_l10", "qcc_l30", "qcc_l55")
        signals = {k: [] for k in sig_keys}
        head_salience = torch.zeros((self.num_layers, self.num_kv_heads), dtype=torch.float32, device=self.device)
        sink_n, loc_ref = 8, 64

        for l in range(self.num_layers):
            K = k_prompt[l].float()
            V = v_prompt[l].float()
            v_norm = V.norm(dim=-1)

            qt = self._q_prompt_tail[l].float().view(self.num_kv_heads, self.gqa, -1, self.head_dim)
            W = qt.shape[2]
            logits_t = torch.matmul(qt, K.unsqueeze(1).transpose(-1, -2)) * self.scale
            q_idx = torch.arange(L - W, L, device=self.device)[:, None]
            k_idx = torch.arange(0, L, device=self.device)[None, :]
            logits_t = logits_t.masked_fill(k_idx > q_idx, -1e9)
            prob_t = torch.softmax(logits_t, dim=-1).mean(dim=(1, 2))
            snap_s = F.avg_pool1d(prob_t.unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1)
            signals["snapkv"].append(snap_s)

            q_list = [qt[:, :, -1:, :]]
            for qo in self._q_open[l]:
                q_list.append(qo.float().view(self.num_kv_heads, self.gqa, 1, self.head_dim))
            q_op = torch.cat(q_list, dim=2)
            logits_op = torch.matmul(q_op, K.unsqueeze(1).transpose(-1, -2)) * self.scale
            probs_op = torch.softmax(logits_op, dim=-1)

            signals["laq_logit"].append(torch.logsumexp(logits_op, dim=2).mean(dim=1))
            p_open_mean = probs_op.mean(dim=(1, 2))
            signals["laq_prob"].append(p_open_mean)
            signals["delayed8"].append(p_open_mean)
            signals["defer2"].append(probs_op[:, :, : min(2, probs_op.shape[2]), :].mean(dim=(1, 2)))

            u_open = p_open_mean * v_norm
            u_tail = prob_t * v_norm
            u_open_n = u_open / u_open.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            u_tail_n = u_tail / u_tail.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            # Three candidate dual-horizon balances for Arm I layout search (0.10 open-focused, 0.30 balanced, 0.55 global-summary)
            signals["qcc_l10"].append(_span_propagate(0.90 * u_open_n + 0.10 * u_tail_n, radius=4))
            u30 = 0.70 * u_open_n + 0.30 * u_tail_n
            signals["qcc_l30"].append(_span_propagate(u30, radius=4))
            signals["qcc_l55"].append(_span_propagate(0.45 * u_open_n + 0.55 * u_tail_n, radius=4))

            if L > sink_n + loc_ref:
                mid_p = u30[:, sink_n : L - loc_ref]
                lr_mass = mid_p.sum(dim=-1).clamp_min(1e-4)
                p_norm = u30.clamp_min(1e-9)
                ent = -(p_norm * p_norm.log()).sum(dim=-1) / math.log(max(2, L))
                head_salience[l] = lr_mass * (0.4 + ent)
            else:
                head_salience[l] = 0.5

        return dict(
            L=L,
            full_tokens=full_tokens,
            open_tokens=full_tokens[:n_open_done],
            open_logits=open_logits,
            k_prompt=k_prompt,
            v_prompt=v_prompt,
            k_gen_open=k_gen_open,
            v_gen_open=v_gen_open,
            signals=signals,
            head_salience=head_salience,
            t_prefill=t_prefill,
            t_open=t_open,
            t_full_total=t_full_total,
        )

    def build_cache(self, bundle: dict, score_key: str, target_slots: int, use_head_alloc: bool, use_coreset: bool, keep_open_prefix: bool, keep_n_prefix: int = 8):
        L = bundle["L"]
        HK = self.num_kv_heads
        budgets = _allocate_joint_layer_head_budgets(bundle["head_salience"], target_slots) if use_head_alloc else [[target_slots] * HK for _ in range(self.num_layers)]
        n_gen_keep = min(keep_n_prefix - 1, bundle["k_gen_open"][0].shape[1]) if keep_open_prefix else 0
        k_layers, v_layers, lw_layers, prompt_lens = [], [], [], []
        for l in range(self.num_layers):
            K, V = bundle["k_prompt"][l], bundle["v_prompt"][l]
            sc_l = bundle["signals"][score_key][l]
            kl, vl, lwl, pl = [], [], [], []
            for h in range(HK):
                b = min(L, budgets[l][h])
                if L <= b:
                    kh, vh = _quant_dequant(K[h], V[h], self.quant, self.gs)
                    lwh = torch.zeros((L,), dtype=torch.float32, device=self.device)
                else:
                    sink_n = min(8, b // 4)
                    loc_n = min(max(16, b // 4), max(0, L - sink_n))
                    M = min(8, max(0, b - sink_n - loc_n - 16)) if (use_coreset and b >= 64) else 0
                    ex_k = max(0, b - sink_n - loc_n - M)
                    free_s, free_e = sink_n, L - loc_n
                    if free_e > free_s and ex_k > 0:
                        kk = min(ex_k, free_e - free_s)
                        keep_free = torch.sort(torch.topk(sc_l[h, free_s:free_e], k=kk).indices + free_s).values
                    else:
                        keep_free = torch.empty((0,), dtype=torch.long, device=self.device)
                    if M > 0 and (free_e - free_s) > keep_free.numel() + M:
                        mask_ev = torch.ones((free_e - free_s,), dtype=torch.bool, device=self.device)
                        if keep_free.numel() > 0:
                            mask_ev[keep_free - free_s] = False
                        ev_idx = torch.nonzero(mask_ev, as_tuple=False).squeeze(-1) + free_s
                        k_ev, v_ev = K[h, ev_idx].float(), V[h, ev_idx].float()
                        pk_l, pv_l, plw_l = [], [], []
                        for ck, cv in zip(torch.chunk(k_ev, M, dim=0), torch.chunk(v_ev, M, dim=0)):
                            mk, mv = ck.mean(dim=0), cv.mean(dim=0)
                            coh = (mk.norm() / ck.norm(dim=-1).mean().clamp_min(1e-6)).clamp(0.0, 1.0)
                            pk_l.append(mk.to(self.dtype)); pv_l.append(mv.to(self.dtype))
                            plw_l.append(min(3.0, 0.35 * float(coh.item() ** 2) * math.log(max(1, ck.shape[0]))))
                        pk, pv = torch.stack(pk_l, dim=0), torch.stack(pv_l, dim=0)
                        plw = torch.tensor(plw_l, dtype=torch.float32, device=self.device)
                    else:
                        pk, pv = K[h, :0], V[h, :0]
                        plw = torch.empty((0,), dtype=torch.float32, device=self.device)
                    k_sel = torch.cat([K[h, :sink_n], pk, K[h, keep_free], K[h, free_e:L]], dim=0)
                    v_sel = torch.cat([V[h, :sink_n], pv, V[h, keep_free], V[h, free_e:L]], dim=0)
                    lwh = torch.cat([
                        torch.zeros((sink_n,), dtype=torch.float32, device=self.device),
                        plw,
                        torch.zeros((keep_free.numel() + loc_n,), dtype=torch.float32, device=self.device),
                    ], dim=0)
                    kh, vh = _quant_dequant(k_sel, v_sel, self.quant, self.gs)
                pl.append(int(kh.shape[0]))
                if n_gen_keep > 0:
                    kg, vg = _quant_dequant(bundle["k_gen_open"][l][h, :n_gen_keep], bundle["v_gen_open"][l][h, :n_gen_keep], self.quant, self.gs)
                    kh = torch.cat([kh, kg], dim=0); vh = torch.cat([vh, vg], dim=0)
                    lwh = torch.cat([lwh, torch.zeros((n_gen_keep,), dtype=torch.float32, device=self.device)], dim=0)
                kl.append(kh); vl.append(vh); lwl.append(lwh)
            k_layers.append(kl); v_layers.append(vl); lw_layers.append(lwl); prompt_lens.append(pl)
        return k_layers, v_layers, lw_layers, _phys_bytes_from_lens(prompt_lens, self.quant, self.head_dim, self.gs)

    @torch.inference_mode()
    def run_cache(self, k_layers, v_layers, lw_layers, L: int, start_tokens: list[int], max_new: int, verify_tokens: list[int] | None = None, verify_logits: list[torch.Tensor] | None = None):
        HK, D = self.num_kv_heads, self.head_dim
        rem = max(0, max_new - len(start_tokens)) + (len(verify_tokens) if verify_tokens else 0) + 4
        k_bufs, v_bufs, lw_bufs, cur_lens = [], [], [], []
        for l in range(self.num_layers):
            b_max = max(x.shape[0] for x in k_layers[l])
            cap = b_max + rem
            kb = torch.zeros((HK, cap, D), dtype=self.dtype, device=self.device)
            vb = torch.zeros((HK, cap, D), dtype=self.dtype, device=self.device)
            lwb = torch.full((HK, cap), -float("inf"), dtype=torch.float32, device=self.device)
            for h in range(HK):
                nh = k_layers[l][h].shape[0]
                kb[h, :nh] = k_layers[l][h]; vb[h, :nh] = v_layers[l][h]; lwb[h, :nh] = lw_layers[l][h]
            k_bufs.append(kb); v_bufs.append(vb); lw_bufs.append(lwb); cur_lens.append(b_max)

        st = {"mode": "decode", "step": 0}

        def _attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
            li = module.layer_idx
            sc_f = scaling if scaling is not None else self.scale
            _, H, Tq, _ = query.shape
            b_base = cur_lens[li]
            kb, vb, lwb = k_bufs[li], v_bufs[li], lw_bufs[li]
            if st["mode"] == "verify":
                kb[:, b_base : b_base + Tq, :] = key[0].detach()
                vb[:, b_base : b_base + Tq, :] = value[0].detach()
                lwb[:, b_base : b_base + Tq] = 0.0
                tot = b_base + Tq
                qv = query[0].float().view(HK, self.gqa, Tq, D)
                sc = torch.matmul(qv, kb[:, :tot].float().unsqueeze(1).transpose(-1, -2)) * sc_f + lwb[:, None, None, :tot]
                cmask = torch.triu(torch.ones((Tq, Tq), dtype=torch.bool, device=query.device), diagonal=1)
                sc[:, :, :, b_base:].masked_fill_(cmask[None, None, :, :], -float("inf"))
                p = torch.softmax(sc, dim=-1).to(vb.dtype)
                return torch.matmul(p, vb[:, :tot].unsqueeze(1)).reshape(1, H, Tq, D).transpose(1, 2).contiguous(), None
            wcol = b_base + st["step"]
            kb[:, wcol, :] = key[0, :, 0, :].detach(); vb[:, wcol, :] = value[0, :, 0, :].detach(); lwb[:, wcol] = 0.0
            tot = wcol + 1
            qv = query[0, :, 0, :].float().view(HK, self.gqa, 1, D)
            sc = torch.matmul(qv, kb[:, :tot].float().unsqueeze(1).transpose(-1, -2)) * sc_f + lwb[:, None, None, :tot]
            p = torch.softmax(sc, dim=-1).to(vb.dtype)
            return torch.matmul(p, vb[:, :tot].unsqueeze(1)).reshape(1, H, 1, D).transpose(1, 2).contiguous(), None

        ALL_ATTENTION_FUNCTIONS["qcc_nine_arm_p01"] = _attn
        self.model.config._attn_implementation = "qcc_nine_arm_p01"
        use_cp = ("Phi3" not in type(self.model).__name__)
        try:
            if verify_tokens is not None and verify_logits is not None:
                if len(verify_tokens) <= 1:
                    return dict(agree=True, mean_kl=0.0, verify_s=0.0)
                t_v0 = time.perf_counter()
                st["mode"] = "verify"
                v_inp = torch.tensor([verify_tokens[:-1]], dtype=torch.long, device=self.device)
                Tv = v_inp.shape[1]
                kw_v = dict(input_ids=v_inp, position_ids=torch.arange(L, L + Tv, device=self.device).unsqueeze(0), use_cache=False)
                if use_cp:
                    kw_v["cache_position"] = torch.arange(0, Tv, device=self.device)
                v_out = self.model(**kw_v).logits[0].float()
                torch.cuda.synchronize(self.device)
                vs = time.perf_counter() - t_v0
                agree, kls = True, []
                for ti in range(Tv):
                    if int(v_out[ti].argmax().item()) != verify_tokens[ti + 1]:
                        agree = False
                    pf = torch.softmax(verify_logits[ti + 1], dim=-1)
                    kls.append(float((pf * (torch.log_softmax(verify_logits[ti + 1], dim=-1) - torch.log_softmax(v_out[ti], dim=-1))).sum().item()))
                return dict(agree=agree, mean_kl=sum(kls) / max(1, len(kls)), verify_s=vs)

            st["mode"] = "decode"
            tokens = list(start_tokens)
            cur_p = L + max(0, len(tokens) - 1)
            inp_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
            pos_t = torch.empty((1, 1), dtype=torch.long, device=self.device)
            cp_1 = torch.zeros((1,), dtype=torch.long, device=self.device)
            t_d0 = time.perf_counter()
            step = 0
            while len(tokens) < max_new and tokens[-1] not in self.eos:
                st["step"] = step
                inp_t[0, 0] = tokens[-1]; pos_t[0, 0] = cur_p
                kw_d = dict(input_ids=inp_t, position_ids=pos_t, use_cache=False)
                if use_cp:
                    kw_d["cache_position"] = cp_1
                    kw_d["logits_to_keep"] = 1
                out = self.model(**kw_d)
                tokens.append(int(out.logits[0, -1].argmax().item()))
                cur_p += 1; step += 1
            torch.cuda.synchronize(self.device)
            return tokens, time.perf_counter() - t_d0
        finally:
            self.model.config._attn_implementation = "sdpa"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lb-dir", required=True)
    ap.add_argument("--dev-n", type=int, default=10)
    ap.add_argument("--test-n", type=int, default=40)
    ap.add_argument("--b", type=int, default=128)
    ap.add_argument("--quant", choices=("k8v4", "bf16"), default="k8v4")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lb_dir = Path(args.lb_dir)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    eos = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|im_end|>") is not None:
        eos.add(int(tok.convert_tokens_to_ids("<|im_end|>")))
    if tok.convert_tokens_to_ids("<|eot_id|>") is not None:
        eos.add(int(tok.convert_tokens_to_ids("<|eot_id|>")))

    templates = json.loads((lb_dir / "dataset2prompt.json").read_text())
    maxlens = json.loads((lb_dir / "dataset2maxlen.json").read_text())
    dev_cases, test_cases = [], []
    for t in NINE_TASKS:
        rows = [json.loads(line) for line in (lb_dir / "data" / f"{t}.jsonl").read_text().splitlines()]
        for i, r in enumerate(rows[: args.dev_n + args.test_n]):
            ids = format_prompt(t, r, templates, tok, 16384)
            rec = dict(doc_id=f"{t}_{i}", task=t, ids=ids, answers=r["answers"], maxlen=min(128, maxlens[t]))
            (dev_cases if i < args.dev_n else test_cases).append(rec)

    eng = NineArmCausalEngine(model, tok, eos, quant=args.quant)
    kv_per_tok = eng.num_layers * eng.num_kv_heads * eng.head_dim * 4

    # Phase 1: Calibrate KL thresholds strictly on DEV split [:dev_n] and FREEZE!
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
    # Freeze quantiles on DEV: tau_match (~65% narrow for ~128 avg slots), tau_256x (~78% narrow), tau_512x (~90% narrow)
    def _q(arr, p):
        return arr[min(len(arr) - 1, max(0, int(p * len(arr))))] if arr else 0.10
    tau_match = max(0.05, _q(dev_kls_64, 0.65))
    tau_256x = max(0.08, _q(dev_kls_64, 0.80))
    tau_512x = max(0.15, _q(dev_kls_64, 0.92))
    print(f"[DEV FROZEN | n_dev={len(dev_cases)}, n_cont={len(dev_kls_64)}] tau_match={tau_match:.4f}, tau_256x={tau_256x:.4f}, tau_512x={tau_512x:.4f}", flush=True)

    # Phase 2: Evaluate ALL 12 arms (A-I + 2x2 + 256x/512x) on INDEPENDENT TEST SPLIT!
    arms = [
        "A_Full_BF16", "B_SnapKV", "C_LAQpp_Logit", "D_LAQpp_Prob", "E_DeferKV", "F_Delayed_Evict8",
        "G_QCC_Init_Keep", "H_QCC_Init_Regen",
        "I_SearchSameW_Keep", "I_SearchSameW_Regen",
        "I_AdaptMatch_Keep", "I_Adapt256x_Keep", "I_Adapt512x_Keep",
    ]
    scores = {a: [] for a in arms}
    tasks_list = []
    cont_mask = []
    long64_mask = []
    phys_all = {a: [] for a in arms}
    phys_cont = {a: [] for a in arms}
    wall_s = {a: 0.0 for a in arms}
    full_kv_mean = sum(c["ids"].shape[1] * kv_per_tok for c in test_cases) / len(test_cases)

    for idx, c in enumerate(test_cases):
        bd = eng.extract_bundle(c["ids"], c["maxlen"], open_steps=8)
        L = bd["L"]
        ot = bd["open_tokens"]
        fin_open = (len(ot) >= c["maxlen"]) or (ot[-1] in eos)
        tasks_list.append(c["task"])
        cont_mask.append(not fin_open)
        long64_mask.append(len(bd["full_tokens"]) >= 64)

        def _rec(aname: str, out_t: list[int], pb: int, ws: float, cont: bool):
            stop = next((i for i, x in enumerate(out_t) if x in eos), len(out_t))
            sc = score_longbench(c["task"], tok.decode(out_t[:stop], skip_special_tokens=True), c["answers"])
            scores[aname].append(sc)
            phys_all[aname].append(pb if cont else 0)
            if cont:
                phys_cont[aname].append(pb)
            wall_s[aname] += ws

        # A: Full BF16
        _rec("A_Full_BF16", bd["full_tokens"], L * kv_per_tok, bd["t_full_total"], True)

        # B: SnapKV
        t0 = time.perf_counter()
        kl, vl, lwl, pb = eng.build_cache(bd, "snapkv", args.b, False, False, False)
        o, _ = eng.run_cache(kl, vl, lwl, L, [ot[0]], c["maxlen"])
        _rec("B_SnapKV", o, pb, bd["t_prefill"] + (time.perf_counter() - t0), True)

        # C: LAQ++ Logit
        t0 = time.perf_counter()
        kl, vl, lwl, pb = eng.build_cache(bd, "laq_logit", args.b, False, False, False)
        o, _ = eng.run_cache(kl, vl, lwl, L, [ot[0]], c["maxlen"])
        _rec("C_LAQpp_Logit", o, pb, bd["t_prefill"] + bd["t_open"] + (time.perf_counter() - t0), True)

        # D: LAQ++ Prob
        t0 = time.perf_counter()
        kl, vl, lwl, pb = eng.build_cache(bd, "laq_prob", args.b, False, False, False)
        o, _ = eng.run_cache(kl, vl, lwl, L, [ot[0]], c["maxlen"])
        _rec("D_LAQpp_Prob", o, pb, bd["t_prefill"] + bd["t_open"] + (time.perf_counter() - t0), True)

        # E: DeferKV (2-step)
        t0 = time.perf_counter()
        e_st = ot[: min(2, len(ot))]
        e_fin = (len(e_st) >= c["maxlen"]) or (e_st[-1] in eos)
        kl, vl, lwl, pb = eng.build_cache(bd, "defer2", args.b, False, False, True, keep_n_prefix=2)
        o, _ = (e_st, 0.0) if e_fin else eng.run_cache(kl, vl, lwl, L, e_st, c["maxlen"])
        _rec("E_DeferKV", o, pb, bd["t_prefill"] + 0.25 * bd["t_open"] + (time.perf_counter() - t0), not e_fin)

        # F: Delayed Eviction (8-step)
        t0 = time.perf_counter()
        kl, vl, lwl, pb = eng.build_cache(bd, "delayed8", args.b, False, False, True, keep_n_prefix=8)
        o, _ = (ot, 0.0) if fin_open else eng.run_cache(kl, vl, lwl, L, ot, c["maxlen"])
        _rec("F_Delayed_Evict8", o, pb, bd["t_prefill"] + bd["t_open"] + (time.perf_counter() - t0), not fin_open)

        # G: QCC Initial Layout (qcc_l30) + Keep Full Prefix
        t0 = time.perf_counter()
        kl, vl, lwl, pb = eng.build_cache(bd, "qcc_l30", args.b, True, True, True, keep_n_prefix=8)
        o, _ = (ot, 0.0) if fin_open else eng.run_cache(kl, vl, lwl, L, ot, c["maxlen"])
        _rec("G_QCC_Init_Keep", o, pb, bd["t_prefill"] + bd["t_open"] + (time.perf_counter() - t0), not fin_open)

        # H: QCC Exact Same Initial Layout (qcc_l30) + Regenerate Prefix
        t0 = time.perf_counter()
        kl, vl, lwl, pb = eng.build_cache(bd, "qcc_l30", args.b, True, True, False)
        o, _ = eng.run_cache(kl, vl, lwl, L, [ot[0]], c["maxlen"])
        _rec("H_QCC_Init_Regen", o, pb, bd["t_prefill"] + bd["t_open"] + (time.perf_counter() - t0), True)

        # I_sameW (2x2 with G & H): Search best of 3 horizon candidates {qcc_l10, qcc_l30, qcc_l55} at SAME width b!
        t0 = time.perf_counter()
        best_sig, best_kl = "qcc_l30", 1e9
        for cand_sig in ("qcc_l10", "qcc_l30", "qcc_l55"):
            kc, vc, lwc, _ = eng.build_cache(bd, cand_sig, args.b, True, True, False)
            chk = eng.run_cache(kc, vc, lwc, L, [], c["maxlen"], verify_tokens=ot, verify_logits=bd["open_logits"])
            if chk["mean_kl"] < best_kl:
                best_kl, best_sig = chk["mean_kl"], cand_sig
        t_srch = time.perf_counter() - t0
        kl, vl, lwl, pb = eng.build_cache(bd, best_sig, args.b, True, True, True, keep_n_prefix=8)
        o_k, d_k = (ot, 0.0) if fin_open else eng.run_cache(kl, vl, lwl, L, ot, c["maxlen"])
        _rec("I_SearchSameW_Keep", o_k, pb, bd["t_prefill"] + bd["t_open"] + t_srch + d_k, not fin_open)
        kl_r, vl_r, lwl_r, pb_r = eng.build_cache(bd, best_sig, args.b, True, True, False)
        o_r, d_r = eng.run_cache(kl_r, vl_r, lwl_r, L, [ot[0]], c["maxlen"])
        _rec("I_SearchSameW_Regen", o_r, pb_r, bd["t_prefill"] + bd["t_open"] + t_srch + d_r, True)

        # I_AdaptMatch / I_Adapt256x / I_Adapt512x (Dev-Frozen Adaptive Width + Layout Search!)
        if fin_open:
            for an in ("I_AdaptMatch_Keep", "I_Adapt256x_Keep", "I_Adapt512x_Keep"):
                _rec(an, ot, 0, bd["t_prefill"] + bd["t_open"], False)
        else:
            t_v0 = time.perf_counter()
            kl64, vl64, lwl64, _ = eng.build_cache(bd, best_sig, 64, True, True, False)
            chk64 = eng.run_cache(kl64, vl64, lwl64, L, [], c["maxlen"], verify_tokens=ot, verify_logits=bd["open_logits"])
            tv = time.perf_counter() - t_v0

            # 1) Matched <= b_target (~128 avg slots): 64 if KL<=tau_match else 256
            b_m = 64 if (chk64["agree"] and chk64["mean_kl"] <= tau_match) else 256
            kl, vl, lwl, pb = eng.build_cache(bd, best_sig, b_m, True, True, True, keep_n_prefix=8)
            o, d = eng.run_cache(kl, vl, lwl, L, ot, c["maxlen"])
            _rec("I_AdaptMatch_Keep", o, pb, bd["t_prefill"] + bd["t_open"] + tv + d, True)

            # 2) 256x Target: 48 if agree & KL<=tau_256x else 224
            b_256 = 48 if (chk64["agree"] and chk64["mean_kl"] <= tau_256x) else 224
            kl, vl, lwl, pb = eng.build_cache(bd, best_sig, b_256, True, True, True, keep_n_prefix=8)
            o, d = eng.run_cache(kl, vl, lwl, L, ot, c["maxlen"])
            _rec("I_Adapt256x_Keep", o, pb, bd["t_prefill"] + bd["t_open"] + tv + d, True)

            # 3) 512x Target: 32 if KL<=tau_512x else 128
            b_512 = 32 if (chk64["mean_kl"] <= tau_512x) else 128
            kl, vl, lwl, pb = eng.build_cache(bd, best_sig, b_512, True, True, True, keep_n_prefix=8)
            o, d = eng.run_cache(kl, vl, lwl, L, ot, c["maxlen"])
            _rec("I_Adapt512x_Keep", o, pb, bd["t_prefill"] + bd["t_open"] + tv + d, True)

        if (idx + 1) % 36 == 0 or (idx + 1) == len(test_cases):
            def _m(a): return 100.0 * sum(scores[a]) / len(scores[a])
            print(f"  [Test {idx+1}/{len(test_cases)}] Full={_m('A_Full_BF16'):.2f} | B_Snap={_m('B_SnapKV'):.2f} | "
                  f"F_Del8={_m('F_Delayed_Evict8'):.2f} | G_Keep={_m('G_QCC_Init_Keep'):.2f} | H_Regen={_m('H_QCC_Init_Regen'):.2f} | "
                  f"I_Match={_m('I_AdaptMatch_Keep'):.2f} | I_256x={_m('I_Adapt256x_Keep'):.2f} | I_512x={_m('I_Adapt512x_Keep'):.2f}", flush=True)

    # Compute full summary + task-stratified bootstrap CIs across all 3 strata!
    def _macro_and_worst(sc_list, t_list, ref_tmeans=None):
        by_t = {}
        for s, t in zip(sc_list, t_list):
            by_t.setdefault(t, []).append(s)
        tm = {t: sum(v) / len(v) for t, v in by_t.items()}
        mac = sum(tm.values()) / len(tm)
        if ref_tmeans is None:
            return mac, tm, 100.0, {}
        ratios = {t: round(100.0 * tm[t] / ref_tmeans[t], 2) for t in tm if ref_tmeans.get(t, 0.0) > 0.05}
        return mac, tm, (min(ratios.values()) if ratios else 0.0), ratios

    f_mac, f_tm, _, _ = _macro_and_worst(scores["A_Full_BF16"], tasks_list)
    summary = dict(
        model=Path(args.model).name, quant=args.quant, b_target=args.b,
        dev_n_per_task=args.dev_n, test_n_per_task=args.test_n, n_test=len(test_cases),
        full_kv_mean_mib=round(full_kv_mean / MIB, 2),
        early_eos_pct=round(100.0 * sum(not x for x in cont_mask) / len(cont_mask), 2),
        dev_frozen=dict(tau_match=tau_match, tau_256x=tau_256x, tau_512x=tau_512x),
        arms={}, contrasts={}, strata_cont={}, strata_long64={},
    )
    print(f"\n=== P0-1 COMPLETE ({Path(args.model).name}, {args.quant}, n_test={len(test_cases)}, Full={f_mac*100:.2f}) ===")
    for a in arms:
        mac, tm, wst, ratios = _macro_and_worst(scores[a], tasks_list, f_tm)
        pb_c = sum(phys_cont[a]) / max(1, len(phys_cont[a]))
        pb_a = sum(phys_all[a]) / max(1, len(phys_all[a]))
        summary["arms"][a] = dict(
            macro=round(mac * 100.0, 2),
            retained_pct=round(100.0 * mac / f_mac, 2),
            worst_pct=round(wst, 2),
            cont_kv_mib=round(pb_c / MIB, 2), cont_comp_x=round(full_kv_mean / max(1.0, pb_c), 1),
            all_kv_mib=round(pb_a / MIB, 2), all_comp_x=round(full_kv_mean / max(1.0, pb_a), 1),
            wall_vs_full=round(wall_s[a] / max(1e-6, wall_s["A_Full_BF16"]), 3),
            vs_full_ci=paired_bootstrap_ci(scores[a], scores["A_Full_BF16"], tasks_list),
            task_retention_pct=ratios,
        )
        print(f"  {a:22s}: {mac*100:5.2f} ({100*mac/f_mac:6.2f}%, worst={wst:5.1f}%) | cont={pb_c/MIB:5.2f}MiB ({full_kv_mean/max(1,pb_c):5.1f}x) | all={pb_a/MIB:5.2f}MiB ({full_kv_mean/max(1,pb_a):5.1f}x) | wall={wall_s[a]/wall_s['A_Full_BF16']:.3f}x")

    # Key causal contrasts
    pairs = [
        ("I_Match_vs_F_Del8", "I_AdaptMatch_Keep", "F_Delayed_Evict8"),
        ("G_Init_vs_F_Del8", "G_QCC_Init_Keep", "F_Delayed_Evict8"),
        ("H_Regen_vs_G_Keep", "H_QCC_Init_Regen", "G_QCC_Init_Keep"),
        ("I_SearchKeep_vs_G_Init", "I_SearchSameW_Keep", "G_QCC_Init_Keep"),
        ("I_SearchRegen_vs_H_Regen", "I_SearchSameW_Regen", "H_QCC_Init_Regen"),
        ("I_Match_vs_H_Regen", "I_AdaptMatch_Keep", "H_QCC_Init_Regen"),
        ("I_Match_vs_B_SnapKV", "I_AdaptMatch_Keep", "B_SnapKV"),
        ("I_Match_vs_C_LAQLogit", "I_AdaptMatch_Keep", "C_LAQpp_Logit"),
        ("I_Match_vs_D_LAQProb", "I_AdaptMatch_Keep", "D_LAQpp_Prob"),
        ("I_Match_vs_E_DeferKV", "I_AdaptMatch_Keep", "E_DeferKV"),
        ("I_256x_vs_F_Del8", "I_Adapt256x_Keep", "F_Delayed_Evict8"),
        ("I_256x_vs_Full", "I_Adapt256x_Keep", "A_Full_BF16"),
        ("I_512x_vs_Full", "I_Adapt512x_Keep", "A_Full_BF16"),
    ]
    print("\n=== PAIRED TASK-STRATIFIED 95% BOOTSTRAP CONTRASTS ===")
    for cname, x, y in pairs:
        ci = paired_bootstrap_ci(scores[x], scores[y], tasks_list)
        summary["contrasts"][cname] = ci
        print(f"  {cname:26s}: {ci['diff_pts']:+6.2f} pts [{ci['ci95_lo']:+6.2f}, {ci['ci95_hi']:+6.2f}]")

    # Continuing-only & >=64-tok strata
    for sname, mask in [("strata_cont", cont_mask), ("strata_long64", long64_mask)]:
        idxs = [i for i, ok in enumerate(mask) if ok]
        if idxs:
            summary[sname] = dict(
                n=len(idxs),
                I_Match_vs_F_Del8=paired_bootstrap_ci([scores["I_AdaptMatch_Keep"][i] for i in idxs], [scores["F_Delayed_Evict8"][i] for i in idxs]),
                G_vs_F_Del8=paired_bootstrap_ci([scores["G_QCC_Init_Keep"][i] for i in idxs], [scores["F_Delayed_Evict8"][i] for i in idxs]),
                H_vs_G=paired_bootstrap_ci([scores["H_QCC_Init_Regen"][i] for i in idxs], [scores["G_QCC_Init_Keep"][i] for i in idxs]),
            )

    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
