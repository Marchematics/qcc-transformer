"""Query-compiled retention: a bounded exact-KV decode cache.

This module is the shipped form of the retention law measured in
``benchmarks/benchmark_bounded_decode_frontier.py`` and documented in
``docs/REPORT.md``.  It is a *cache policy*, not
an attention approximation: prefill runs the model's own exact causal attention,
the cache is then compiled down to a fixed number of slots per
``(layer, kv-head)``, and decode computes exact softmax attention over whatever
survived.  No parameter is added and the pretrained checkpoint is untouched.

Three selection signals are combined by the default ``blend_lex`` policy:

* an **observation window** — the attention that the last ``observation_window``
  prompt tokens (for a question-answering prompt, the question itself) pay to
  every key, which is causal because those tokens are the end of the prompt;
* **accumulated attention mass** — attention received throughout exact prefill,
  rank-blended with the observation signal so summaries also retain content
  not emphasized by the final query;
* **lexical anchors** — the token spans of the question's rare strings (keys,
  UUIDs, long numbers) wherever they appear earlier in the prompt, optionally
  following assignment chains for value-tracking tasks.

The retained width is uniform by construction (``budget + lex_cap`` slots for
every head, layer and request) so that a single 2-D attention mask can describe
a batch of them.

Usage::

    from qcc_transformer.retention import RetentionConfig, compile_bounded_cache
    config = RetentionConfig(budget=4096, lex_cap=512)
    cache, logits = compile_bounded_cache(model, input_ids, config)
    # decode against `cache` exactly as against any other HF cache
"""

from __future__ import annotations

import inspect
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

import torch

from qcc_transformer.arch_resolve import (
    resolve_decoder_layers as _decoder_layers,
    resolve_rotary as _rotary,
    resolve_text_config as _text_config,
)
import torch.nn.functional as F

from qcc_transformer.preallocated_cache import preallocated_cache_for

__all__ = [
    "RetentionConfig",
    "fixed_rope_length",
    "forward_accepts",
    "observation_scores",
    "lexical_anchors",
    "select_indices",
    "prune_cache",
    "compile_bounded_cache",
]


@dataclass
class RetentionConfig:
    """Retention budget and selection settings."""

    budget: int = 4096
    # Weight of the accumulated-attention ranking in the default filler signal.
    blend_alpha: float = 0.5
    #: Fuse the accumulated-attention ranking into the selection by rank. **Default on**, because the
    #: observation window alone loses summarisation: measured on gov_report, 0.72 of Full-KV against
    #: 0.97 with the fusion, and shipping the observation-only path is what made a near-lossless method
    #: report 0.9632 nine-task retention instead of 0.9961.
    fuse_blend: bool = True
    # how `blend_lex` combines the two filler rankings: `mean` weights them, `union` keeps
    # whatever either signal ranks highly
    blend_mode: str = "mean"
    observation_window: int = 64
    attention_sinks: int = 4
    recent_fraction: float = 0.25
    #: Pooling width over the observation window's attention profile. Tuning it to 5 was tried and
    #: reverted: it lifts hotpotqa from 0.3553 to 0.3955 (+11%) but costs 2wikimqa 0.3690 -> 0.3060
    #: (-17%), taking the QCC/Full retention across those tasks from 0.9346 to 0.8130. A per-task
    #: optimum is not a default; the trade is recorded here so it is not rediscovered as an improvement.
    pool: int = 7
    #: Dilation of the score profile. **Off by default**, because a max-pool over a 9-wide window
    #: spreads each attention peak sideways: on narrative-style questions, where several similar
    #: entities appear, it pulls all of them into the retained set and dilutes the one that answers
    #: the question.  Measured on Qwen2.5-3B at budget 1024, 30 records per task:
    #:
    #:   task          dilate=9   dilate=1
    #:   2wikimqa        0.881      0.866
    #:   gov_report      0.847      0.855
    #:   hotpotqa        0.980      0.998
    #:   narrativeqa     0.711      0.843     <- the failure the dilation caused
    #:   mean retention  0.854      0.890
    #:
    #: Only 2wikimqa loses, and by less than narrativeqa gains.  `--dilate 9` restores the old
    #: behaviour for reproducing earlier runs.
    dilate: int = 1
    #: Anchor channel width.  Set to -1 for ``lex_cap_auto``.
    lex_cap: int = 512
    #: Derive the anchor width from the budget instead of fixing it.
    #:
    #: A fixed 512 is wrong at both ends of the budget range.  At a 64-slot budget the anchors are
    #: what makes the method work at all: 1B multikey single-fact retrieval goes from 0.250 (64 slots,
    #: no anchors) to 1.000 (64 + 512).  At a 1024-slot budget they are a net loss, because 512 slots
    #: is half the working set and multi-hop questions cannot spend it on literal matches: measured on
    #: hotpotqa, 1B, budget 1024 - with 512 anchors 0.2373, without 0.2750 (+16%), against SnapKV
    #: 0.3017 and Full-KV 0.3169.  The anchors crowd out the attention signal that multi-hop needs.
    #:
    #: The rule below gives anchors at most half the budget, and at least 512 below a 512 budget,
    #: which reproduces both measured optima.
    lex_cap_auto: bool = True
    #: Vary the anchor width per prompt by how many literal evidence cues the question names,
    #: instead of applying one global constant to every task.  Off by default so existing runs
    #: reproduce; see ``adaptive_lex_cap`` for the measured basis of the rule.
    lex_cap_adaptive: bool = False
    #: Allocate the anchor width from the concentration of the observation-window scores instead of
    #: from a constant.  Measured motivation (artifacts/G10_mechanism_ablation.json, n=100): at equal
    #: kept slots the observation-only compile scores 0.3596 against the shipped blend's 0.3477 on
    #: 2wikimqa, i.e. the 256-of-1280 anchor reservation is a net loss there, while on hotpotqa the
    #: same reservation is neutral-to-positive.  One constant cannot be right for both, so the width
    #: has to follow the prompt.
    lex_cap_from_attention: bool = False
    #: Fraction of the observation mass that must sit inside the top-``budget`` positions before the
    #: attention channel is considered to have already found the evidence, in which case the anchor
    #: channel is given nothing.  Only read when ``lex_cap_from_attention`` is set.
    #: Calibrated on measured values, not guessed: 2wikimqa lands at 0.127-0.138 and hotpotqa at
    #: 0.057-0.081, and the ablation says the anchor reservation hurts the first and is neutral-to-
    #: positive on the second.  Above the threshold the anchors get nothing; just below it they get
    #: half; below that the full width.
    #: Raw fraction of observation mass inside the top-``budget`` positions.  0.11 sits between the
    #: two measured regimes: 2wikimqa 0.127-0.138 (concentrated) and hotpotqa 0.057-0.081 (dispersed).
    lex_cap_attention_threshold: float = 0.11
    #: Number of top positions used to measure concentration.  Fixed and small on purpose (see
    #: attention_concentration): tying it to the budget made the measure track prompt length.
    lex_cap_peak_positions: int = 64
    #: Gate the mass-ranking blend on the same concentration signal (see blend_from_concentration).
    blend_from_attention: bool = False
    lex_context_left: int = 16
    lex_context_right: int = 32
    chain_hops: int = 0
    #: Fraction of the anchor budget reserved for chained (second-hop) sites when ``chain_hops > 0``.
    #: Zero by default, i.e. the historical behaviour, because the reservation did NOT pay for itself in
    #: measurement: hotpotqa at 32K with 720 kept slots scored 80.6% retention with the reservation and
    #: 81.9% at 400 slots WITHOUT it being the limiting factor - 400 and 720 slots both sit on the same
    #: ~81% plateau, so the anchor split was not what held them back.  Keep it available for the
    #: synthetic key/value families, where the chain is known to matter, but do not change the default
    #: on the strength of a hypothesis that a measurement then refused.
    chain_budget_share: float = 0.0
    #: How the chain-hop walker decides an entity is worth following.  ``assigned`` requires a
    #: ``NAME = value`` in the passage (synthetic key/value contexts); ``mentioned`` follows any entity
    #: that co-occurs with the question's terms (prose, which is what multi-hop QA is written in);
    #: ``auto`` picks ``assigned`` when the prompt has assignments and ``mentioned`` otherwise.
    chain_trigger: str = "auto"
    min_word_len: int = 6
    min_number_len: int = 4
    max_occurrences: int = 8
    anchor_mode: str = "pattern"    # "pattern" | "rare" | "both"
    min_anchor_len: int = 3
    prefill_chunk: int = 8192
    key_chunk: int = 4096
    scoring: str = "last"          # "last" | "mean" | "max" | "vote"
    #: Reserve this many slots for a uniformly spaced "coverage backbone" across the prompt, in addition to the
    #: importance-ranked selection.  Zero keeps the historical behaviour.  The motivation is measured: with an
    #: adequate decode budget the nine-task blend keeps 97.97% of Full-KV (G48) and the loss concentrates in the
    #: summarisation tasks - gov_report loses 3.3 points, the largest single loss.  A summary needs the whole
    #: document at reduced resolution, which is a coverage requirement rather than an importance ranking, and no
    #: amount of tuning the importance channel produces it.
    coverage_slots: int = 0
    #: Iterative ("two-pass") compilation: decode this many tokens from the first selection, take the entities
    #: that prefix names, resolve them back to their positions in the prompt, and re-select with them added to
    #: the anchor set.  Zero keeps one-pass behaviour.  The motivation is measured: on 2wikimqa QCC keeps 84.4%
    #: of Full-KV at 704 slots while SnapKV keeps 98.4%, and removing the recency prior, widening the chain
    #: budget or doubling the working set all leave that gap intact (artifacts/G42).  A query-conditioned
    #: selector cannot see a second hop that only the bridge entity names, so the bridge has to come from a
    #: first read.
    two_pass_prefix: int = 0
    #: Cap on how many bridge positions the second pass may add to the anchor set.
    two_pass_max_entities: int = 8
    #: Multiplicative recency prior on the observation score: a position at relative depth d gets
    #: ``1 + prior_strength * d``.  Zero keeps the historical behaviour.  The prior exists because the
    #: attention channel can spend up to 66% of the working set on text that lexically matches the
    #: question but is not the document - measured on padded prompts, where 3 of 20 put 48-66% of a
    #: 1040-slot budget into the prepended rows (artifacts/G27).  Three attempts to fix that by changing
    #: how attention is AGGREGATED all failed, which is what points at a position signal instead.
    prior_strength: float = 0.0
    #: with scoring="vote", the fraction of a query's PEAK weight a position must reach to earn
    #: that query's vote
    vote_ratio: float = 0.05
    #: with scoring="vote", a query only votes when its own peak holds more than 1/vote_top_k of its
    #: mass - i.e. only concentrated queries count, which is what stops diffuse queries from flooding
    #: the vote (measured: without this the off-topic share went from 9.8% to 62%)
    vote_top_k: int = 64
    # Retained UNIT, not the ranking signal. 0 (default) keeps individual tokens,
    # which is the shipped behaviour. A value >1 keeps whole blocks of that size,
    # scored by their best token, so a partially-relevant block is never split.
    # Mandatory positions retain their whole blocks first; the remaining budget
    # is rounded up by at most one block. Scattered pins can therefore require
    # more than target_slots, rather than silently losing mandatory state.
    # Published block-granular retention (Quest, ICML 2024) uses 16; measured on
    # Qwen2.5-3B/hotpotqa it reaches 0.995 of Full-KV where token-granular top-k
    # reaches 0.954, which is why this is worth being able to switch on.
    select_block: int = 0
    # Positions that must survive selection and are charged OUTSIDE ``budget``.
    # Used for state that is not interchangeable with text: image patches in a
    # vision-language prompt, where the question's attention is a poor guide to
    # which regions matter and no spatial relevance signal is available yet.
    # With these set, ``budget`` sizes the *text* working set while every pinned
    # patch is retained at its original position and rotary phase, so visual
    # state stays exact and only the textual state is compressed.
    pinned_positions: tuple[int, ...] = ()
    # The original observation-only compiler remains available explicitly for
    # historical reproductions and the quarantined engine's alignment checks.
    policy: str = "blend_lex"      # "blend_lex" | "observation"
    # Opt-in lexical allocation; legacy preserves previously measured runs.
    #: Carried for callers that stash forward kwargs on the config; nothing in this repository reads
    #: it.  Kept rather than deleted because a dataclass field removal changes the positional
    #: constructor signature, and external callers constructing RetentionConfig positionally would
    #: silently shift their arguments.
    _forward_args: dict = field(default_factory=dict, repr=False)

    @property
    def target_slots(self) -> int:
        # Pinned slots sit outside the budget: the caller asked for a text
        # working set of ``budget`` and separately requires these positions.
        return self.budget + self.effective_lex_cap + len(self.pinned_positions)

    @property
    def effective_lex_cap(self) -> int:
        """Anchor width actually used.  See ``lex_cap_auto`` for why a fixed 512 is wrong."""
        if self.lex_cap < 0:
            return 0
        if not self.lex_cap_auto:
            return self.lex_cap
        # The anchor channel must never outweigh the attention channel.  A fixed 512 was doubly wrong:
        # at a 256-slot budget it gave anchors 512 slots against attention's 256 - two thirds of the
        # working set - and the first matched-state comparison (Qwen2.5-3B, 768 slots both arms, 30
        # records per task) showed QCC 19% behind SnapKV: 0.2586 against 0.3191, winning only
        # gov_report.  Anchors are a channel for literal evidence, not a replacement for attention.
        #
        # At or below 512 the cap is the budget itself, so the two channels are equal at worst; above
        # it a quarter of the budget, which is where the hotpotqa measurement put the optimum.
        if self.budget <= 512:
            return min(self.lex_cap, self.budget)
        return min(self.lex_cap, max(64, self.budget // 4))

    @property
    def recent_window(self) -> int:
        return max(1, int(self.budget * self.recent_fraction))

    def adaptive_lex_cap(self, n_evidence_cues: int, has_question: bool = True) -> int:
        """Anchor width for one prompt, given how many literal evidence cues it names.

        The fixed ``effective_lex_cap`` is a compromise and the measurements say it is a bad one in
        both directions:

          * single-fact retrieval needs anchors to work at all: 1B multikey goes 0.250 -> 1.000 at a
            64-slot budget when 512 anchor slots are added;
          * multi-hop retrieval is hurt by them: Qwen2.5-3B/hotpotqa at budget 1024 measures 0.2373
            with 512 anchors against 0.2750 without (+16%), because 512 slots is half the working set
            and the attention signal multi-hop needs is crowded out.

        One constant cannot be right for both, so the width follows the evidence demand.  A question
        naming one rare key is a lookup and gets the full anchor channel; a question naming many
        entities is multi-hop and the anchors mostly point at distractors, so the channel shrinks.

        **Summarisation must not be treated as "no cues".**  A pure summarisation prompt has no
        question at all (`gov_report`'s `input` is the empty string), so the cue counter would run over
        the report's own tail and report 9-11 "cues" - all of them body text.  Applying the multi-hop
        shrink to that measured 0.3131 against 0.3539 for the fixed width on gov_report (9 of 11
        records worse): the anchors were not pointing at distractors, they were the only thing keeping
        the report's entities in the working set.  So when there is no question, the adaptive rule
        stands down and keeps the full channel; `has_question` carries that distinction, and
        `lexical_anchors` passes whether a real question span exists.

        This is a monotone rule, not a fitted curve: it only has to be right at the two measured
        optima and not wrong in between.
        """
        if self.lex_cap < 0:
            return 0
        full = self.effective_lex_cap
        if not getattr(self, "lex_cap_adaptive", False):
            return full
        if not has_question:
            # No question to anchor: keep the full channel.  The cue count here would be counting the
            # document's own tail, which is not evidence demand at all.
            return full
        cues = max(0, int(n_evidence_cues))
        if cues == 0:
            return full
        if cues <= 2:
            return full
        if cues <= 8:
            return max(64, full // 2)
        # Many cues: multi-hop or many-distractor retrieval.  Anchors still help find the hops, but
        # they must not take over the working set.
        return max(32, full // 4)


_FORWARD_ARGS: dict[int, set[str]] = {}


def forward_accepts(model, name: str) -> bool:
    """Whether ``model.forward`` advertises ``name``.

    Older remote-code checkpoints (Phi-3/Phi-4) do not accept ``cache_position``
    and reject it rather than ignoring it.
    """
    key = id(model)
    if key not in _FORWARD_ARGS:
        try:
            _FORWARD_ARGS[key] = set(inspect.signature(model.forward).parameters)
        except (TypeError, ValueError):
            _FORWARD_ARGS[key] = set()
    return name in _FORWARD_ARGS[key]


def _model_kwargs(model, **kwargs):
    return {k: v for k, v in kwargs.items()
            if v is not None and forward_accepts(model, k)}


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


@torch.no_grad()
def prefill_capture(model, input_ids: torch.Tensor, observation_window: int,
                    chunk_size: int, cache=None, forward_kwargs: dict | None = None):
    """Exact chunked prefill, capturing only the observation-window inputs.

    Feeding the prompt in fixed chunks with a growing KV cache and absolute
    position ids is algebraically the same causal prefill as one long forward
    pass, but activation memory stays ``O(chunk)`` and only ``O(obs * d)`` hidden
    state per layer is retained.

    ``cache`` may be supplied; :func:`_compile_one` passes a preallocated one, since
    a `DynamicCache` grows by ``torch.cat`` and therefore holds the old and the new
    cache at once - 12.0 GiB each at 1M on a 0.5B checkpoint, which does not fit
    beside the weights on a 24 GiB card.
    """
    from transformers import DynamicCache

    tails: dict[int, torch.Tensor] = {}
    handles = []
    for i, layer in enumerate(_decoder_layers(model)):
        def make(idx):
            def hook(module, args, kwargs, output):
                h = args[0] if args else kwargs.get("hidden_states")
                h = h.detach()
                prev = tails.get(idx)
                tails[idx] = (h if prev is None
                              else torch.cat([prev, h], dim=1)[:, -observation_window:, :])
            return hook
        handles.append(layer.self_attn.register_forward_hook(make(i), with_kwargs=True))

    total = input_ids.shape[1]
    if cache is None:
        cache = DynamicCache()
    last_logits = None
    # Extra forward kwargs (pixel_values, image_grid_thw) supplied by a caller
    # that has multimodal inputs to pass.  When present, the chunked path below
    # is not usable: a vision model expands its image placeholders into many
    # patches *inside* its own forward, so input_ids chunks no longer line up
    # with the sequence the model actually attends over, and M-RoPE needs a
    # three-route position tensor rather than the 1-D ``arange`` built here.
    # Such a caller therefore runs as a single chunk and lets the model build its
    # own positions, which is exactly what it does when ``position_ids`` is
    # omitted.  Requesting both is an error rather than a silent approximation.
    extra = dict(forward_kwargs or {})
    if extra and total > chunk_size:
        raise ValueError(
            f"multimodal forward kwargs require a single prefill chunk: "
            f"sequence {total} exceeds chunk {chunk_size}")
    try:
        for start in range(0, total, chunk_size):
            end = min(total, start + chunk_size)
            segment = input_ids[:, start:end]
            mask = torch.ones(1, end, device=input_ids.device, dtype=torch.long)
            if extra:
                out = model(segment, **_model_kwargs(
                    model, past_key_values=cache, attention_mask=mask,
                    use_cache=True), **extra)
            else:
                positions = torch.arange(start, end, device=input_ids.device)
                out = model(segment, **_model_kwargs(
                    model, past_key_values=cache, attention_mask=mask,
                    position_ids=positions.unsqueeze(0), cache_position=positions,
                    use_cache=True))
            last_logits = out.logits[:, -1:]
    finally:
        for handle in handles:
            handle.remove()
    return cache, last_logits, tails


def _head_dim(model, attn) -> int:
    return int(getattr(attn, "head_dim",
                       _text_config(model).hidden_size // _text_config(model).num_attention_heads))


def _scaling(attn, head_dim: int) -> float:
    return float(getattr(attn, "scaling", head_dim ** -0.5))


def _query_states(attn, hidden: torch.Tensor, num_heads: int,
                  head_dim: int) -> torch.Tensor:
    """``(num_heads, T, head_dim)`` queries of one layer, before rotary.

    Handles a split ``q_proj`` and the Q slice of a fused ``qkv_proj`` (Phi-3),
    plus a per-head ``q_norm`` (Qwen3) that is applied before RoPE.
    """
    if hasattr(attn, "q_proj"):
        query = attn.q_proj(hidden)
    else:
        weight = attn.qkv_proj.weight[: num_heads * head_dim]
        bias = getattr(attn.qkv_proj, "bias", None)
        query = F.linear(hidden, weight,
                         None if bias is None else bias[: num_heads * head_dim])
    query = query.view(hidden.shape[0], num_heads, head_dim).transpose(0, 1)
    norm = getattr(attn, "q_norm", None)
    return query if norm is None else norm(query)


def _cos_sin(model, attn, x: torch.Tensor, positions: torch.Tensor):
    """``(1, T, head_dim)`` rotary tables from whichever module owns them.

    Llama/Qwen keep them on the model, Phi-3 on each attention module.
    """
    module = _rotary(model, attn)
    cos, sin = module(x, positions.unsqueeze(0))
    return cos[0].unsqueeze(0), sin[0].unsqueeze(0)


class _PinnedRope(torch.nn.Module):
    """Rotary embedding with its factor-selecting length pinned."""

    def __init__(self, inner, seq_len: int):
        super().__init__()
        self.inner = inner
        self.seq_len = seq_len

    def forward(self, x, position_ids, seq_len=None):
        del seq_len
        return self.inner(x, position_ids, seq_len=self.seq_len)


@contextmanager
def fixed_rope_length(model, total_length: int):
    """Make chunked prefill rope-identical to a one-pass prefill.

    Phi-3.5's LongRoPE picks its short factors for any call whose length is at
    most ``original_max_position_embeddings`` and its long factors above that.
    A chunked prefill therefore gives the early chunks the *short* factors while
    a one-pass forward over the whole prompt would give every position the long
    ones.  Pinning every rotary call to the true prompt length restores the
    one-pass semantics; models without ``longrope`` scaling are untouched and
    the context manager yields whether it changed anything.  Both arms of a
    comparison must run inside the same context.
    """
    _cfg = _text_config(model)
    scaling = getattr(_cfg, "rope_scaling", None) or {}
    original = getattr(_cfg, "original_max_position_embeddings", None)
    if scaling.get("type") != "longrope" or original is None or total_length <= original:
        yield False
        return
    swapped = []
    for layer in _decoder_layers(model):
        attention = getattr(layer, "self_attn", None)
        rope = getattr(attention, "rotary_emb", None)
        if rope is None:
            continue
        attention.rotary_emb = _PinnedRope(rope, int(total_length))
        swapped.append((attention, rope))
    try:
        yield True
    finally:
        for attention, rope in swapped:
            attention.rotary_emb = rope


@torch.no_grad()
def _prior_scale(strength: float, length: int, device) -> torch.Tensor:
    """Multiplicative recency prior: position at relative depth d is scaled by ``1 + strength*d``.

    Factored out of both scoring paths because they are written separately - the ``last`` path returns via
    ``continue`` and the shared tail never runs for it.  The first implementation put the multiply only on the
    shared tail, which made ``prior_strength`` inert on the default path: identical scores at strength 0, 1, 3
    and 8.  One helper, called from both, keeps that from recurring.

    ``strength == 0`` returns exactly ones, so the default is bit-identical to the pre-prior behaviour.
    """
    strength = float(strength or 0.0)
    depth = torch.linspace(0.0, 1.0, length, device=device)
    if strength <= 0.0:
        return torch.ones_like(depth)
    return 1.0 + strength * depth


def observation_scores(model, captured: dict[int, torch.Tensor], cache,
                       length: int, config: RetentionConfig) -> list[torch.Tensor]:
    """Per ``(layer, kv-head)`` key importance from the observation window."""
    num_heads = _text_config(model).num_attention_heads
    kv_heads = cache.layers[0].keys.shape[1]
    group = num_heads // kv_heads
    key_positions = torch.arange(length, device=cache.layers[0].keys.device)
    neg = -1e30
    scores = []
    for layer_idx, layer in enumerate(cache.layers):
        hidden = captured[layer_idx]
        n_obs = hidden.shape[1]
        attn = _decoder_layers(model)[layer_idx].self_attn
        head_dim = _head_dim(model, attn)
        scale = _scaling(attn, head_dim)
        query = _query_states(attn, hidden[0], num_heads, head_dim)
        positions = torch.arange(length - n_obs, length, device=hidden.device)
        cos, sin = _cos_sin(model, attn, hidden, positions)
        query = _apply_rope(query, cos, sin)
        keys = layer.keys[0]

        grouping = (kv_heads, group, n_obs, head_dim)
        if config.scoring == "last":
            # for a fixed query the softmax denominator is constant across keys,
            # so ranking by the raw final-query score equals ranking by weight.
            # The singleton query axis is kept so that this is the *same*
            # contraction as the mean/max path (and as the benchmark harness),
            # not merely the same arithmetic: an algebraically equal einsum with
            # a different operand shape rounds differently and flips near-ties.
            parts = []
            final_query = query.reshape(grouping)[:, :, -1:, :]
            for start in range(0, length, config.key_chunk):
                end = min(length, start + config.key_chunk)
                logits = torch.einsum("hgod,hld->hgol", final_query.float(),
                                      keys[:, start:end].float()) * scale
                valid = key_positions[start:end][None, :] <= positions[-1]
                logits = logits.masked_fill(~valid[None, None, :, :], neg).amax(dim=1)
                parts.append(logits[:, 0, :])
            acc = torch.cat(parts, dim=1)
            # `last` is the DEFAULT scoring path and it `continue`s past the shared tail below, so the
            # prior has to be applied here too - otherwise prior_strength is silently inert, which is
            # exactly what happened on the first run (identical results at strength 0, 1, 3 and 8).
            acc = acc * _prior_scale(getattr(config, "prior_strength", 0.0), acc.shape[-1], acc.device)
            scores.append(acc)
            continue

        # Block the observation dimension as well as the key dimension.  The score block is
        # [kv_heads, group, n_obs, key_chunk]; taking every observation query at once asks for 3.46 GiB
        # on a 15K prompt and dies (reproduced), while the last-query path survives because it keeps a
        # singleton query axis.  Both reductions here are over queries, so reducing blockwise is the
        # same arithmetic.
        qf = query.reshape(kv_heads, group, n_obs, head_dim)
        # Block the observation dimension as well as the key dimension.  The score block is
        # [kv_heads, group, n_obs, key_chunk]; taking all observation queries at once asks for
        # gigabytes on a long prompt and is what made scoring="mean"/"max" die with an OOM while
        # scoring="last" worked (that path keeps a singleton query axis).  The reduction is a
        # sum and a max over queries, so reducing blockwise is the same arithmetic.
        acc = torch.zeros((kv_heads, length), device=hidden.device)
        q_block = 16
        for qs in range(0, n_obs, q_block):
            qe = min(n_obs, qs + q_block)
            q_sub = qf[:, :, qs:qe, :]
            m = qe - qs
            running_max = torch.full((kv_heads, group, m), neg, device=hidden.device)
            denominator = torch.zeros_like(running_max)
            for start in range(0, length, config.key_chunk):
                end = min(length, start + config.key_chunk)
                logits = torch.einsum("hgod,hld->hgol", q_sub.float(),
                                      keys[:, start:end].float()) * scale
                valid = key_positions[start:end][None, :] <= positions[qs:qe].unsqueeze(1)
                logits = logits.masked_fill(~valid[None, None, :, :], neg)
                block_max = logits.amax(dim=-1)
                new_max = torch.maximum(running_max, block_max)
                probs = (logits - new_max[..., None]).masked_fill(
                    ~valid[None, None, :, :], float("-inf"))
                denominator = denominator * torch.exp(running_max - new_max) + torch.exp(probs).sum(dim=-1)
                running_max = new_max
            for start in range(0, length, config.key_chunk):
                end = min(length, start + config.key_chunk)
                logits = torch.einsum("hgod,hld->hgol", q_sub.float(),
                                      keys[:, start:end].float()) * scale
                valid = key_positions[start:end][None, :] <= positions[qs:qe].unsqueeze(1)
                logits = logits.masked_fill(~valid[None, None, :, :], neg)
                weights = torch.exp(logits - running_max[..., None]) / denominator[..., None]
                weights = weights.masked_fill(~valid[None, None, :, :], 0.0)
                if config.scoring == "vote":
                    # TOP-K VOTING.  A position's score is the number of observation queries that rank
                    # it inside their own top-K, and only queries that are CONCENTRATED get a vote at
                    # all.  Both halves are needed: the previous two attempts failed because a diffuse
                    # query votes for thousands of positions, so counting votes measured diffuseness
                    # rather than evidence - a uniform threshold took the off-topic share from 9.8% to
                    # 62.2%, and a per-query relative-peak threshold to 64.2%.  Requiring the query's
                    # own peak to hold more than 1/vote_top_k of its mass removes those queries instead
                    # of reweighting them.
                    top_k = float(getattr(config, "vote_top_k", 64))
                    peak = (1.0 / denominator).clamp_min(1e-12)         # max weight per query
                    concentrated = peak > (1.0 / top_k)                 # [kv_heads, group, m]
                    hit = weights > (float(getattr(config, "vote_ratio", 0.05)) * peak[..., None])
                    acc[:, start:end] += (hit & concentrated[..., None]).to(torch.float32).sum(dim=(1, 2))
                elif config.scoring == "mean":
                    acc[:, start:end] += weights.sum(dim=(1, 2))
                else:
                    acc[:, start:end] = torch.maximum(acc[:, start:end],
                                                    weights.amax(dim=(1, 2)))
        if config.scoring == "mean":
            acc = acc / float(group * max(1, n_obs))
        acc = acc * _prior_scale(getattr(config, "prior_strength", 0.0), acc.shape[1], acc.device)
        scores.append(acc)
    return scores


def attention_concentration(scores, config: "RetentionConfig") -> float | None:
    """Fraction of the observation mass that lands inside the ``budget`` best positions.

    One number, used by two decisions: how wide the anchor reservation should be, and whether the
    mass ranking should be blended in at all.  Measured on 2wikimqa it is 0.127-0.138 and on
    hotpotqa 0.057-0.081, and the ablations say the two tasks want opposite treatment on both
    decisions, so a fixed constant for either one cannot be right.
    """
    if not scores:
        return None
    sc = scores[0].reshape(-1).float()
    if sc.numel() == 0:
        return None
    total = float(sc.sum())
    if total <= 0:
        return None
    # A small FIXED number of positions, not the budget: the budget varies with the operating point and
    # the top-budget fraction therefore measures mostly the length.  A fixed local window makes the
    # uniform expectation (k/n) essentially equal across prompt lengths at this scale - 64/15000 vs
    # 64/17000 differ by 12% - so the raw value is already comparable without any normalisation.
    _peak = int(getattr(config, "lex_cap_peak_positions", 64))
    k = min(max(_peak, 1), sc.numel())
    import os as _os
    if _os.environ.get("QCC_TRACE"):
        _raw = float(sc.topk(k).values.sum()) / total
        _med = min(int(config.budget), sc.numel())
        _rawb = float(sc.topk(_med).values.sum()) / total
        print(f"[qcc-conc] peak{_peak}={_raw:.4f} topbudget={_rawb:.4f} n={sc.numel()} "
              f"ratio_budget={( _rawb / (_med / sc.numel())):.3f}", flush=True)
    # Deliberately the RAW fraction, not a length-normalised ratio.  Dividing by the uniform
    # expectation k/n was tried and rejected on measurement: hotpotqa's prompts are longer, so its
    # uniform value is smaller and the ratio comes out HIGHER than 2wikimqa's (1.3-2.8 against
    # 1.8-2.0), which collapses both tasks onto the same branch and throws away the hotpotqa gain the
    # raw rule produces.  The raw fraction separates them (2wikimqa 0.127-0.138, hotpotqa
    # 0.057-0.081) but it does depend on prompt length, so the threshold below is a calibration for
    # this regime and the length dependence is an open problem, not a solved one.
    return float(sc.topk(k).values.sum()) / total


def lex_cap_for_concentration(concentration: "float | None", config: "RetentionConfig") -> int:
    """Anchor width from the concentration.  Zero, half, or the configured full width.

    Concentrated means the observation channel has already picked a tight set, so an extra anchor
    channel can only displace slots it needs; dispersed means the lexical channel is what pins the
    evidence down.  Validated as `qcc_attn_adaptive` at equal kept slots (artifacts/G11): 2wikimqa
    0.3706 -> 0.3773 while using 1077 instead of 1279 slots.
    """
    if config.lex_cap < 0:
        return config.effective_lex_cap
    full = config.effective_lex_cap
    if full <= 0 or concentration is None:
        return 0
    hi = float(config.lex_cap_attention_threshold)
    if concentration >= hi:
        return 0
    if concentration >= hi * 0.85:      # proportional band, not an absolute one: the quantity is a ratio
        return full // 2
    return full


def blend_from_concentration(concentration: "float | None", config: "RetentionConfig") -> bool:
    """Whether to blend the mass ranking in, from the same concentration.

    Measured with the anchors removed from both arms (artifacts/G12): blending costs 0.0291 on
    2wikimqa and gains 0.0159 on hotpotqa.  The blend is therefore the second constant that should
    not be a constant - use the observation ranking alone when it is already concentrated, and blend
    only when it is dispersed.
    """
    if not getattr(config, "blend_from_attention", False):
        return True
    if concentration is None:
        return True
    return concentration < float(config.lex_cap_attention_threshold) * 0.85


def lexical_anchors(tokenizer, prompt: str, config: RetentionConfig) -> list[int]:
    """Token positions of the question's rare strings earlier in the prompt.

    Hyphenated identifiers, UUIDs and long numbers are matched verbatim; matches
    are expanded asymmetrically (the answer usually follows the key) and, when
    ``chain_hops > 0``, assignment chains are followed by walking identifiers
    that are themselves defined by an ``=`` somewhere in the context.

    Sites are ranked by discrimination - rarest string first, then nearest the
    question - and the cap is filled in that order.  It used to be filled in
    document order, which spent the whole budget on whatever text came first;
    with a long body in front of the question, or any prefixed material, that is
    the least relevant region.  Measured waste was 77-90% of the anchor budget at
    32K and 100% at 65K, so the previous rule is gone rather than kept as an
    option: there is one allocation rule and this is it.
    """
    if config.effective_lex_cap <= 0:
        return []
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.offset_mapping
    total = len(offsets)
    question_start_token = max(0, total - config.observation_window)
    question_char_start = offsets[question_start_token][0] if question_start_token < total else len(prompt)
    question = prompt[question_char_start:]

    # Is there a real question in the observation window, or is this a summarisation prompt whose
    # template has no question at all (`gov_report` renders `input` as the empty string, so the window
    # holds only report text)?  The adaptive width rule must know the difference: without a question
    # the "cues" it would count are the document's own words, and shrinking the anchor channel on that
    # basis measured worse (gov_report 0.3131 against 0.3539).  A question mark is the cheapest
    # task-agnostic signal and does not depend on the template's wording.
    has_question = "?" in question

    candidates: set[str] = set()
    if config.anchor_mode in ("pattern", "both"):
        for match in re.finditer(r"[A-Za-z0-9][A-Za-z0-9_\-]{%d,}" % (config.min_word_len - 1),
                                 question):
            candidates.add(match.group(0))
        for match in re.finditer(r"\d{%d,}" % config.min_number_len, question):
            candidates.add(match.group(0))
        for match in re.finditer(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                                 r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", question):
            candidates.add(match.group(0))
    if config.anchor_mode in ("rare", "both"):
        # Task-agnostic variant: any surface string the question uses that is
        # itself rare in the context is a retrieval cue, whatever alphabet it
        # belongs to.  Common words are excluded by the occurrence cap, not by a
        # pattern, so short identifiers, names and codes are all covered.
        for token in range(question_start_token, total):
            start, end = offsets[token]
            surface = prompt[start:end].strip()
            if len(surface) >= config.min_anchor_len and re.search(r"[A-Za-z0-9]", surface):
                candidates.add(surface)

    rare: list[tuple[str, list[int]]] = []
    ordered = sorted(candidates, key=lambda word: (-len(word), word))
    for word in ordered:
        occurrences, start = [], 0
        while len(occurrences) <= config.max_occurrences:
            found = prompt.find(word, start, question_char_start)
            if found < 0:
                break
            occurrences.append(found)
            start = found + 1
        if 0 < len(occurrences) <= config.max_occurrences:
            rare.append((word, occurrences))


    # Anchor width for THIS prompt.  `rare` is exactly the set of question strings that appear in the
    # context at least once and at most `max_occurrences` times, i.e. the literal evidence cues - so
    # its size is the evidence demand the adaptive rule keys on.  A single-entity lookup names one cue
    # and keeps the full channel; a multi-hop question names several and the channel shrinks; a
    # summarisation request names none and gets no anchors at all.
    lex_cap = config.adaptive_lex_cap(len(rare), has_question=has_question)

    # Rank candidate sites by DISCRIMINATION, not by position.  The cap used to be filled by walking
    # `prompt.find` from the left, which spends it on whichever region comes first; with the question
    # appended after a long body that is the least relevant text, and when the body carries prefixed
    # material the waste is total.  Measured on hotpotqa with 5.5x padding: 100% of a 208-slot anchor
    # budget landed in the prefixed region at 65K, and 77-90% at 32K, so the channel was dead exactly
    # where it was supposed to pay.  Two signals exist without an answer: how few times the string
    # occurs (a string repeated everywhere is not a cue) and how close the site is to the question (the
    # query-bearing text is the tail of the prompt).  Rarest first, nearest first.
    import bisect as _bisect
    starts = [a for a, _b in offsets]

    def _token_at(position: int) -> int:
        return max(0, min(len(offsets) - 1, _bisect.bisect_right(starts, position) - 1))

    ranked = sorted(rare, key=lambda kv: (len(kv[1]), -len(kv[0]), kv[0]))
    # A multi-hop question names the first hop and never names the second: "the director of the film
    # that won X was born where" points at X, and the director only exists in the passage X leads to.
    # The chained hop is therefore not an optional extra - it is half the evidence - so it gets its own
    # share of the anchor budget.  It used to be appended after the first hop had already filled
    # `lex_cap`, which left it exactly zero slots on every real prompt; the code was present, tested,
    # and structurally dead.
    chain_share = float(getattr(config, "chain_budget_share", 0.5)) if config.chain_hops > 0 else 0.0
    first_hop_cap = max(1, int(lex_cap * (1.0 - chain_share)))
    hits: set[int] = set()
    for word, occurrences in ranked:
        for position in sorted(occurrences, reverse=True):
            if len(hits) >= first_hop_cap:
                break
            token = _token_at(position)
            if offsets[token][1] > position:
                hits.add(token)

    chain_hits: set[int] = set()
    if config.chain_hops > 0:
        symbol = r"[A-Za-z][A-Za-z0-9_\-]{1,}"
        # Two ways an entity can be worth following:
        #
        #   assigned    `NAME = value` somewhere in the passage.  This is what the original condition
        #               required, and it is the right test for synthetic key/value contexts.
        #   mentioned   the entity appears in a passage that also mentions something from the question.
        #               Multi-hop QA is written in prose - "Thirukkalachery is a village in the town of
        #               Tharangambadi" - with no assignment operator anywhere, so requiring `=` made
        #               `frontier` empty on every real task and the chain never ran.  Reproduced: at
        #               budget 256, hotpotqa answers that need two hops stayed wrong with chain_hops=2.
        #
        # `chain_trigger` selects between them; "auto" uses `assigned` when the prompt has assignments and
        # `mentioned` otherwise, which is what a real document needs.
        trigger = str(getattr(config, "chain_trigger", "auto") or "auto")
        defined = set(re.findall(r"(" + symbol + r")\s*=", prompt[:question_char_start]))
        frontier: set[str] = set()
        for _word, occurrences in rare:
            for position in occurrences:
                line_start = prompt.rfind("\n", 0, position) + 1
                line_end = prompt.find("\n", position)
                frontier |= set(re.findall(symbol, prompt[line_start: line_end if line_end >= 0 else len(prompt)]))
        use_mentioned = trigger == "mentioned" or (trigger == "auto" and not defined)
        if not use_mentioned:
            frontier &= defined
        else:
            # keep only entities that are not already the rare word itself - following the question's
            # own term back to itself spends hops without adding evidence
            rare_words = {w for w, _ in rare}
            frontier = {w for w in frontier if w not in rare_words and len(w) >= 3}
        seen: set[str] = set()
        for _hop in range(config.chain_hops):
            if not frontier or len(hits) >= lex_cap:
                break
            following: set[str] = set()
            for name in sorted(frontier):
                start = 0
                while len(hits) + len(chain_hits) < lex_cap:
                    found = prompt.find(name, start, question_char_start)
                    if found < 0:
                        break
                    start = found + 1
                    line_start = prompt.rfind("\n", 0, found) + 1
                    line_end = prompt.find("\n", found)
                    line_end = line_end if line_end >= 0 else len(prompt)
                    for token, (a, b) in enumerate(offsets):
                        if b > line_start and a < line_end:
                            chain_hits.add(token)
                    following |= set(re.findall(symbol, prompt[line_start:line_end]))
            seen |= frontier
            frontier = (following & defined) - seen

    expanded: list[int] = []
    _seen: set[int] = set()
    for token in sorted(hits, key=lambda t: -t):          # nearest the question first
        for t in range(max(0, token - config.lex_context_left),
                       min(total, token + config.lex_context_right + 1)):
            if t not in _seen:
                _seen.add(t)
                expanded.append(t)
        if len(expanded) >= lex_cap:
            break
    for t in sorted(chain_hits):
        if len(expanded) >= lex_cap:
            break
        if t not in _seen:
            _seen.add(t)
            expanded.append(t)
    # A confidence gate was tried here and removed: it filtered anchors by surface specificity
    # (length >= 6, or a digit/separator present) on the theory that incidental word matches were
    # costing slots.  It changed nothing, because `pattern` mode already requires min_word_len >= 6,
    # so every match passed the gate - and the tasks that lose the most from anchors (narrativeqa
    # 0.3003 without them against 0.2369 with) lose because the answer is *not* at any literal match,
    # not because the matches are weak.  No anchor-side filter can fix that; it needs the attention
    # channel to keep more of the budget, which is what `effective_lex_cap` already does at high
    # budgets.  Recorded so the gate is not re-invented.
    # Truncate to the width this prompt earned, not to the global constant: with the adaptive rule
    # the cap is per-prompt, and returning `config.lex_cap` would undo it.  `lex_cap` equals
    # `config.lex_cap` when adaptation is off, so the default path is unchanged.
    # The list is a POSITION SET to every caller, so hand it back ascending - but it was FILLED by
    # priority, and truncating a position-sorted list would hand the cap straight back to the
    # left-most text, which is the bug this ranking exists to remove.
    return sorted(expanded[:lex_cap])


def _forced_positions(length: int, config: RetentionConfig) -> list[int]:
    """Positions scored ``+inf`` so top-k cannot drop them: sinks, recent, pinned.

    Pinned positions join this set rather than the anchor list on purpose.  An
    anchor is truncated by ``anchor_list[:target]`` when it does not fit, which
    for image patches - routinely thousands of them - would silently keep an
    arbitrary prefix and drop the rest.  A forced position is guaranteed
    regardless of budget, and ``target_slots`` already adds their count, so they
    are charged outside the text budget.
    """
    base = (list(range(min(config.attention_sinks, length)))
            + list(range(max(0, length - config.recent_window), length)))
    pinned = [int(p) for p in getattr(config, "pinned_positions", ()) if 0 <= int(p) < length]
    # A coverage backbone, spread evenly across the prompt.  Without it a summary task sees only the positions the
    # question window and the rare-string anchors happen to rank, which is the wrong shape of evidence for "compress
    # this whole document".  Measured motivation: with an adequate decode budget the nine-task blend keeps 97.97%
    # of Full-KV and the loss concentrates in summarisation, gov_report losing 3.3 points (G48).
    coverage = int(getattr(config, "coverage_slots", 0) or 0)
    spread = []
    if coverage > 0:
        stride = max(1, length // coverage)
        spread = list(range(0, length, stride))
    return sorted(set(base + pinned + spread))


def _transform(scores: torch.Tensor, length: int, config: RetentionConfig) -> torch.Tensor:
    """Sliding-window dilation, then block pooling; sinks and recent forced."""
    out = []
    for head in range(scores.shape[0]):
        s = scores[head].clone().float()
        if config.dilate > 1:
            k = config.dilate if config.dilate % 2 == 1 else config.dilate + 1
            pad = k // 2
            padded = F.pad(s.view(1, 1, -1), (pad, pad), value=float("-inf"))
            s = F.max_pool1d(padded, kernel_size=k, stride=1).view(-1)[:length]
        if config.pool > 1:
            pad = (-length) % config.pool
            if pad:
                s = torch.cat([s, torch.full((pad,), float("-inf"), device=s.device)])
            blocks = s.numel() // config.pool
            s = s.view(blocks, config.pool).amax(dim=1, keepdim=True).expand(blocks, config.pool).reshape(-1)[:length]
        forced = _forced_positions(length, config)
        if forced:
            s[torch.tensor(forced, device=s.device)] = float("inf")
        out.append(s)
    return torch.stack(out, dim=0)


def select_indices(scores: list[torch.Tensor], cache, length: int,
                   config: RetentionConfig, anchors: list[int] | None = None) -> list[torch.Tensor]:
    """Retained slot indices per layer, uniform width for every head."""
    target = min(config.target_slots, length)
    anchor_list = [p for p in (anchors or []) if p < length][:target]
    anchor_set = set(anchor_list)
    selected = []
    block = int(getattr(config, "select_block", 0) or 0)
    if block > 1:
        # The mandatory block set is shared across every head and layer. In
        # particular, the recent window includes the final (possibly partial)
        # block, so every remaining candidate has exactly `block` tokens. A
        # fixed number of additional blocks now gives one uniform cache width,
        # even when different heads prefer different blocks.
        mandatory = set(_forced_positions(length, config))
        mandatory.update(p for p in (anchors or []) if 0 <= p < length)
        mandatory_block_set = {p // block for p in mandatory}
        mandatory_blocks = sorted(mandatory_block_set)
        nb = (length + block - 1) // block
        available_blocks = [b for b in range(nb) if b not in mandatory_block_set]
        mandatory_width = sum(min(block, length - b * block) for b in mandatory_blocks)
        extra_blocks = min(len(available_blocks),
                           (max(0, target - mandatory_width) + block - 1) // block)
    for layer_scores in scores:
        transformed = _transform(layer_scores, length, config)
        rows = []
        if block > 1:
            pad = nb * block - length
            for head in range(transformed.shape[0]):
                row = transformed[head]
                if pad:
                    row = torch.cat([row, torch.full((pad,), float("-inf"),
                                                     device=row.device, dtype=row.dtype)])
                block_scores = row.view(nb, block).amax(dim=-1)
                order = torch.argsort(block_scores[available_blocks], descending=True).tolist()
                chosen_blocks = sorted(mandatory_blocks + [available_blocks[i]
                                                           for i in order[:extra_blocks]])
                rows.append([position for b in chosen_blocks
                             for position in range(b * block, min(length, (b + 1) * block))])
        else:
            top = torch.topk(transformed, target, dim=-1).indices
            for head in range(transformed.shape[0]):
                chosen = list(anchor_list)
                if len(chosen) < target:
                    for position in top[head].tolist():
                        if len(chosen) >= target:
                            break
                        if position not in anchor_set:
                            chosen.append(position)
                rows.append(sorted(chosen[:target]))
        selected.append(torch.tensor(rows, device=transformed.device, dtype=torch.long))
    return selected


@torch.no_grad()
def prune_cache(cache, indices: list[torch.Tensor]) -> None:
    """Keep only ``indices`` in place, preserving each key's rotary phase."""
    for layer, index in zip(cache.layers, indices):
        heads = layer.keys.shape[1]
        gather_index = index.unsqueeze(0).unsqueeze(-1).expand(
            1, heads, index.shape[1], layer.keys.shape[-1])
        layer.keys = layer.keys.gather(2, gather_index).contiguous()
        layer.values = layer.values.gather(2, gather_index).contiguous()


@torch.no_grad()
def _compile_one(model, input_ids: torch.Tensor, config: RetentionConfig,
                 tokenizer=None, forward_kwargs: dict | None = None,
                 expanded_length: int | None = None):
    """Compile a single unpadded request; ``(cache, last_logits)``."""
    if config.policy not in ("blend_lex", "observation"):
        raise ValueError(f"unknown retention policy: {config.policy}")
    length = input_ids.shape[1]
    # A vision model expands its image placeholders into many patches inside its
    # own forward, so the sequence it attends over is longer than ``input_ids``.
    # The cache must be sized to that expanded length or the first write overruns
    # the fixed buffer, and scoring/selection must index expanded positions or
    # every retained index refers to the wrong token.  Both stay None for text.
    if expanded_length is not None:
        length = int(expanded_length)
    # a fixed buffer instead of `DynamicCache`: growing by `torch.cat` needs the old
    # and the new cache alive at once, which at 1M is 12.0 + 12.0 GiB on a 0.5B
    # checkpoint and dies in `update` before selection ever runs
    cache = preallocated_cache_for(model, length, device=input_ids.device)
    mass = None
    # The fusion only applies to the blend policy.  `policy="observation"` is the historical compiler
    # and must keep its exact behaviour, which is what tests/test_retention_blend.py asserts; letting
    # the default fusion leak into it changed the logits and broke that contract.
    if getattr(config, "fuse_blend", True) and config.policy == "blend_lex":
        # Rank the keys by the observation window *and* by the attention the whole prompt paid them.
        # The window alone is enough when the question names what it wants and useless when it does
        # not: on gov_report it kept 0.72 of Full-KV against 0.97 for the fusion.  Using the window
        # alone as the default is what made the released method report 0.9632 nine-task retention
        # while the paper reported 0.9961.
        # One implementation, not two.  `retention_blend.prefill_with_mass` is the one the
        # benchmarks and their tests exercise; an earlier version of this branch imported a
        # separately written copy in qcc_transformer/mass.py, which meant the spy in
        # tests/test_longbench_prompt_accounting.py saw zero calls and the shipped path could drift
        # from the tested one without anything failing.
        from qcc_transformer.retention_blend import prefill_with_mass
        cache, last_logits, captured, mass = prefill_with_mass(
            model, input_ids, config, cache=cache)
    else:
        cache, last_logits, captured = prefill_capture(
            model, input_ids, config.observation_window, config.prefill_chunk, cache=cache,
            forward_kwargs=forward_kwargs)
    scores = observation_scores(model, captured, cache, length, config)
    # Measure the concentration ONCE, on the observation scores, before anything is blended into
    # them.  Both decisions below read this same number: gating the blend on a post-blend score would
    # be measuring the thing being decided.
    _conc = None
    if getattr(config, "lex_cap_from_attention", False) or getattr(
            config, "blend_from_attention", False):
        _conc = attention_concentration(scores, config)
    _use_blend = blend_from_concentration(_conc, config)
    if mass is not None and _use_blend:
        from qcc_transformer.mass import blend_rank
        alpha = float(getattr(config, "blend_alpha", 0.5))
        scores = [blend_rank(obs, m, alpha) for obs, m in zip(scores, mass)]
    anchors = None
    if getattr(config, "lex_cap_from_attention", False):
        # Use the width this prompt's own scores imply for both the anchor extraction and the
        # selection, so the two stay consistent.
        cap = lex_cap_for_concentration(_conc, config)
        config = replace(config, lex_cap=int(cap), lex_cap_auto=False)
    if config.lex_cap > 0 and tokenizer is not None:
        prompt = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=False)
        anchors = lexical_anchors(tokenizer, prompt, config)
    indices = select_indices(scores, cache, length, config, anchors)
    if config.two_pass_prefix > 0:
        # Second pass: read a short prefix from the first selection, turn the entities it names into extra
        # anchors, and re-select.  The KV is not recomputed - the same prefilled cache is re-pruned - so the
        # only cost is one prune and a handful of decode steps.
        decoded = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=False)
        question = tokenizer.decode(input_ids[0, -config.observation_window:].tolist(),
                                    skip_special_tokens=True)
        first_token = int(last_logits[:, -1:].argmax(-1))
        prefix = _read_prefix(model, cache, indices, first_token, length, config.two_pass_prefix)
        read = tokenizer.decode(prefix, skip_special_tokens=True)
        bridge = bridge_positions(decoded, read, question, tokenizer,
                                  cap=int(config.two_pass_max_entities))
        if bridge:
            merged = sorted(set(list(anchors or []) + list(bridge)))
            indices = select_indices(scores, cache, length, config, merged)
    prune_cache(cache, indices)
    return cache, last_logits


_ENTITY = re.compile(r"[A-Z][\w'’\-]{2,}(?:\s+[A-Z][\w'’\-]{2,})*")

#: Capitalised words that open sentences rather than naming things.  The first version of the two-pass code
#: treated "According" as a bridge entity and spent its whole budget on it, because a decode typically starts
#: "According to the passage...".
_DISCOURSE = frozenset({
    "According", "The", "This", "That", "These", "Those", "There", "Their", "Then", "Than", "Thus",
    "Therefore", "However", "Based", "Also", "Both", "Each", "Every", "Some", "Many", "Most", "Such",
    "When", "Where", "While", "After", "Before", "Since", "Until", "During", "Given", "Here", "Now",
    "So", "As", "At", "By", "For", "From", "In", "It", "Its", "On", "To", "With", "Answer", "Question",
    "Note", "First", "Second", "Third", "Finally", "Yes", "No", "Not", "But", "And", "Or", "If", "Is",
    "Was", "Were", "A", "An", "He", "She", "They", "His", "Her", "One", "Two",
})


def bridge_positions(prompt: str, decoded: str, question: str, tokenizer, cap: int = 8) -> list:
    """Positions in ``prompt`` of entities the decoded prefix names but the question does not.

    This is the second half of iterative compilation and it is deliberately dumb: a proper-noun regex, a
    discourse-marker stoplist, a rarity check against the prompt, and a cap.  It needs no model call and no
    labels, which is what makes the second pass cheap enough to be worth doing at all.
    """
    question_terms = set(_ENTITY.findall(question or ""))
    wanted = []
    for name in dict.fromkeys(_ENTITY.findall(decoded or "")):
        if name in question_terms or name in _DISCOURSE or len(name) < 4:
            continue
        if name.split()[0] in _DISCOURSE:
            continue
        # an entity worth chasing is rare in the passage, not boilerplate repeated everywhere
        if prompt.count(name) > 8:
            continue
        wanted.append(name)
    if not wanted or tokenizer is None:
        return []
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    positions = []
    for name in wanted:
        start = 0
        while len(positions) < cap:
            found = prompt.find(name, start)
            if found < 0:
                break
            start = found + 1
            token = next((i for i, (a, b) in enumerate(offsets) if a <= found < max(b, a + 1)), None)
            if token is not None:
                positions.append(token)
    return sorted(set(positions))


def _clone_cache(cache):
    from transformers import DynamicCache
    clone = DynamicCache()
    for index, layer in enumerate(cache.layers):
        clone.update(layer.keys.clone(), layer.values.clone(), index)
    return clone


@torch.no_grad()
def _read_prefix(model, cache, indices, first_token, length: int, steps: int):
    """Greedy-decode ``steps`` tokens from a pruned copy of ``cache``; returns token ids."""
    working = _clone_cache(cache)
    prune_cache(working, indices)
    device = cache.layers[0].keys.device
    tokens = [int(first_token)]
    current = torch.tensor([[tokens[0]]], device=device)
    for step in range(steps - 1):
        out = model(input_ids=current, past_key_values=working, use_cache=True,
                    position_ids=torch.tensor([[length + step]], device=device))
        working = out.past_key_values
        current = out.logits[:, -1:].argmax(-1)
        tokens.append(int(current))
    return tokens


@torch.no_grad()
def compile_bounded_cache(model, input_ids: torch.Tensor, config: RetentionConfig,
                          tokenizer=None, attention_mask: torch.Tensor | None = None,
                          forward_kwargs: dict | None = None,
                          expanded_length: int | None = None):
    """Exact prefill, then compile the decode cache down to ``budget`` slots.

    ``input_ids`` is a single sequence ``(1, L)`` or a batch ``(B, L)``.
    ``attention_mask`` marks each row's real tokens; when it is given the
    padding is *removed before selection*, so it does not matter whether the
    batch is left- or right-padded: every request is compiled from exactly its
    own tokens, and its observation window is that request's own last
    ``observation_window`` tokens.

    Rows of different lengths compile to different retained widths.  The
    returned cache is a single rectangular one, so shorter rows are filled up
    to the widest row by **duplicating their own retained slots**.  That filler
    is not a hack: two identical ``(key, value)`` slots split the original
    slot's softmax weight between them, so attention over a duplicated cache is
    numerically identical to attention over the unpadded one.  The filler slots
    are nevertheless marked as padding in ``cache.qcc_attention_mask``.

    Returns ``(cache, last_logits)``.  Decode against ``cache`` exactly as
    against any other Hugging Face cache; each request keeps its own absolute
    positions because the retained keys carry their original rotary phases.
    ``cache.qcc_prompt_lengths`` (the true prompt length of every row) and
    ``cache.qcc_attention_mask`` (1 for a real slot, 0 for filler) are always
    attached, so a single-request call needs no special case.

    A ragged batch has one more requirement: the next token of row ``r`` has to
    be given the absolute position ``lengths[r] + step``, because the compiled
    cache is shorter than the prompt and no cumulative sum over a mask can
    recover that.  ``cache.qcc_prompt_lengths`` holds those true lengths, so
    decode with ``position_ids = cache.qcc_prompt_lengths[:, None] + step``
    (``cache.qcc_attention_mask`` masks the duplicated filler and may be grown
    with a one per step, but it is not a position source).

    Compilation runs one exact chunked prefill per request, so its cost is
    linear in the batch; what decode pays is the same for every row.
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    mask = attention_mask.bool()
    lengths = [int(row.sum()) for row in mask]
    if not lengths or min(lengths) == 0:
        raise ValueError("every row needs at least one real token")
    prompt_lengths = torch.tensor(lengths, dtype=torch.long, device=input_ids.device)

    caches, logits = [], []
    for row, length in enumerate(lengths):
        ids = (input_ids[row: row + 1] if length == input_ids.shape[1]
               else input_ids[row][mask[row]].unsqueeze(0))
        # expanded_length is only meaningful for a single-row multimodal call;
        # a ragged text batch has no expansion and passes None.
        row_cache, row_logits = _compile_one(
            model, ids, config, tokenizer,
            forward_kwargs=(forward_kwargs if len(lengths) == 1 else None),
            expanded_length=(expanded_length if len(lengths) == 1 else None))
        caches.append(row_cache)
        logits.append(row_logits)

    if len(caches) == 1:
        cache = caches[0]
        slots = cache.get_seq_length()
        cache.qcc_attention_mask = torch.ones(1, slots, dtype=torch.long,
                                              device=input_ids.device)
        cache.qcc_prompt_lengths = prompt_lengths
        return cache, logits[0]

    slots = [cache.layers[0].keys.shape[2] for cache in caches]
    width = max(slots)
    rows = []
    for layer_idx in range(len(caches[0].layers)):
        keys, values = [], []
        for cache, kept in zip(caches, slots):
            layer = cache.layers[layer_idx]
            k, v = layer.keys, layer.values
            if kept < width:  # exact filler: a duplicate of this row's own last slot
                duplicate = torch.arange(width, device=k.device).clamp_(max=kept - 1)
                k = k.index_select(2, duplicate)
                v = v.index_select(2, duplicate)
            keys.append(k)
            values.append(v)
        rows.append((torch.cat(keys, dim=0), torch.cat(values, dim=0)))

    from transformers import DynamicCache

    merged = DynamicCache()
    for layer_idx, (keys, values) in enumerate(rows):
        merged.update(keys, values, layer_idx)
    merged.qcc_attention_mask = torch.zeros(
        len(caches), width, dtype=torch.long, device=input_ids.device)
    for row, kept in enumerate(slots):
        merged.qcc_attention_mask[row, :kept] = 1
    merged.qcc_prompt_lengths = prompt_lengths
    return merged, torch.cat(logits, dim=0)
