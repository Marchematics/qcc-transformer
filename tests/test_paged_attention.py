import math

import torch

from qcc_transformer.paged_attention import PagedKVBank


def _full_reference(
    query,
    history_k,
    history_v,
    current_k,
    current_v,
):
    qh, tokens, dim = query.shape
    kvh = current_k.shape[0]
    group = qh // kvh
    old_k = (
        torch.empty(kvh, 0, dim)
        if history_k is None
        else history_k
    )
    old_v = (
        torch.empty(kvh, 0, current_v.shape[-1])
        if history_v is None
        else history_v
    )
    all_k = torch.cat([old_k, current_k], dim=1)
    all_v = torch.cat([old_v, current_v], dim=1)
    all_k = all_k.repeat_interleave(group, dim=0)
    all_v = all_v.repeat_interleave(group, dim=0)

    old = old_k.shape[1]
    key_pos = torch.arange(old + tokens)
    query_pos = old + torch.arange(tokens)
    mask = key_pos[None, :] <= query_pos[:, None]

    logits = torch.einsum("htd,hsd->hts", query, all_k)
    logits = logits / math.sqrt(dim)
    logits = logits.masked_fill(~mask.unsqueeze(0), -torch.inf)
    weights = torch.softmax(logits, dim=-1)
    return torch.einsum("hts,hsd->htd", weights, all_v)


def test_paged_attention_matches_full_kv_across_chunks():
    gen = torch.Generator().manual_seed(101)
    bank = PagedKVBank(page_size=3, resident_token_budget=3)
    history_k = history_v = None

    for tokens in [5, 4, 7, 2]:
        q = torch.randn(4, tokens, 8, generator=gen)
        k = torch.randn(2, tokens, 8, generator=gen)
        v = torch.randn(2, tokens, 6, generator=gen)

        actual, _ = bank.attend_and_append(q, k, v)
        expected = _full_reference(q, history_k, history_v, k, v)
        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-6,
            rtol=2e-5,
        )
        assert bank.resident_tokens <= 3

        history_k = k if history_k is None else torch.cat([history_k, k], dim=1)
        history_v = v if history_v is None else torch.cat([history_v, v], dim=1)

    assert bank.logical_tokens == 18


def test_single_kv_head_gqa_matches_full_kv():
    gen = torch.Generator().manual_seed(202)
    bank = PagedKVBank(page_size=2, resident_token_budget=2)
    history_k = history_v = None

    for tokens in [3, 5, 1]:
        q = torch.randn(6, tokens, 4, generator=gen)
        k = torch.randn(1, tokens, 4, generator=gen)
        v = torch.randn(1, tokens, 7, generator=gen)
        actual, _ = bank.attend_and_append(q, k, v)
        expected = _full_reference(q, history_k, history_v, k, v)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        history_k = k if history_k is None else torch.cat([history_k, k], dim=1)
        history_v = v if history_v is None else torch.cat([history_v, v], dim=1)


def test_history_residency_stays_fixed_as_context_grows():
    gen = torch.Generator().manual_seed(303)
    bank = PagedKVBank(page_size=4, resident_token_budget=4)

    for _ in range(100):
        q = torch.randn(2, 4, 8, generator=gen)
        k = torch.randn(2, 4, 8, generator=gen)
        v = torch.randn(2, 4, 8, generator=gen)
        _, report = bank.attend_and_append(q, k, v)
        assert report.resident_tokens <= 4
        assert bank.resident_tokens <= 4
        assert bank.peak_resident_tokens <= 4

    assert bank.logical_tokens == 400


def test_evicting_hot_pages_never_changes_exact_output():
    gen = torch.Generator().manual_seed(404)
    bank = PagedKVBank(page_size=2, resident_token_budget=2)

    for _ in range(5):
        bank.append(
            torch.randn(2, 2, 6, generator=gen),
            torch.randn(2, 2, 5, generator=gen),
        )

    q = torch.randn(4, 3, 6, generator=gen)
    k = torch.randn(2, 3, 6, generator=gen)
    v = torch.randn(2, 3, 5, generator=gen)

    first, _ = bank.attend_causal_chunk(q, k, v)
    bank.evict_resident()
    second, report = bank.attend_causal_chunk(q, k, v)

    torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
    assert report.page_faults == bank.page_count
    assert bank.resident_tokens <= 2
