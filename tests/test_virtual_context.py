import math

import torch

from qcc_transformer.virtual_context import VirtualContext


def _make_addressable_context(
    pages: int = 8,
    strength: float = 100.0,
) -> VirtualContext:
    ctx = VirtualContext(page_size=1, resident_token_budget=1)
    keys = torch.eye(pages) * strength
    values = torch.eye(pages)
    for i in range(pages):
        ctx.append(keys[i : i + 1], values[i : i + 1])
    return ctx


def test_query_drift_recovers_previously_cold_page_without_full_scan():
    ctx = _make_addressable_context()
    q0 = torch.zeros(8)
    q0[0] = 1.0
    out0, r0 = ctx.attend(q0, epsilon=1e-4, min_recent_pages=0)

    assert r0.certified
    assert 0 in r0.active_page_ids
    assert len(r0.active_page_ids) < ctx.page_count
    assert torch.argmax(out0).item() == 0
    assert ctx.resident_tokens <= 1

    q7 = torch.zeros(8)
    q7[7] = 1.0
    out7, r7 = ctx.attend(q7, epsilon=1e-4, min_recent_pages=0)

    assert r7.certified
    assert 7 in r7.active_page_ids
    assert len(r7.active_page_ids) < ctx.page_count
    assert torch.argmax(out7).item() == 7
    assert r7.page_faults >= 1
    assert ctx.resident_tokens <= 1


def test_certificate_upper_bounds_true_attention_error():
    gen = torch.Generator().manual_seed(7)
    ctx = VirtualContext(page_size=4, resident_token_budget=4)
    keys = torch.randn(24, 6, generator=gen)
    values = torch.randn(24, 5, generator=gen)
    for i in range(0, 24, 4):
        ctx.append(keys[i : i + 4], values[i : i + 4])

    for _ in range(8):
        q = torch.randn(6, generator=gen)
        approx, report = ctx.attend(
            q,
            epsilon=0.35,
            max_active_pages=4,
            min_recent_pages=0,
        )
        exact = ctx.attend_full(q)
        true_error = torch.linalg.vector_norm(exact - approx).item()
        assert true_error <= report.output_error_upper_bound + 1e-5
        if report.certified:
            assert report.output_error_upper_bound <= 0.35 + 1e-8


def test_value_redundancy_can_certify_diffuse_attention():
    gen = torch.Generator().manual_seed(5)
    ctx = VirtualContext(page_size=2, resident_token_budget=2)
    repeated_value = torch.tensor([1.0, -2.0, 0.5])

    for _ in range(16):
        keys = torch.randn(2, 8, generator=gen)
        values = repeated_value.repeat(2, 1)
        ctx.append(keys, values)

    q = torch.randn(8, generator=gen)
    approx, report = ctx.attend(q, epsilon=1e-3, min_recent_pages=0)
    exact = ctx.attend_full(q)

    assert report.certified
    assert len(report.active_page_ids) <= 2
    assert report.value_error_upper_bound <= report.mass_error_upper_bound
    assert torch.allclose(approx, exact, atol=1e-6, rtol=1e-6)


def test_dense_query_falls_back_to_full_context():
    ctx = _make_addressable_context(pages=6, strength=10.0)
    q = torch.zeros(6)
    out, report = ctx.attend(q, epsilon=1e-8, min_recent_pages=0)
    exact = ctx.attend_full(q)

    assert report.certified
    assert report.all_pages_touched
    assert torch.allclose(out, exact, atol=1e-6, rtol=1e-6)


def test_hard_active_cap_reports_uncertified_instead_of_silent_success():
    ctx = _make_addressable_context(pages=6, strength=3.0)
    q = torch.zeros(6)
    q[0] = 1.0
    _, report = ctx.attend(
        q,
        epsilon=1e-8,
        max_active_pages=1,
        min_recent_pages=0,
    )

    assert not report.certified
    assert report.output_error_upper_bound > report.epsilon
    assert len(report.active_page_ids) == 1


def test_resident_budget_is_independent_of_logical_context():
    ctx = VirtualContext(page_size=4, resident_token_budget=4)
    gen = torch.Generator().manual_seed(3)
    for _ in range(64):
        ctx.append(
            torch.randn(4, 8, generator=gen),
            torch.randn(4, 8, generator=gen),
        )

    assert ctx.logical_tokens == 256
    assert ctx.resident_tokens == 0

    q = torch.randn(8, generator=gen)
    _, report = ctx.attend(q, epsilon=0.0, min_recent_pages=0)

    assert report.all_pages_touched
    assert ctx.resident_tokens <= 4
    assert ctx.peak_resident_tokens <= 4


def test_page_upper_bounds_are_safe():
    gen = torch.Generator().manual_seed(11)
    ctx = VirtualContext(page_size=5, resident_token_budget=5)
    keys = torch.randn(15, 7, generator=gen)
    vals = torch.randn(15, 3, generator=gen)
    ctx.append(keys, vals)

    q = torch.randn(7, generator=gen)
    scale = 1 / math.sqrt(7)
    qcpu = q.float().cpu()
    for summary in ctx.summaries:
        page = ctx.cold_page(summary.page_id)
        ub_log_z = ctx._log_z_upper(qcpu, summary, scale)
        true_log_z = torch.logsumexp(
            torch.mv(page.keys.float(), qcpu) * scale,
            dim=0,
        ).item()
        assert true_log_z <= ub_log_z + 1e-5


def test_value_ball_upper_bounds_every_value_in_page():
    gen = torch.Generator().manual_seed(17)
    ctx = VirtualContext(page_size=4, resident_token_budget=4)
    ctx.append(
        torch.randn(12, 5, generator=gen),
        torch.randn(12, 6, generator=gen),
    )

    probe = torch.randn(6, generator=gen)
    for summary in ctx.summaries:
        page = ctx.cold_page(summary.page_id)
        actual = torch.linalg.vector_norm(
            page.values.float() - probe,
            dim=1,
        ).max().item()
        bound = ctx._value_distance_upper(probe, summary)
        assert actual <= bound + 1e-5
