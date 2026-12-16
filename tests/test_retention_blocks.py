"""Whole-block retention must stay rectangular without losing mandatory state."""

import pytest

pytest.importorskip("transformers")

import torch

from qcc_transformer.retention import RetentionConfig, _forced_positions, select_indices


def _config(**kwargs):
    values = dict(budget=5, lex_cap=0, attention_sinks=0, recent_fraction=0,
                  pool=1, dilate=1, select_block=4)
    values.update(kwargs)
    return RetentionConfig(**values)


def _assert_whole_blocks(indices, length, block):
    for row in indices.tolist():
        assert row == sorted(set(row))
        assert all(0 <= p < length for p in row)
        kept = set(row)
        for p in row:
            start = (p // block) * block
            assert set(range(start, min(length, start + block))) <= kept


def test_anchors_do_not_make_block_selection_ragged():
    scores = torch.tensor([[10., 9., 8., 7., 0., 0., 0., 0., 0., 0.],
                           [0., 0., 0., 0., 10., 9., 8., 7., 0., 0.]])
    indices = select_indices([scores], None, 10, _config(), anchors=[0])[0]
    assert indices.tolist() == [[0, 1, 2, 3, 8, 9]] * 2
    _assert_whole_blocks(indices, 10, 4)


def test_optional_blocks_still_follow_each_heads_scores():
    scores = torch.tensor([[10., 9., 8., 7., 0., 0., 0., 0., 0., 0.],
                           [0., 0., 0., 0., 10., 9., 8., 7., 0., 0.]])
    indices = select_indices([scores], None, 10, _config())[0]
    assert indices.tolist() == [[0, 1, 2, 3, 8, 9], [4, 5, 6, 7, 8, 9]]


def test_scattered_pins_and_anchors_survive_even_if_their_blocks_exceed_budget():
    config = _config(budget=3, pinned_positions=(1, 9, 17))
    scores = torch.randn(3, 21, generator=torch.Generator().manual_seed(4))
    layers = select_indices([scores, scores.flip(0)], None, 21, config, anchors=[5])
    for indices in layers:
        assert indices.shape == (3, 17)
        for row in indices.tolist():
            assert set(config.pinned_positions) | {5, 20} <= set(row)
        _assert_whole_blocks(indices, 21, 4)


def test_block_selection_retains_all_valid_anchors_once():
    config = _config(budget=1)
    indices = select_indices([torch.zeros(2, 13)], None, 13, config,
                             anchors=[1, 1, 5, 9, -1, 13])[0]
    assert indices.tolist() == [list(range(13))] * 2


def test_full_budget_keeps_every_position():
    indices = select_indices([torch.randn(2, 10)], None, 10,
                             _config(budget=20), anchors=[3])[0]
    assert indices.tolist() == [list(range(10))] * 2


@pytest.mark.parametrize("block", [2, 4, 16])
@pytest.mark.parametrize("length", [1, 9, 32, 35])
def test_width_is_shared_across_heads_and_layers(block, length):
    config = _config(select_block=block, attention_sinks=1,
                     pinned_positions=(length // 2,))
    generator = torch.Generator().manual_seed(length + block)
    scores = [torch.randn(3, length, generator=generator) for _ in range(2)]
    anchors = [min(2, length - 1)]
    layers = select_indices(scores, None, length, config, anchors=anchors)
    assert len({tuple(indices.shape) for indices in layers}) == 1
    mandatory = set(_forced_positions(length, config)) | set(anchors)
    for indices in layers:
        assert indices.shape[1] >= min(config.target_slots, length)
        for row in indices.tolist():
            assert mandatory <= set(row)
        _assert_whole_blocks(indices, length, block)


@pytest.mark.parametrize("block", [0, 1])
def test_token_selection_keeps_its_exact_budget(block):
    config = _config(select_block=block, budget=5, pinned_positions=(6,))
    indices = select_indices([torch.arange(10).float().expand(2, -1)], None,
                             10, config)[0]
    assert indices.shape == (2, 6)
    assert all(6 in row for row in indices.tolist())
