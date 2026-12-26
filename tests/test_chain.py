# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""Chains: pieces of several sections as one filament, in one direction, with their angles."""

import numpy as np
import pytest

from pandorica.stitch.chain import (
    chain_filaments,
    compute_chain_labels,
    path_order,
    pieces_to_turn,
)


def _join(lower, upper, lower_end=1, upper_end=0):
    return (lower, lower_end, upper, upper_end)


# --- chain ids ---------------------------------------------------------------------------------- #
def test_a_microtubule_through_three_sections_is_one_chain():
    ids = chain_filaments([[5], [7], [11]], [[_join(5, 7)], [_join(7, 11)]])
    assert ids == {(0, 5): 0, (1, 7): 0, (2, 11): 0}


def test_a_cut_without_joins_ends_the_chain():
    ids = chain_filaments([[5], [7], [11]], [[], [_join(7, 11)]])
    assert ids == {(0, 5): 0, (1, 7): 1, (2, 11): 1}


def test_the_ids_count_the_chains_by_their_lowest_piece():
    joins = [[_join(1, 5), _join(3, 4)], [_join(4, 6)]]
    ids = chain_filaments([[3, 2, 1], [5, 4, 9], [6, 8]], joins)
    assert [ids[0, p] for p in (1, 2, 3)] == [0, 1, 2]
    assert [ids[1, p] for p in (4, 5, 9)] == [2, 0, 3]
    assert [ids[2, p] for p in (6, 8)] == [2, 4]


def test_no_sections_and_the_wrong_number_of_cuts():
    assert chain_filaments([], []) == {}
    with pytest.raises(ValueError, match="joins of 0 cuts for 2 sections"):
        chain_filaments([[1], [2]], [])


def test_a_join_of_a_piece_that_is_gone_is_left_out():
    ids = chain_filaments([[1, 3], [2, 4]], [[_join(1, 2), _join(8, 4), _join(3, 9)]])
    assert ids == {(0, 1): 0, (0, 3): 1, (1, 2): 0, (1, 4): 2}


# --- direction ---------------------------------------------------------------------------------- #
def _oriented(pieces, joins):
    """The Z values of one chain after turning; ``pieces``: per section the Z of its points."""
    z = np.concatenate(pieces)
    section = np.repeat(np.arange(len(pieces)), [len(p) for p in pieces])
    turn = pieces_to_turn(joins)
    flags = np.array([(s, 0) in turn for s in section])
    return z[path_order(np.zeros(len(z)), section, flags)].tolist()


def test_a_chain_runs_from_the_end_joined_below_to_the_end_joined_above():
    up, down = [0.0, 1.0, 2.0], [2.0, 1.0, 0.0]
    joins = [[_join(0, 0, lower_end=1, upper_end=1)], [_join(0, 0, lower_end=0, upper_end=0)]]
    assert _oriented([up, down, up], joins) == [*up, *up, *up]


def test_the_points_of_a_piece_keep_their_order_however_it_bends():
    bendy = [10.0, 11.0, 9.0, 12.0]
    assert _oriented([bendy, [13.0, 14.0]], [[_join(0, 0)]]) == [*bendy, 13.0, 14.0]


def test_the_joined_end_is_the_one_the_join_names_not_the_one_the_heights_suggest():
    """Two ends that differ by a rounding error in their section are equal once it is stacked.
    Working the end out again from the heights joined the far end of the piece."""
    pieces = [[58.0, 58.00000000000012], [100.0, 200.0]]
    first = _oriented(pieces, [[_join(0, 0, lower_end=0)]])
    assert first == [58.00000000000012, 58.0, 100.0, 200.0]


def test_chains_are_turned_one_by_one():
    chain, section = np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0, 0])
    turn = np.array([True, True, False, False, False, False])
    assert path_order(chain, section, turn).tolist() == [1, 0, 2, 3, 4, 5]
    assert path_order(np.empty(0), np.empty(0), np.empty(0, bool)).tolist() == []


# --- labels ---------------------------------------------------------------------------------- # #
def _line(start, direction, n=6, step=100.0):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return np.asarray(start, float) + step * np.arange(n)[:, None] * d


def _labels(*pieces, sections=None, **kwargs):
    rows = np.vstack([np.column_stack([np.zeros(len(p)), p]) for p in pieces])
    sections = range(len(pieces)) if sections is None else sections
    return compute_chain_labels(rows, np.repeat(sections, [len(p) for p in pieces]), **kwargs)


def test_an_upright_microtubule_a_little_off_reads_straight():
    """In the plane alone, 60 Å sideways between two upright pieces read as a bend of 90° and
    more."""
    found = _labels(_line((0, 0, 0), (0.02, 0, 1)), _line((60, 20, 540), (-0.03, 0.02, 1)))
    assert found["edge_max_joint_angle_deg"][0] < 5
    assert found["edge_max_joint_overall_deg"][0] < 5


def test_a_step_across_the_seam_is_not_a_bend():
    """45° lean, 300 Å missing between the sections, which are stacked face to face."""
    found = _labels(_line((0, 0, 0), (1, 0, 1)), _line((700, 0, 400), (1, 0, 1)))
    assert found["edge_max_joint_angle_deg"][0] < 0.1


def test_a_real_bend_and_a_fold_are_read_in_degrees():
    bend = _labels(_line((0, 0, 0), (0, 0, 1)), _line((0, 0, 600), (np.tan(np.radians(40)), 0, 1)))
    assert bend["edge_max_joint_angle_deg"][0] == pytest.approx(40, abs=0.1)
    fold = _labels(_line((0, 0, 0), (0, 0, 1)), _line((50, 0, 500), (0, 0, -1)))
    assert fold["edge_max_joint_overall_deg"][0] == pytest.approx(180, abs=0.1)


def test_a_hook_at_the_joint_shows_in_the_local_angle_only():
    hooked = np.vstack([_line((0, 0, 0), (0, 0, 1), n=20), _line((100, 0, 1950), (1, 0, 0.1), n=2)])
    found = _labels(hooked, _line((250, 0, 2000), (0, 0, 1), n=20), local_window=2)
    assert found["edge_max_joint_angle_deg"][0] > 60 > 20 > found["edge_max_joint_overall_deg"][0]


def test_the_labels_of_points_and_chains():
    rows = np.vstack(
        [
            np.column_stack([np.full(4, 3), _line((0, 0, 0), (0, 0, 1), 4)]),
            np.column_stack([np.full(3, 3), _line((0, 0, 400), (1, 0, 1), 3)]),
            np.column_stack([np.full(2, 8), _line((9, 9, 0), (0, 1, 1), 2)]),
        ]
    )
    found = compute_chain_labels(rows, np.array([0] * 4 + [1] * 3 + [0] * 2))
    assert found["edge_chain_length"].tolist() == [2, 1]
    assert found["edge_n_joints"].tolist() == [1, 0]
    assert found["point_at_joint"].tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 0]
    assert found["point_joint_angle_deg"].tolist() == pytest.approx([0, 0, 0, 45, 45, 0, 0, 0, 0])
    assert found["point_section_idx"].dtype == np.int32
    assert found["edge_max_joint_angle_deg"].tolist() == pytest.approx([45, 0])


def test_the_labels_of_nothing():
    found = compute_chain_labels(np.empty((0, 4)), np.empty(0))
    assert all(len(v) == 0 for v in found.values())
