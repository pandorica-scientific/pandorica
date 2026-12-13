# PANDORICA — analytical tools for electron microscopy
# Copyright (c) 2026 Robert Kiewisz
#
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# See LICENSE for details.

"""
Thresholds of the track clean-up and of the crossing guard.

The values come from the 1.13.0 design; the removal, join and crossing rules were checked
there against hand-reviewed pairs from the four test stacks. They are written to
``stitch_record.json`` rather than offered as command-line options. Lengths and distances
are in Å, angles in degrees.
"""

from dataclasses import asdict, dataclass

# Smooth jerks on the section graphs before the joins are decided. When False, the
# smoothing runs on whole chains after the stitch instead.
SMOOTH_AT_START: bool = True


@dataclass(frozen=True)
class RefineSettings:
    """Every threshold of the clean-up and the crossing guard, with the design's values."""

    # Pieces and chains too short to keep: under 100 Å at the start, under 250 Å at the end.
    start_min_length_A: float = 100.0
    end_min_length_A: float = 250.0

    # A shorter track lies on a longer one when, resampled every 20 Å, at least 75% of its
    # points are within 150 Å of the longer, the median distance is at most 100 Å, and the
    # two run within 10° of each other over the stretch they share.
    overlap_step_A: float = 20.0
    overlap_near_A: float = 150.0
    overlap_fraction: float = 0.75
    overlap_median_A: float = 100.0
    overlap_angle_deg: float = 10.0

    # A tracing break inside one section: the two ends at most 800 Å apart, facing within
    # 30°, at most 250 Å sideways.
    break_gap_A: float = 800.0
    break_facing_deg: float = 30.0
    break_sideways_A: float = 250.0

    # A join across one missing section: at most 5000 Å apart, facing within 40°, at most
    # 600 Å sideways, each end within 1000 Å of its section face, and no row traced in the
    # skipped section within 300 Å of the straight step (there the section is not missing:
    # on the test stacks the gap joins confirmed by review pass 658 Å or more from any such
    # row, two against it 165 and 205 Å).
    gap_gap_A: float = 5000.0
    gap_facing_deg: float = 40.0
    gap_sideways_A: float = 600.0
    gap_face_zone_A: float = 1000.0
    gap_clear_A: float = 300.0

    # Direction of travel at a track end: the chord from 150 Å to 1150 Å along the path.
    dir_skip_A: float = 150.0
    dir_len_A: float = 1000.0

    # A crossing (an X), tested on a join whose step comes within guard_near_A of another
    # track: the two run within 12° over 3000 Å either side of their closest points; they stay
    # side by side (mean distance at most 900 Å over 1000–3000 Å before and after); and they
    # swap sides between 600 Å before and 600 Å after. Tracks are resampled every 20 Å for
    # this.
    cross_angle_deg: float = 12.0
    cross_chord_A: float = 3000.0
    cross_side_A: float = 900.0
    cross_side_from_A: float = 1000.0
    cross_side_to_A: float = 3000.0
    cross_swap_at_A: float = 600.0
    cross_step_A: float = 20.0

    # The crossing guard tests a join against every track its step comes within this distance
    # of (150 Å). In the decision's frame the warp has pulled each joined pair onto each other, so a
    # swapped pair's step passes further from the other track than in the stitched output.
    guard_near_A: float = 150.0
    # A join the crossing guard makes by swapping or reassigning partners must keep the
    # join decision's gates: in-plane distance at most 2500 Å, tip directions within 60°.
    # The guard repeats at most 3 times.
    guard_max_xy_A: float = 2500.0
    guard_max_angle_deg: float = 60.0
    guard_passes: int = 3

    # The trace each face tip carries for the guard: 3000 Å of path from the tip, a point
    # every 100 Å.
    trace_len_A: float = 3000.0
    trace_step_A: float = 100.0

    # Jerk smoothing. The smooth line is a Gaussian average over arc length (sigma 200 Å,
    # cut at three sigma). Points within 200 Å of a track end are never measured or moved;
    # tracks need at least 5 points and 500 Å. A jerk is a deviation above the median plus
    # 5 × 1.4826 × the median absolute deviation, at least 30 Å. Its stretch is widened by
    # 200 Å each side, and points move towards the smooth line by 70% at the jerk, tapering
    # to nothing at the stretch edges, never more than 125 Å.
    smooth_sigma_A: float = 200.0
    smooth_end_A: float = 200.0
    smooth_min_points: int = 5
    smooth_min_length_A: float = 500.0
    smooth_mad_k: float = 5.0
    smooth_floor_A: float = 30.0
    smooth_widen_A: float = 200.0
    smooth_strength: float = 0.7
    smooth_cap_A: float = 125.0

    # After the stitch, smoothing touches only points within 1000 Å of arc length of a joint.
    seam_smooth_A: float = 1000.0

    # A chain under end_min_length_A is removed only when a kept chain comes within 150 Å of
    # it (both resampled every overlap_step_A); an isolated short chain stays. On Robert's 21
    # reviewed short pieces (1.14.0 design) the 7 within 150 Å of a track were all junk and
    # the 8 real ones lay 241 Å or more from any track.
    end_short_near_A: float = 150.0

    # Density at a join across one missing section, read from the stitched volume the export
    # writes. Cross-sections of the volume perpendicular to the straight step, one every
    # 100 Å, each averaged over ±100 Å along it, are scored by normalised cross-correlation
    # with the mean cross-section of traced microtubules (cut to ±300 Å). A path through the
    # slabs may move up to 100 Å off the step, by at most 3 voxels from one slab to the next,
    # paying 0.02 of score per voxel of change. Median score along that path of at least 0.3:
    # the join is drawn along the path; under 0.3: kept straight and flagged as showing no
    # visible microtubule. Measured on the four test stacks (EXP-018): the path lies a median
    # 27 Å from the true centre where the straight step lies 61 Å; lines 600 Å off any
    # microtubule score about 0.20, the one wrong gap join 0.21.
    gap_density_min: float = 0.3
    density_slab_step_A: float = 100.0
    density_slab_half_A: float = 100.0
    density_search_A: float = 100.0
    density_template_half_A: float = 300.0
    density_max_jump_vox: int = 3
    density_jump_penalty: float = 0.02
    # The templates: up to 100 windows of 300 Å per kind (flat, steep: more than 0.7 of the
    # direction along Z) inside traced pieces at least 1000 Å long, at least 300 Å from either
    # end, drawn with a fixed seed from at most 2000 draws. A kind with fewer than 20 windows
    # borrows the other's template; both under 20: no density step.
    density_windows: int = 100
    density_window_len_A: float = 300.0
    density_min_piece_A: float = 1000.0
    density_window_margin_A: float = 300.0
    density_max_draws: int = 2000
    density_min_windows: int = 20
    density_steep_dz: float = 0.7

    def to_dict(self) -> dict:
        """Every value by name, for the stitch record."""
        return asdict(self)
