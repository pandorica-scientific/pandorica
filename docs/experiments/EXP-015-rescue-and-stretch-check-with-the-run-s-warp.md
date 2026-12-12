# EXP-015 — The rotation rescue and the stretch check with the run's warp (shipped in 1.12.0)

- **Date:** 2026-12-12
- **Status:** done. Shipped in pandorica 1.12.0: both checks match and warp with the run's own
  settings, as the main pass does. The output changes on one of the four test stacks (Monopoles,
  one section), and the change is for consistency, not accuracy.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images and graphs.
- **Code:** branch `release/1.11.0`, base `228bc81`. Machine: Apple M1 Pro, 10 cores, 32 GB, export
  on the MPS graphics device. Scripts (local, not in git): `scratch-workspace/speed/`
  (`check_all.sh`, `bench_full.sh`, `compare_runs.py`).

## Question

The rotation rescue and the stretch (scale) check judge a candidate pose by warping the moving
ends with it and reading the share of ends that pair up (`match_fraction_search`). Up to this
change they warped with the library's default settings (`warp_omega_max` 1.0, `warp_tangent_weight`
0, `cut_vertical_jog_rho` 2.0), while the rest of the run used its own: the command line sets 0.3
and 0.4. The stretch check also reused the main pass's full-pose score, made with the run's
settings, and compared it with a rotation-only score it made with the defaults. What changes when
both checks warp as the run does?

Of these settings only `warp_omega_max` reaches the scores: the warp search refits its warps
without tangents. `cut_vertical_jog_rho` reaches the pairs the rescue fits its stretch on.

## Setup

- **Change:** `rescue_coarse_poses` and `gate_coarse_scale` take the warp settings of
  `register_warps_to_coarse`, and `stitch_sections` passes the same ones to the main pass and to
  both checks. Tests check that every warp of a stitch uses the run's settings and that the reused
  full-pose score is the number the stretch check would compute itself.
- **Comparison:** each stack stitched with the default settings at downscale 4 and at full
  resolution, compared with the output of 1.12.0 before the change (byte-identical to 1.11.0):
  stitch record, log, graph and volume.
- **Witness for the changed pose:** the method of EXP-005. An affine map is fitted to the cut's
  decided joins (one trimming pass at 3 × the median residual), and each pose is measured by its
  root-mean-square distance from that affine over the moving face's ends. The joins are the same
  in both runs, so the affine is one fixed reference.

## Result

**Three stacks do not change.** The curated stack, MaleMeiosis and FemalePN give the same bytes
(record, log, graph and volume) at downscale 4 and at full resolution. No stretch check fires on
any of the four stacks, before or after.

**Monopoles changes at its one rescue.** The image rotation of sec01→sec02 is off by 131°, and the
rescue replaces it with the microtubules' estimate (−0.7°, 84% matched). The stretch it then fits
on the warped pairs moves a little:

| sec01→sec02 | before | with the run's warp |
|---|---|---|
| Stretch recovered by the rescue | 1.030 × 0.926 | 1.031 × 0.928 |
| sec02 pose: angle, shift, scale | 5.526°, (6,660.9, −6,238.0) Å, 0.9554 | 5.466°, (6,678.0, −6,201.9) Å, 0.9572 |
| Joins of the cut / match | 1,038 / 86% | the same 1,038 / 86% |
| Warp search rounds | 2 | 3 |
| sec02 moved: microtubule points, median (largest) | | 46 Å (279 Å) |
| sec02 moved: volume corners | | 40 to 349 Å (1.6 to 13.6 pixels) |
| Pose from the joins' affine (RMS, 1,205 ends) | 225 Å | 239 Å |
| Joined ends from their partners (median) | 371 Å | 380 Å |

The joins scatter about their own affine by a median of 313 Å (978 of 1,038 kept after
trimming), so the 14 Å difference is well inside it. sec02 is the last section of the stack, so no
other section moves.

At full resolution the result is the same: the three stacks are byte-identical, and on Monopoles
the record and the log differ in the same lines with the same values, every interface keeps its
joins, and the distances from the joins' affine are the same (225 and 239 Å). Monopoles took 17.1
minutes against 16.8 in EXP-014, the microtubule warp 76 s against 64 s; one run each, so the
cost of the rescued cut's extra search round is not separated from run-to-run variation. The
full-resolution outputs are in each stack's `output_1.12.0/` on the data drive, with
`output_1.11.0/` beside them.

## Conclusion

- With both checks warping as the run does, a stitch now uses one set of warp settings throughout,
  and the stretch check compares two scores made the same way.
- On the four test stacks this changes one pose: the rescued sec02 of Monopoles, by a median of
  46 Å. The joins stay the same, and the new pose is not closer to them. The change is for
  consistency; it does not make the output more accurate on these stacks.

## Not tried

- **Keeping the defaults as a fixed yardstick** and only scoring the full pose afresh in the
  stretch check (one more warp per stretched cut). It would have removed the mixed comparison but
  left the checks judging with another warp than the one the cut finally gets.
