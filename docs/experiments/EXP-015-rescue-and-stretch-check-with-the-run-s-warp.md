# EXP-015 — The rotation rescue and the stretch check with the run's warp (shipped in 1.12.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-12
- **Status:** done. Shipped in pandorica 1.12.0: both checks match and warp with the run's own
  settings, as the main pass does. The output changes on one of the test stacks (one section),
  and the change is for consistency, not accuracy.
- **Data kind:** real: test stacks, with images and graphs.
- **Code:** branch `release/1.11.0`, base `228bc81`. Machine: Apple M1 Pro, 10 cores, 32 GB, export
  on the MPS graphics device. The scripts are local and not in git.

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
  decided joins (one trimming pass at 3 times the median residual), and each pose is measured by its
  root-mean-square distance from that affine over the moving face's ends. The joins are the same
  in both runs, so the affine is one fixed reference.

## Result

**Stacks without a rescue do not change.** They give the same bytes (record, log, graph and volume)
at downscale 4 and at full resolution. No stretch check fires on any of the test stacks, before or
after.

**One stack changes at its one rescue.** The image rotation at one cut is far off, and the rescue
replaces it with the microtubules' estimate, which matches most of the ends. The stretch it then
fits on the warped pairs differs by a few thousandths from before, and with it the section's pose by
a fraction of a degree and a small shift. The joins of the cut and their match share are the same.
The warp search takes one round more. The pose lies about 6% further from the joins' affine, and
joined ends lie about 2% further from their partners.

The joins scatter about their own affine by more than the pose difference, so the change is well
inside the scatter. The section is the last of the stack, so no other section moves.

At full resolution the result is the same: the other stacks are byte-identical, and on the changed
stack the record and the log differ in the same lines with the same values, every interface keeps
its joins, and the distances from the joins' affine are the same as at downscale 4. The run took
about 2% longer than in EXP-014 and its microtubule warp about 20% longer; one run each, so the cost
of the rescued cut's extra search round is not separated from run-to-run variation.

## Conclusion

- With both checks warping as the run does, a stitch now uses one set of warp settings throughout,
  and the stretch check compares two scores made the same way.
- On the test stacks this changes one pose: the rescued section of one stack. The joins stay
  the same, and the new pose is not closer to them. The change is for consistency; it does not make
  the output more accurate on these stacks.

## Not tried

- **Keeping the defaults as a fixed yardstick** and only scoring the full pose afresh in the
  stretch check (one more warp per stretched cut). It would have removed the mixed comparison but
  left the checks judging with another warp than the one the cut finally gets.
