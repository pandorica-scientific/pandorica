# EXP-018 — Joins across a missing section drawn through the image, and short tracks kept on their own (1.14.0)

- **Date:** 2026-12-13
- **Status:** done. Built as pandorica 1.14.0, which was not published: released in 1.14.1.
  After the clean-up's smoothing, each join across one missing section is compared with the
  stitched volume: drawn along the microtubule where it shows, flagged for review where it does
  not. A short chain is removed only next to another track. Joins between sections, the curated
  score and every traced point are unchanged.
- **Data kind:** real: the curated stack (23.2 Å), MaleMeiosis (23.2 Å), FemalePN and Monopoles
  (25.72 Å), with images at full resolution; Robert's 93 verdicts on the 1.13.0 review cases
  (2026-12-13), 17 of them on short chains removed by the end step.
- **Code:** `release/1.14.0` working tree (on `main` at `ba0d291`), run from a frozen copy of the
  code (`scratch-workspace/density-1.14.0/code`). Design:
  `docs/superpowers/specs/2026-12-13-density-cleanup-design.md`. Machine: Apple M1 Pro, 10 cores,
  32 GB; output on an external USB drive. Scripts (local, not in git):
  `scratch-workspace/density-1.13.0/` (the measurement: `measure.py`, `sim_gaps.py`,
  `FINDINGS.md`) and `scratch-workspace/density-1.14.0/` (`run_all.sh`, `compare.py`,
  `sim_product.py`, `time_reads.py`).

## Question

Robert's review of 1.13.0 (81 of 93 cases right) found two weak spots in the clean-up after the
joins. Joins across one missing section are drawn as one straight step, which "can be just a bit
off" the microtubule. And 7 of the 17 short chains (under 250 Å) the end step removed were real
microtubules. Can the stitched volume move such a join onto the microtubule, and tell a missing
microtubule from a visible one? And what tells a real short piece from junk?

## Setup

- **Measurement first** (1.13.0 output, scratch code, `FINDINGS.md`): the mean cross-section of
  traced microtubules as a template, normalised cross-correlation along a step, a best path
  through 100 Å slabs; the hidden-section check (microtubules traced through sections k, k+1 and
  k+2, k+1 hidden, the traced line in k+1 as the truth); every real gap join; the 17 labelled
  short chains plus 4 from the start rule.
- **The product code** (`pandorica/stitch/refine/density.py`, end step 6): templates of up to 100
  windows per kind (flat, steep), drawn with a fixed seed; slabs every 100 Å, each ±100 Å along
  the step; search ±100 Å; path change at most 3 voxels per slab, 0.02 per voxel; the path's ends
  pinned within 2 voxels of the traced ends; drawn when the path's median score is at least 0.3.
  Only when the export writes the volume at full resolution, and only where the three sections
  were imaged.
- **Short chains:** removed only when a kept chain comes within 150 Å, shortest first.
- **Against 1.13.0:** the four stacks with images at full resolution (`<stack>/output_1.14.0`
  against `<stack>/output_1.13.0`, `--refine-tracks`, default settings), compared value by value
  (`compare.py`); the curated stack scored against `truth_reviewed_2026-12-05.json`.
- **Hidden-section check with the product code** (`sim_product.py`): every passing triple, plus
  the same 40 drawn per stack as in the measurement.

## Result

### Measurement (scratch code, 1.13.0 output)

- **Re-centring works.** Hidden-section check, 157 microtubules: the straight step lies a median
  61 Å from the true centre (90th percentile 102 Å), the path 27 Å (53 Å). The same on every
  stack. A curve leaving each end along its own direction is no better than the straight step.
- **Density cannot refuse a join.** The wrong curated join (case 8) scores −0.05 on the step and
  0.21 along the path; FemalePN case 1, judged right, scores lower (−0.01 and 0.14). Refusing
  below 0.3 would drop 4 of the 8 FemalePN joins judged right to catch the 1 wrong one. Lines
  through plain background reach 0.3 along a path about one time in four (43 of 158); simulated
  wrong partners score 0.40–0.47. So the score is a review flag, not a decision.
- **Short chains: the neighbour, not the density.** All 7 junk chains within 150 Å of another
  track; all 8 real ones 241 Å or more from any track. Among the farther ones density separates
  only weakly (real 0.51–0.85, junk 0.20–0.75).

### 1.14.0 against 1.13.0 (four stacks, full resolution)

| Stack | Gap joins | Drawn | Flagged | Short chains removed (1.13.0 → 1.14.0) | Run time (1.13.0 → 1.14.0) |
| --- | --- | --- | --- | --- | --- |
| curated | 1 | 0 | 1 | 9 → 4 | 59 → 61 s |
| MaleMeiosis | 1 | 0 | 1 | 7 → 2 | 64 → 68 s |
| FemalePN | 8 | 4 | 4 | 0 → 0 | 212 → 268 s |
| Monopoles | 14 | 14 | 0 | 1 → 0 | 557 → 661 s |

Final code (after the final review's crop fix); before it the same joins were drawn and flagged,
with scores within 0.02.

- **Nothing else changes.** On all four stacks the joins between sections, the start report and
  the break and gap joins are identical to 1.13.0; no join is removed with a chain. Curated score
  identical: 1,207 correct, 0 wrong partners, F1 0.940. Traced points never move in this step
  (a test checks every row).
- **The flags fall where the review said.** Curated: its one gap join is the one Robert judged
  wrong, and it is flagged. MaleMeiosis: its one gap join (judged right) is flagged (score 0.00 on
  the step, 0.28 along the path). FemalePN: 4 of 8 drawn, 4 flagged, all 8 judged right; case 1
  among the flagged (0.02 on the step, 0.16 along the path). Monopoles: all 14 drawn (path scores 0.37–0.80), median shift 98 Å.
- **Short chains: 13 of 17 right, from 10** (the design predicted 12). All 7 real ones are kept
  (nearest track 224–737 Å). 6 junk chains are removed (29–130 Å from a chain): 5 lie next to a
  long track, and MaleMeiosis 3:537, 463 Å from any long track, lies 127 Å from another short
  junk chain (3:544), which is still there when the shorter 3:537 is decided. 4 junk chains far
  from any track are kept (MaleMeiosis 3:544 and 3:559, curated 4:532 and 4:533; 227–698 Å).
- **Hidden-section check with the product code** (final code, 3,091 microtubules): the straight
  step lies a median 66 Å from the traced line (90th percentile 112 Å), the path 27 Å (50 Å);
  per stack 56–73 Å against 24–31 Å, the path nearer for 84–98% of them. The worst point of a
  path is a median 77 Å off (the step's 112 Å), but on FemalePN 112 Å against the step's 97 Å.
  44 (1.4%) score under 0.3 along the path and would be flagged. Where the path meets a traced
  end it bends a median 46° (90th percentile 66–74°) over its first 50 Å: the ends are pinned
  within 2 voxels, not on the end itself.
- **Time.** The step itself: 0.7 s on the curated stack, 0.8 s on MaleMeiosis, 58.1 s on FemalePN
  and 77.9 s on Monopoles (target: under 2 minutes on Monopoles). Almost all of it is reading the
  volume: the computation takes under a second, and on the USB drive a crop costs about 11 ms
  per slice when the file is not cached. After the final review a crop holds only the box its
  samples touch: a steep window reads about 14–26 slices in place of 46. Sorting the reads by
  depth saved nothing and reading all crops slice by slice about a fifth
  (`time_reads.py`, 30 crops of 34 slices: 382, 381, 306 ms per crop): not done. The whole run:
  FemalePN +56 s (the step), Monopoles +104 s (the step 78 s; phases this release does not touch
  ran 3–9% slower than in the 1.13.0 run, registration 187 → 198 s). Later (EXP-019) the step
  stopped reading the volume back: 0.3–0.8 s on the four stacks.

## Decisions

- Draw the path only where its median score reaches 0.3; otherwise keep the straight step and
  flag both ends (`RefineJoin` 3). Never refuse a join on density (Robert's ruling on the
  measurement).
- Run after the smoothing, so the drawn points are never smoothed, and never move a traced
  point.
- Skip the step without a written volume or with `--downscale` above 1 (measured at full
  resolution only); measure a join only where its three sections were imaged.
- Remove a short chain only within 150 Å of another chain. The 4 far junk chains are accepted
  for now.
- Crop exactly the box a cross-section's samples touch (final review): a steep window reads
  about a third of the slices, and no corner sample is lost.

## Open

- A second sign for short chains far from any track (density separates them only weakly).
- The flag finds a missing microtubule, not a wrong partner: a join to the wrong microtubule
  nearby can be drawn.
- The kink where a drawn path meets a traced end (median 46° over 50 Å): smoothing those legs would
  remove it.
- MaleMeiosis 4:578, the 40 Å piece the start rule removes, judged a microtubule: unconfirmed.
- From the 1.13.0 review, still open: the kink at a guarded Monopoles joint, the Monopoles join
  lost to smoothing before the matcher, FemalePN MT 90 + MT 106.
- Final-review minors deferred: listed in the 1.14.0 release notes of the session.
