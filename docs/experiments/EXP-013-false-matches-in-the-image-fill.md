# EXP-013 — False matches in the image fill (shipped in 1.12.0)

- **Date:** 2026-12-11
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): a fit the guard accepts is not applied when
  one of its image matches disagrees with its neighbours or is a peak on the edge of the search
  region (`match.disagreeing_matches`; outcome "with disagreeing matches").
- **Data kind:** real: the curated stack (23.2 Å, with and without graphs), MaleMeiosis
  (23.2 Å), FemalePN and Monopoles (25.72 Å).
- **Code:** branch `release/1.11.0`, base `61f15b4`. Scripts (local, not in git):
  `scratch-workspace/fill-guard/` (`capture.py`, `stats.py`, `outliers.py`, `variant.py`,
  `run.sh`, `compare.py`, `compare_to_mt.py`) and `scratch-workspace/exp012/` (`show_cut.py`,
  `envelope_check.py`); outputs on the external drive under
  `pandorica_data/scratch-workspace/fill-guard/`.

## Question

EXP-012 found that the image fill, with its settings now following the pixel size, fills
FemalePN cut 4-5, which the fixed settings did not, and moves many of its patches far. Does that
fill correct the cut or damage it? If it damages it, why does the guard accept it, and how can
the fill refuse it without changing the cuts it fills well?

## Setup

- **Movement:** each side of the cut matched between the build with the fill and the build
  without it. The search covers 40 stitched pixels (about 200 nm) a side, so no move is cut off;
  EXP-012's check stopped near 120 nm.
- **Independent check:** the one clear feature next to the moved region, the nuclear envelope at
  the bottom of the nucleus. On two stretches (200 and 140 pixel columns), the darkest row of the
  face below and of the face above; the offset is the median distance between them.
- **Cause:** the fill's matches saved per interface on the four stacks by wrapping
  `block_match` in a run stopped before the export.
- **Acceptance:** the four stacks rerun with images (CPU export, downscale 2) and compared with
  EXP-012; the curated stack without graphs run with the base and the new code.

## Result

**The fill damages FemalePN cut 4-5.**
- Movement: median 18 nm, 90th percentile 193 nm, largest 297 nm. A fifth of the 381 patches move
  120 nm or more, all inside the nucleus, where the texture is even and fine.
- Nuclear envelope: without the fill the faces are 10 and 18 nm apart on the two stretches, with
  it 31 and 36 nm. Both stretches move the same way. The nucleus outline is near its widest at
  this cut, so the envelope passes almost straight through it, and a real offset of that size
  across the cut is unlikely.

**Cause: five false matches.** 86 of the cut's 91 matches move 37 nm or less. Five move 440–640
nm, each in a different direction; their peakiness is 4.01–4.15 against a threshold of 4; two
lie on the edge of the search region and three inside the nucleus. The guard checks only that the
warp does not fold or twist, and it accepted a smoothed fit through them. Every cut the guard
refuses on the four stacks (14) has such matches too.

**The check.** Each match is compared with its 8 nearest matches, after a whole-face affine fit
(shift, rotation, scale, shear) is taken out. This is the normalised median test of particle image
velocimetry (Westerweel and Scarano, 2005), with threshold 3 and 2 face pixels of noise at
92.8 Å, scaled with the face pixel. A peak on the edge of the search region also counts. Matches
whose windows nearly coincide count as one.

On the saved matches the false matches at FemalePN cut 4-5 score 16–22. The highest score on the
six other filled cuts is 1.87. With up to 3.4° of rotation or 6% of scale added to their matches
nothing is flagged, while the plain test (no affine step) flagged curated 08->09 at 3.2° and
Monopoles sec12->sec13 at 1.2°.

**What changes (acceptance):**

| Run | Fill | Output against EXP-012 |
|---|---|---|
| Curated | 3/4, as before | identical (volume, graph, joins); F1 0.940 |
| MaleMeiosis | 1/4, as before | identical |
| Monopoles | 1/10, as before | identical |
| FemalePN | 2/4 → 1/4 (cut 4-5 with disagreeing matches) | only sections 4-5 (slices 133–217) differ; graph points there by up to 48 nm (the fill is held at zero on the microtubules); joins identical; envelope 10 and 18 nm again |
| Curated without graphs | 2/4 → 0/4 (cuts 3-4 and 4-5 with disagreeing matches) | see below |

On the curated stack without graphs, the base filled cuts 3-4 and 4-5. Each fit went through two
matches of 360–570 nm at peakiness 4.00–4.06, among matches with a median of 14–25 nm. Compared
with the build guided by microtubules, those fills move the cuts away from it:

| Cut | Base (filled), median / 90th percentile | New (refused), median / 90th percentile |
|---|---|---|
| 3-4 | 37 / 250 nm | 16 / 51 nm |
| 4-5 | 74 / 186 nm | 22 / 79 nm |

Cuts 1-2 and 2-3 are the same in both.

## Conclusion

The guard alone let a few false matches decide a fill. The check stops that on the cuts where it
happened, changes no other filled cut on the four stacks, and leaves guard refusals as they were.

Known limits:
- With 6 to 9 matches the affine step can absorb a false match now and then. In the code
  review's injections it caught 68% at 6 matches and 97% at 10.
- With 4 or 5 matches the affine step is skipped, and a good but curved field can be refused.
- Groups of false matches that agree with each other, away from the search edge, still pass.
- Which cuts the guard accepts still changes with settings 10% apart (EXP-012).
