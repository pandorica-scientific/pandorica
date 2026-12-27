# EXP-013 — False matches in the image fill (shipped in 1.12.0)

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-11
- **Status:** done. Shipped in pandorica 1.12.0 (built as 1.11.0, which was not released): a fit the guard accepts is not applied when
  one of its image matches disagrees with its neighbours or is a peak on the edge of the search
  region (`match.disagreeing_matches`; outcome "with disagreeing matches").
- **Data kind:** real: test stacks, one of them checked by hand (with and without graphs).
- **Code:** branch `release/1.11.0`, base `61f15b4`. The scripts are local and not in git.

## Question

EXP-012 found that the image fill, with its settings now following the pixel size, fills one cut
that the fixed settings did not, and moves many of its patches far. Does that fill correct the cut
or damage it? If it damages it, why does the guard accept it, and how can the fill refuse it
without changing the cuts it fills well?

## Setup

- **Movement:** each side of the cut matched between the build with the fill and the build
  without it. The search covers 40 stitched pixels (about 200 nm) a side, so no move is cut off;
  EXP-012's check stopped near 120 nm.
- **Independent check:** the one clear image feature next to the moved region, a long edge. On two
  stretches, the darkest row of the face below and of the face above; the offset is the median
  distance between them.
- **Cause:** the fill's matches saved per interface on the test stacks by wrapping `block_match` in
  a run stopped before the export.
- **Acceptance:** the test stacks rerun with images (CPU export, downscale 2) and compared with
  EXP-012; the checked stack without graphs run with the base and the new code.

## Result

**The fill damages the cut.**
- Movement: many of the patches move far, all in a region where the texture is even and fine.
- Independent check: with the fill the two faces lie two to three times as far apart on the two
  stretches as without it. Both stretches move the same way. The edge passes almost straight
  through the cut, so a real offset of that size across it is unlikely.

**Cause: a few false matches.** Almost all matches of the cut (more than nine in ten) move little. A
handful move many times as far, each in a different direction; their peakiness is just above the
threshold of 4; some lie on the edge of the search region and the rest inside the textured region.
The guard checks only that the warp does not fold or twist, and it accepted a smoothed fit through
them. Every cut the guard refuses on the test stacks has such matches too.

**The check.** Each match is compared with its 8 nearest matches, after a whole-face affine fit
(shift, rotation, scale, shear) is taken out. This is the normalised median test of particle image
velocimetry (Westerweel and Scarano, 2005), with threshold 3 and 2 face pixels of noise at
92.8 Å, scaled with the face pixel. A peak on the edge of the search region also counts. Matches
whose windows nearly coincide count as one.

On the saved matches the false matches score many times the threshold. The highest score on the
other filled cuts is well below it. With up to 3.4° of rotation or 6% of scale added to their
matches nothing is flagged, while the plain test (no affine step) flagged two real cuts at smaller
rotations.

**What changes (acceptance):**

| Run | Output against EXP-012 |
|---|---|
| Checked stack, with graphs | identical (volume, graph, joins); F1 0.940 |
| Two other stacks | identical |
| One stack with the larger pixel size | one fewer cut filled (the one above, with disagreeing matches); only the region of that cut differs; joins identical; the edge offset is as small as without the fill |
| Checked stack without graphs | two cuts that the base filled are now refused (with disagreeing matches) |

On the checked stack without graphs, each of the two refused fits went through two matches that
moved far at peakiness just above 4, among matches that moved little. Compared with the build guided
by microtubules, the base's fills moved those cuts away from it; the refused cuts lie closer to it,
with a median distance two to three times smaller. The other filled cuts are the same in both.

## Conclusion

The guard alone let a few false matches decide a fill. The check stops that on the cuts where it
happened, changes no other filled cut on the test stacks, and leaves guard refusals as they were.

Known limits:
- With 6 to 9 matches the affine step can absorb a false match now and then. In the code
  review's injections it caught 68% at 6 matches and 97% at 10.
- With 4 or 5 matches the affine step is skipped, and a good but curved field can be refused.
- Groups of false matches that agree with each other, away from the search edge, still pass.
- Which cuts the guard accepts still changes with settings 10% apart (EXP-012).
