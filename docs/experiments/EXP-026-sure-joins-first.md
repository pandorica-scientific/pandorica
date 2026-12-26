# EXP-026 — 1.20.0: sure joins first, one placement, the height missing at the seam

- **Date:** 2026-12-24 to 2026-12-26
- **Status:** done. Built as 1.20.0. Three of its own bars were missed (below); the maintainer kept the build as it is,
  the placement's height at the seam included (2026-12-26).
- **Data kind:** real, and made cuts with a known answer. The four test stacks and the four shared cases (101 cuts),
  as in EXP-025. Cases are named by number only.
- **Code:** branch `release/1.20.0` from `main` at `26634ef` (1.19.0) and the working tree after it; every check ran
  on a frozen copy. Machine: Apple M1 Pro, 10 cores, 32 GB; data on an external spinning disk. Scripts (local, not in
  git): `scratch-workspace/rethink-2026-12/`, `scratch-workspace/release-1.20.0/`.
- **Design:** `docs/superpowers/specs/2026-12-25-1.20.0-sure-joins-first-design.md`.

## Question

The join step of 1.19.0 needs many guards, and wrong joins still come through. Is that one fault seen from many sides?
And what happens if only the joins that are nearly certain place and bend the sections, while every other one is
labelled and changes nothing?

## Setup

- **Truths.** The curated stack; FemalePN (179 joins); 326 joins of the shared cases judged by eye earlier, split in
  half before the work began: 166 to develop on, 160 hidden and used once, at the end of the investigation.
- **Fakes.** 101 pairs of faces that do not belong together (sections exchanged), 45 pairs with the upper section
  turned over, and 101 with it mirrored. The mirrored ones set the placement's two limits, so they prove nothing.
- **Made cuts.** 95 cuts made by cutting one real section in two, with a missing slab and a known deformation. Their
  truth has a fault: a microtubule traced in two pieces counts as two. 368 of 5,081 loose ends have such a partner on
  their own line, 40 would by chance.
- **Method.** Thirteen audits of single steps with a critic and a checker, then three designs against one test with
  bars written before any was built, then one page of 98 places for the maintainer, who judged them without knowing
  which design made what.
- **The build** was compared with the chosen design cut by cut, then measured on the same sets, then as whole
  stitches.

## Result

### One cause behind most guards

At a cut, material is missing and the tracer stops short of the face. The two ends of one microtubule therefore lie
apart **along** it, by its slope times the height between them. 1.19.0 read this step as a shift or a bend and warped
the section to close it. Three things followed: right partners moved apart, wrong ones came close, and each needed the
next guard. A share of joins that "look impossible" (ends far apart sideways) had been used as a sign of errors. It
measures this step instead: 39 of 40 such joins are right by eye, and that share is not used any more.

The second cause: doubtful joins bent the section as much as certain ones, and then confirmed themselves.

### Three designs, one test

| | 1.19.0, most certain joins | A: its decision model, corrected | B: a small new model | C: a random field with its own uncertainty |
|---|---|---|---|---|
| Sure joins, 101 cuts | 33,365 | 44,119 | 38,780 | 43,351 |
| Curated, right / wrong partner | 1,078 / 0 | 1,156 / 0 | 1,191 / 0 | 1,168 / 0 |
| FemalePN, right / wrong | 120 / 0 | 130 / 0 | 151 / 0 | 153 / 0 |
| Judged by eye on the page, right / wrong | not asked | 70 / 0 | 42 / 1 | 68 / 1 |

All three missed two of the bars set beforehand: the share that looks impossible, and wrong joins on made cuts. Both
measures turned out to be at fault (above, and the microtubules traced in two pieces). A went on. On the hidden joins:

| | Right | Wrong |
|---|---|---|
| 1.19.0, all joins | 79 | 15 |
| 1.19.0, odds of 20 to 1 or better | 36 | 3 |
| A, sure | 54 | 2 |
| A, sure and possible | 74 | 7 |

It passed the rule for the sure group and missed the one for both groups by two joins (76 right were asked).

### The placement

The maintainer chose between the old and the new placement on the ten cuts where they differ most, without names: six
times the new one, four times that of 1.19.0. On the four the new placement had slid the section back along a common
lean, by 150 Å on the median cut and up to 550 Å: the missing height again. It is now one of the unknowns of the
placement. **This change did not pass its own rules**: on the joins judged by eye four of 68 right ones fell from sure
to possible, and one of the two joins judged wrong on the page became sure. It is in 1.20.0 because the pictures of
the two faces agree clearly better with it (shared cases 0.118 → 0.131), and because the cut it repairs was about
1,560 Å off.

### The build, on single cuts

| | Asked | Found |
|---|---|---|
| Real cuts placed | at least 98 of 101, all 22 of the test stacks | 99, all 22 |
| Exchanged and turned-over pairs placed | none | none of 146 |
| Curated, sure joins | at least 1,150 right, no wrong partner | 1,154 right, 0 wrong partner, 99 on ends without a partner in the truth |
| FemalePN, sure joins | at least 130 right, none wrong | 135 right, 0 wrong |
| The 88 judged joins, wrong ones made sure | at most 1 of 2 | **2 of 2: missed**; 68 of the 85 right ones are sure, 16 possible, 1 is not made |
| Smallest det J of the warps | no fold | 0.50, no fold; the inverse converges everywhere |

- Sure and possible joins together: curated 1,203 right and 2 wrong partners; FemalePN 165 right and 3 wrong.
- By level, the possible joins on both truths and the judged ones: level 3, 45 right and 2 wrong; level 2, 35 and 2;
  level 1, 31 and 7. The level ranks them; it is not a probability.
- The two cuts that are not placed are in case 3. One has seven weak pairs of ends, the other pictures that hardly
  agree. Five more cuts of case 3 are placed with fewer than 7 sure joins.
- Exchanging lower and upper section gives 44,091 of 44,967 sure joins again.
- Made cuts: the ends come to lie 44 Å (test stacks) and 129 Å (shared cases) from their true place on the median cut.

### What the code review found, each change measured alone

Two fresh reviewers read the build. A new set of fakes came from it, ends alone: windows of 0.8 × 0.8 µm at the
densest place of real faces (81 mirrored, 70 exchanged, 81 right ones) and 160 pairs of made faces; and 40 made
sections whose microtubules all lie along a line.

| Change | Single cuts | New fakes |
|---|---|---|
| Before | 44,967 sure joins; curated 1,154 / 0, FemalePN 135 / 0 | 63 of 311 unrelated pairs **placed**; sections along a line up to 18,600 Å off at a corner |
| Pixel centres of the shrunk pictures | FemalePN 136 / 0 | same |
| No step at the border of the data | same; made pictures with a black frame agree at z 25 or more, before 2 to 18 | same |
| Only sure joins speak for a placement | same | **none of 311 placed** (right ones 64 of 81, before 66) |
| Spacing of the denser face | FemalePN 141 / 0 | same |
| The field has one shift, no free linear map | same | along a line: 17 to 68 Å off on the median, worst 1,752 Å |
| One held fit for the pull's stretch and the plain part | same | along a line: worst 157 Å |

Three steps of the search were tried without: moving every candidate by the pictures beforehand changes nothing (left
out, 23 % faster); the last polishing makes 18 cuts better and none worse (kept); four heights instead of two make 53
cuts better and one worse (kept). The limit for the joins was set again by the same rule on a larger set, 2,000 made
pairs, 384 mirrored windows and the 101 mirrored pairs: highest value 30.6, limit 61.

The final code on the same single cuts: 99 of 101 placed, all 22 of the test stacks; none of the 146 and none of the
311 unrelated pairs; 44,915 sure joins, curated 1,154 right and no wrong partner, FemalePN 141 right and none wrong.
No warp folds: smallest det J 0.58, a margin around the image included. All 85 joins judged right on the page are
found, 68 as sure and 17 as possible; both judged wrong are still sure.

### Whole stitches against 1.19.0

The eight datasets stitched by the command, same data, same machine. Right / wrong:

| | 1.19.0 | 1.20.0, sure | 1.20.0, sure and possible |
|---|---|---|---|
| Joins, 101 cuts | 54,738 | 44,904 | 57,001 |
| Curated, 1,226 joins (wrong: a wrong partner) | 1,199 / 0 | 1,157 / 0 | 1,202 / 2 |
| `pandorica score`, curated: recall, precision, F1 | 0.978, 0.908, 0.942 | 0.944, 0.923, 0.933 | 0.980, 0.910, 0.944 |
| FemalePN, 179 joins | 168 / 1 | 141 / 0 | 165 / 3 |
| Shared cases, the joins judged to develop on | 78 / 23 | 64 / 3 | 96 / 10 |
| Shared cases, the 88 joins of the page (85 right, 2 wrong, 1 unclear) | not asked | 68 / 2 | 85 / 2 |

- **Every file tells the same.** On all eight datasets the graph, the graph of the possible joins (a file of its own at
  that time, see the last part of the results), the record and the report hold the same joins.
- **The two faces agree better**: 0.1579 → 0.1658 on average over the 101 cuts (+0.0079 ± 0.0025), better by more than
  0.005 at 58 cuts and worse at 18. The worst are case 3, cut 1→2, which is not placed now (0.231 → 0.091), FemalePN
  10→11 (0.324 → 0.278) and three more cuts of case 3.
- **Fewer image fills are kept**, 47 instead of 79. The new warp alone already agrees as well as the old warp with its
  fill at the cuts that lost one (0.1607 and 0.1608 over 33 cuts, measured before the review), so the fill has less to
  add and does not pass its own check.
- **The changes after the review cost a little agreement**, 0.0014 ± 0.0007, nearly all at six cuts whose fill no
  longer passes its check.
- **No warp folds.** The smallest det J is 0.65 on the image, 0.78 for the half a face carries. The gradient of that half
  is at most 0.28; the export's inverse needs less than 1. (The 0.58 above includes a margin around the image.)
- **Not placed**: case 3, cuts 1→2 and 34→35. 1.19.0 joined the second one. It left eight cuts apart, and 1.20.0
  places seven of them. Five placed cuts of case 3 have fewer than 8 sure joins and so no bend; four of them have
  none.
- **The placement against the ten cuts judged by eye**: the final one lies nearer to the preferred placement on 7 of
  10. On the other three the maintainer had preferred 1.19.0's: case 1, cut 6→7, now 1,537 Å from it; case 3, cut
      13→14, 426 Å; case 3, cut 34→35, not placed.

### Without images

The same graphs without their volumes. How far do the ends of the upper section end up, pose and warp together, from
where the same version puts them with the images (median over the ends of a cut)?

| | Cuts | 1.19.0 connects | within 500 Å | within 1,000 Å | 1.20.0 places | within 500 Å | within 1,000 Å |
|---|---|---|---|---|---|---|---|
| Curated, FemalePN, MaleMeiosis, Monopoles | 22 | 22 | 22 | 22 | 22 | 22 | 22 |
| Case 1 | 13 | 10 | 8 | 9 | 11 | 11 | 11 |
| Case 2 | 20 | 17 | 16 | 16 | 19 | 19 | 19 |
| Case 3 | 35 | 22 | 14 | 21 | 28 | 28 | 28 |
| Case 4 | 11 | 11 | 10 | 10 | 11 | 11 | 11 |
| All | 101 | 82 | 70 | 78 | **91** | **91** | **91** |

Nine more cuts are placed, and a run without images now gives nearly the same stitch as one with them: nine cuts in
ten move by at most 54 Å, against 683 Å in 1.19.0. Measured by the pose alone 1.19.0 looks much worse (63 of 82 within
1,500 Å), but its warp made up for most of that at the microtubules. On FemalePN 1.19.0 joined 118 right and 8 wrong
pairs without images, 1.20.0 141 and none.

### Case bundles

Each of the four test stacks was stitched once more with `--share`: the graph, the graphs of the possible and the
removed joins and the record are the same bytes as without it, and each bundle replays to the same bytes.

| | Curated | FemalePN | MaleMeiosis | Monopoles |
|---|---|---|---|---|
| Bundle | 0.77 GB | 1.80 GB | 0.79 GB | 7.03 GB |
| Run without → with | 66 → 87 s | 241 → 314 s | 79 → 138 s | 524 → 706 s |
| Replay | 12 s | 21 s | 12 s | 172 s |

The four shared bundles, made by 1.15.0, all replay to the end. **The limit of half the volume costs something**: the
terms had promised it, and the code had not kept it. On the curated stack it now leaves out the full-resolution boxes
around unjoined ends at three of four cuts, on MaleMeiosis too.
The replay is not touched.

### Time

Seconds for a whole run, one run each. The cases are replays, which write no volume.

| | Curated | FemalePN | MaleMeiosis | Monopoles | Case 1 | Case 2 | Case 3 | Case 4 | All |
|---|---|---|---|---|---|---|---|---|---|
| 1.19.0 | 85 | 282 | 108 | 852 | 329 | 360 | 927 | 516 | 3,459 |
| 1.20.0 | 66 | 241 | 79 | 524 | 79 | 103 | 323 | 295 | 1,710 |

### Installed as a user would

The package was built, installed with the locked versions into a new environment and run from another folder on the
curated stack. The graphs and the record are the same bytes as above. With `--no-refine-tracks`, with `--downscale 4`
(11 s) and with the sections as MRC volumes and IMOD models the runs end well; the first two score the same. An IMOD
model has no place for the labels, so there the possible joins are in the record only. Forty deliberate faults were
put into the new code one at a time, and a test noticed each.

### The possible joins in the main graph

All of the above was measured while the possible joins had a second graph file. The maintainer then asked for them in
the main graph, with labels. Now each is a segment of its own between the two ends, on their nodes, in the Amira label
group `Joins`, whose value is its level. A microtubule has the value 0, "no label". This follows the files at hand: in
a graph saved by Amira itself, 4,087 of 4,884 segments have 0 in the label group, and tardis-em writes 0 for "not in
it". (At first the microtubules had a label of their own; the reader of tardis-em-analysis then listed every segment
under `Joins`. Now it lists the 67 possible joins of the curated stack and nothing else.) The file was not opened in
Amira here.

All eight datasets were stitched again with it and compared with the runs above:

- the microtubules are the same: nodes, segments, points and every other field, number for number;
- the 12,096 possible joins in the graphs have the numbers, levels, places and microtubules they had in the second file,
  and no node carries two of them (one more, of 12,097, lost its end to the clean-up);
- the record and the graph of the removed tracks are the same bytes, and so is the curated volume.

A fresh reviewer ran 1,200 random made stacks through the export before and after the change: no crash, the same
records, all 5,766 links in the right place. The review also found that a stitched graph used as the input of another
stitch would have brought its links in as microtubules; the loader now leaves them out and says so. Fourteen
deliberate faults were put into the new code; three were not noticed at first and got a test each.

A program that takes every segment for a microtubule must leave the links out.

**Labels for any graph.** The code that writes the label group now serves every Amira graph: labels on nodes, segments,
points or entire segments, and the labels a graph came with are kept (`SpatialGraph.with_labels`). All eight datasets
were stitched once more after the change of the microtubules' label to 0: every other field, the records, the removed
tracks and the curated volume are the same bytes. 600 random graphs with labels came back as written; 30 graphs saved by
Amira, tardis-em or pandorica read as before. A fresh reviewer found no fault with ordinary labels and eight at the edges
(the worst: a name outside Latin-1 emptied the file being written); all are fixed. 47 deliberate faults were put into the
code, and a test notices each. No graph saved by Amira with labels on its points was at hand; that part is written like
the other two and has not been opened in Amira.

### Joins that cross, judged by eye

In the finished stitches 89 pairs of sure joins cross each other when seen from above: 61 in case 3, 25 in case 4, 2
in case 2 and 1 in Monopoles. The maintainer judged all of them from the sections' images, with the two ways to pair
the four ends in a balanced order and no word on which one was drawn. **The drawn pairing was chosen at 85 of the 89
places**: 38 of the 41 where the microtubules run nearly parallel (within 20°), 47 of the 48 where they lean
differently. 1.19.0 had 129 of the 170 joins at those 85 places.

At the other four (three in case 3, one in case 4) the other pairing was chosen at first. The pictures had misled there:
they set the two sections face to face, without the height missing between them (130 to 315 Å at these four). Without it
one of the two joins chosen fits better than either drawn one at three of the four places. With a height, whichever, the
two never fit together: one asks for more height, the other for less. A second page put the missing height back in, and
**on it the drawn pairing was chosen at all four**. That second look was not blind: the page said which pairing was drawn
and by how much the ends of each miss each other. So 85 of 89 is the blind result, 89 of 89 the final one. The drawn pairing
is also the one that turns less at 87 of the 89 places, these four included.

**Crossing from above is the wrong test.** A guard against crossings is meant for one fault: two parallel microtubules
that exchange partners at the seam, so that each comes out on the other's side. Two leaning microtubules at different
heights cross from above without it. Measured directly, with each end carried along its microtubule through the
missing height, for all pairs of joined neighbours within 1,500 Å and 20° of each other:

| | parallel pairs | change sides at the seam | of them 125 Å or more apart |
|---|---|---|---|
| 1.19.0, with its crossing guard | 43,212 | 105 | 62 |
| 1.20.0, sure joins, no guard | 26,827 | 0 | 0 |

Both rows are measured in the frame of 1.20.0. With the two joins of a pair left out of the field they are measured
in, it is still 0 (of 26,865). This is what the decision should give: it chooses the set of pairs with the best sum,
and an exchange makes both joins worse.

The guard of 1.19.0 acted 99 times on the eight datasets. Of the 157 joins it took apart 31 are sure joins now; of the
121 it made instead, 3 are. None of them is at one of the 89 places.

## What it means

Most guards were there for two faults: a missing piece of geometry, and doubtful joins that were allowed to move
sections. With the height at the seam in the model, and only the nearly certain joins in charge, those guards had
nothing left to do and are gone. By the pictures the sections lie a little better on average, though not at every cut;
more of them are placed without images; and a run takes half the time.

The price: fewer joins are drawn. Against 1.19.0 the sure group holds 42 fewer right joins on the curated stack and 27
fewer on FemalePN. Nearly all of them are among the possible joins, with their label. And certain is not infallible:
five joins judged wrong by eye are sure. Their share is small, but the
odds of 20 to 1 are the model's own, not a measured error rate.

**Bars that were missed.** (1) Both joins judged wrong on the page are sure; at most one was allowed. (2) The
placement's new height did not pass its own two rules. (3) On the hidden joins, both groups together held two right
joins fewer than asked. Each was reported and none was moved.

## Limits

- A cut with a handful of microtubules and no images is not placed. On perfect made faces 12 joins are about the
  least.
- A microtubule that is traced twice has two equal partners, so its joins are only possible. The clean-up removes such
  copies before the joins; it is on by default.
- Traces are cut at the volume's box and sections are stacked face to face. Undoing the first alone gave 60 more
  curated joins in the investigation, but needs a new way to find the face.
- The test for exchanged partners looks at two neighbours at a time. A whole bundle joined one microtubule further
  along would pass it; that is the placement's to prevent.
- In the shared cases 8.4 % of the sure joins are sure only because they helped to shape the field themselves (test
  stacks 1.3 %); with their own pull left out they would be possible ones. That would not remove the wrong ones:
  curated 1,144 right and no wrong partner, FemalePN 130 and none, judged 61 and 2.
- What the possible joins are worth is known only where people have judged them; the level ranks them.
- The labels are no longer unseen: the hidden half was used once and must not serve as a test again.
