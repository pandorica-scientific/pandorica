# EXP-026 — 1.20.0: sure joins first, one placement, the height missing at the seam

*Shortened on 2026-12-27: figures and details of the data are not published. The outcome and the
decision are unchanged.*

- **Date:** 2026-12-24 to 2026-12-26
- **Status:** done. Built as 1.20.0. Three of its own bars were missed (below); the maintainer kept the build as it is,
  the placement's height at the seam included (2026-12-26).
- **Data kind:** real, and made cuts with a known answer. The test stacks and the shared cases, as
  in EXP-025.
- **Code:** branch `release/1.20.0` from `main` at `26634ef` (1.19.0) and the working tree after
  it; every check ran on a frozen copy. Machine: Apple M1 Pro, 10 cores, 32 GB; data on a spinning
  disk. Scripts (local, not in git): `scratch-workspace/rethink-2026-12/`,
  `scratch-workspace/release-1.20.0/`.
- **Design:** `docs/superpowers/specs/2026-12-25-1.20.0-sure-joins-first-design.md`.

## Question

The join step of 1.19.0 needs many guards, and wrong joins still come through. Is that one fault seen from many sides?
And what happens if only the joins that are nearly certain place and bend the sections, while every other one is
labelled and changes nothing?

## Setup

- **Truths.** Two checked stacks, whose joins a person checked one by one; and the joins of the
  shared cases judged by eye earlier, split in half before the work began: one half to develop on,
  the other hidden and used once, at the end of the investigation.
- **Fakes.** Pairs of faces that do not belong together (sections exchanged), pairs with the upper
  section turned over, and pairs with it mirrored. The mirrored ones set the placement's two
  limits, so they prove nothing.
- **Made cuts.** Cuts made by cutting one real section in two, with a missing slab and a known
  deformation. Their truth has a fault: a microtubule traced in two pieces counts as two. About 7%
  of the loose ends have such a partner on their own line; by chance it would be under 1%.
- **Method.** Thirteen audits of single steps with a critic and a checker, then three designs
  against one test with bars written before any was built, then one page of places for the
  maintainer, who judged them without knowing which design made what.
- **The build** was compared with the chosen design cut by cut, then measured on the same sets, then as whole
  stitches.

## Result

### One cause behind most guards

At a cut, material is missing and the tracer stops short of the face. The two ends of one
microtubule therefore lie apart **along** it, by its slope times the height between them. 1.19.0
read this step as a shift or a bend and warped the section to close it. Three things followed:
right partners moved apart, wrong ones came close, and each needed the next guard. A share of joins
that "look impossible" (ends far apart sideways) had been used as a sign of errors. It measures
this step instead: nearly all such joins are right by eye, and that share is not used any more.

The second cause: doubtful joins bent the section as much as certain ones, and then confirmed themselves.

### Three designs, one test

Right joins are given as the share of the checked stacks' truths that each design finds.

| | 1.19.0, most certain joins | A: its decision model, corrected | B: a small new model | C: a random field with its own uncertainty |
|---|---|---|---|---|
| Sure joins over all cuts, against 1.19.0 | = | 32% more | 16% more | 30% more |
| Checked stack, right joins (wrong partner) | 88% (0) | 94% (0) | 97% (0) | 95% (0) |
| Second checked stack, right joins (wrong) | 67% (0) | 73% (0) | 84% (0) | 85% (0) |
| Judged by eye on the page | not asked | most right found, none wrong | about half found, one wrong | most found, one wrong |

All three missed two of the bars set beforehand: the share that looks impossible, and wrong joins
on made cuts. Both measures turned out to be at fault (above, and the microtubules traced in two
pieces). A went on. On the hidden joins, share of the joins each version made that were judged
right, and right joins found relative to all of 1.19.0's:

| | Right | Right joins found, against 1.19.0 all joins |
|---|---|---|
| 1.19.0, all joins | 84% | 1.00 |
| 1.19.0, odds of 20 to 1 or better | 92% | 0.46 |
| A, sure | 96% | 0.68 |
| A, sure and possible | 91% | 0.94 |

It passed the rule for the sure group and missed the one for both groups by two joins.

### The placement

The maintainer chose between the old and the new placement on the ten cuts where they differ most,
without names: he chose the new one more often than that of 1.19.0. On the cuts where he preferred
1.19.0's, the new placement had slid the section back along a common lean, by some hundreds of
ångström: the missing height again. It is now one of the unknowns of the placement. **This change
did not pass its own rules**: on the joins judged by eye a few right ones fell from sure to
possible, and one of the two joins judged wrong on the page became sure. It is in 1.20.0 because
the pictures of the two faces agree clearly better with it (mean agreement on the shared cases
about 11% higher), and because it repairs a cut that was far off.

### The build, on single cuts

| | Asked | Found |
|---|---|---|
| Real cuts placed | at least 98%, every cut of the test stacks | 98%, every cut of the test stacks |
| Exchanged and turned-over pairs placed | none | none |
| Checked stack, sure joins | recall at least 0.94, no wrong partner | recall 0.94, 0 wrong partner; about 8% of its sure joins on ends without a partner in the truth |
| Second checked stack, sure joins | recall at least 0.73, none wrong | recall 0.75, 0 wrong |
| The judged joins, wrong ones made sure | at most 1 of 2 | **2 of 2: missed**; 80% of the right ones are sure, 19% possible, one is not made |
| Warps | no fold | no fold; the inverse converges everywhere |

- Sure and possible joins together: checked stack recall 0.98, a wrong partner in under 1%; second
  checked stack recall 0.92, 2% wrong.
- By level, the possible joins on both truths and the judged ones: level 3, 96% right; level 2,
  95%; level 1, 82%. The level ranks them; it is not a probability.
- The cuts that are not placed have only a few weak pairs of ends, or pictures that hardly agree. A
  few more cuts are placed with few sure joins.
- Exchanging lower and upper section gives 98% of the sure joins again.
- Made cuts: the ends come to lie near their true place on the median cut, nearer on the test
  stacks than on the shared cases.

### What the code review found, each change measured alone

Two fresh reviewers read the build. A new set of fakes came from it, ends alone: windows of
0.8 × 0.8 µm at the densest place of real faces (mirrored, exchanged and right ones), pairs of made
faces, and 40 made sections whose microtubules all lie along a line. Before the fixes about 20% of
the unrelated pairs were **placed**, and the sections along a line were up to 18,600 Å off at a
corner. Each change was measured alone:

- Pixel centres of the shrunk pictures, and the spacing of the denser face: the second checked
  stack gains a little (76%, then 79% right); nothing else moves.
- No step at the border of the data: made pictures with a black frame now agree at z 25 or more,
  before 2 to 18.
- Only sure joins speak for a placement: **none of the unrelated pairs is placed any more**; the
  right ones placed fall from 81% to 79%.
- The field has one shift and no free linear map, and one held fit serves the pull's stretch and
  the plain part: along a line the median error falls to 17 to 68 Å and the worst to 157 Å (from
  1,752 Å after the first of the two).

Three steps of the search were tried without: moving every candidate by the pictures beforehand
changes nothing (left out, 23 % faster); the last polishing makes cuts better and none worse
(kept); four heights instead of two make many cuts better and one worse (kept). The limit for the
joins was set again by the same rule on a larger set: twice the highest value found, 61.

The final code on the same single cuts: 98% of the real cuts placed, every cut of the test stacks;
none of the exchanged or turned-over pairs and none of the unrelated windows; checked stack 94%
right and no wrong partner; second stack 79% right and none wrong. No warp folds. Every judged
right join is found, 80% as sure and 20% as possible; both judged wrong are still sure.

### Whole stitches against 1.19.0

Every dataset stitched by the command, same data, same machine.

| | 1.19.0 | 1.20.0, sure | 1.20.0, sure and possible |
|---|---|---|---|
| Checked stack, `pandorica score`: recall, precision, F1 | 0.978, 0.908, 0.942 | 0.944, 0.923, 0.933 | 0.980, 0.910, 0.944 |
| Checked stack, wrong partners | none | none | under 1% |
| Second checked stack, right joins (wrong) | 94% (1 wrong) | 79% (none) | 92% (2% wrong) |
| Shared cases, the joins judged to develop on: right share | 77% | 96% | 91% |
| Shared cases, the joins of the page: right ones found (the 2 wrong ones are in all) | not asked | 80% | 100% |

- Every file tells the same: graph, graph of the possible joins (a file of its own at that time),
  record and report hold the same joins.
- The two faces agree better: on average by +0.0079 ± 0.0025, better by more than 0.005 at 57% of
  the cuts and worse at 18%. The worst losses are at a few cuts, one of which is not placed now.
- About 40% fewer image fills are kept: the new warp alone already agrees as well as the old warp
  with its fill at the cuts that lost one, so the fill has less to add. The changes after the
  review cost a little agreement, 0.0014 ± 0.0007, nearly all at a handful of cuts whose fill no
  longer passes its check.
- No warp folds: the gradient of the half a face carries stays well below 1, which the export's
  inverse needs.
- 1.19.0 joined one of the cuts that are not placed now, but left more cuts apart that 1.20.0
  places. A few placed cuts have few sure joins and so no bend.
- The placement lies nearer to the preferred one on most of the ten cuts judged by eye. Where the
  maintainer had preferred 1.19.0's, it mostly does not.

### Without images

The same graphs without their volumes. How far do the ends of the upper section end up, pose and warp together, from
where the same version puts them with the images (median over the ends of a cut)?

| | 1.19.0 | 1.20.0 |
|---|---|---|
| Cuts connected or placed | 81% | 90% |
| of all cuts, within 500 Å | 69% | 90% |
| of all cuts, within 1,000 Å | 77% | 90% |

All the cuts of the test stacks are placed and within 500 Å in both versions. About a tenth more
cuts are placed, and a run without images now gives nearly the same stitch as one with them: nine
cuts in ten move by only tens of ångström, against hundreds in 1.19.0. Measured by the pose alone
1.19.0 looks much worse, but its warp made up for most of that at the microtubules. On the
second checked stack 1.19.0 joined 66% of the truth's joins right without images, 1.20.0 79%, and
1.20.0 none wrong.

### Case bundles and time

Each test stack was stitched once more with `--share`: the graph, the graphs of the possible and
the removed joins and the record are the same bytes as without it, and each bundle replays to the
same bytes. A shared run takes 30% to 75% longer than a plain one, and a replay a tenth to a third
of the plain run's time. The shared bundles made by 1.15.0 all replay to the end. **The limit of
half the volume costs something**: the terms had promised it, and the code had not kept it. On dense
stacks it now leaves out the full-resolution boxes around unjoined ends at most cuts. The replay is
not touched.

Whole runs, one each (the shared cases are replays, which write no volume): against 1.19.0 the
stitched test stacks run 15 to 40% faster and the replays 40 to 75% faster; all runs together take
about half the time.

### Installed as a user would

The package was built, installed with the locked versions into a new environment and run from
another folder on a checked stack: the same bytes as above. Runs with `--no-refine-tracks`,
`--downscale 4` and with MRC volumes and IMOD models end well (an IMOD model has no place for the
labels, so there the possible joins are in the record only). Forty deliberate faults were put into
the new code one at a time, and a test noticed each.

### The possible joins in the main graph

The maintainer then asked for the possible joins in the main graph, with labels. Now each is a
segment of its own between the two ends, on their nodes, in the Amira label group `Joins`, whose
value is its level. A microtubule has the value 0, "no label", as in graphs saved by Amira itself
and written by tardis-em. (At first the microtubules had a label of their own; the reader of
tardis-em-analysis then listed every segment under `Joins`.) The file was not opened in Amira here.
All datasets were stitched again with it: the microtubules, the record, the removed tracks and the
volume are the same bytes, and the possible joins have the numbers, levels, places and
microtubules they had in the second file (one lost its end to the clean-up).

A fresh reviewer ran 1,200 random made stacks through the export before and after: no crash, the
same records, all 5,766 links in the right place. A stitched graph used as the input of another
stitch would have brought its links in as microtubules; the loader now leaves them out and says
so. A program that takes every segment for a microtubule must leave the links out. Fourteen
deliberate faults were put into the new code; three were not noticed at first and got a test each.

**Labels for any graph.** The code that writes the label group now serves every Amira graph:
labels on nodes, segments, points or entire segments, and the labels a graph came with are kept
(`SpatialGraph.with_labels`). Every other field, the records and the volume stayed the same bytes;
600 random graphs with labels came back as written; 30 graphs saved by Amira, tardis-em or
pandorica read as before. A fresh reviewer found no fault with ordinary labels and eight at the
edges (the worst: a name outside Latin-1 emptied the file being written); all are fixed. 47
deliberate faults were put into the code, and a test notices each. No graph saved by Amira with
labels on its points was at hand; that part has not been opened in Amira.

### Joins that cross, judged by eye

In the finished stitches some pairs of sure joins cross each other when seen from above. The
maintainer judged all of them from the sections' images, with the two ways to pair the four ends
in a balanced order and no word on which one was drawn. **The drawn pairing was chosen at 96% of
the places**: at 93% of those where the microtubules run nearly parallel (within 20°) and at 98%
where they lean differently. 1.19.0 had 76% of the joins at those places right.

At the other places (under 5%) the other pairing was chosen at first. The pictures had misled
there: they set the two sections face to face, without the height missing between them (a few
hundred ångström at these places). Without it one of the two joins chosen fits better than either
drawn one at most of them. With a height, whichever, the two never fit together: one asks for more
height, the other for less. A second page put the missing height back in, and **on it the drawn
pairing was chosen at all of them**. That second look was not blind: the page said which pairing
was drawn and by how much the ends of each miss each other. So 96% is the blind result, 100% the
final one. The drawn pairing is also the one that turns less at 98% of the places, those included.

**Crossing from above is the wrong test.** A guard against crossings is meant for one fault: two parallel microtubules
that exchange partners at the seam, so that each comes out on the other's side. Two leaning microtubules at different
heights cross from above without it. Measured directly, with each end carried along its microtubule through the
missing height, for all pairs of joined neighbours within 1,500 Å and 20° of each other:

| | parallel pairs that change sides at the seam | of them 125 Å or more apart |
|---|---|---|
| 1.19.0, with its crossing guard | 0.24% | 0.14% |
| 1.20.0, sure joins, no guard | 0 | 0 |

Both rows are measured in the frame of 1.20.0. With the two joins of a pair left out of the field
they are measured in, it is still 0. This is what the decision should give: it chooses the set of
pairs with the best sum, and an exchange makes both joins worse.

The guard of 1.19.0 acted many times on the datasets. Of the joins it took apart about a fifth are
sure joins now; of those it made instead about 2% are. None of them is at one of the places judged.

## What it means

Most guards were there for two faults: a missing piece of geometry, and doubtful joins that were allowed to move
sections. With the height at the seam in the model, and only the nearly certain joins in charge, those guards had
nothing left to do and are gone. By the pictures the sections lie a little better on average, though not at every cut;
more of them are placed without images; and a run takes half the time.

The price: fewer joins are drawn. Against 1.19.0 the sure group holds about 3 points of recall less
on one checked stack and about 15 less on the other. Nearly all of them are among the possible
joins, with their label. And certain is not infallible: some joins judged wrong by eye are sure.
Their share is small, but the odds of 20 to 1 are the model's own, not a measured error rate.

**Bars that were missed.** (1) Both joins judged wrong on the page are sure; at most one was allowed. (2) The
placement's new height did not pass its own two rules. (3) On the hidden joins, both groups together held two right
joins fewer than asked. Each was reported and none was moved.

## Limits

- A cut with a handful of microtubules and no images is not placed. On perfect made faces 12 joins are about the
  least.
- A microtubule that is traced twice has two equal partners, so its joins are only possible. The clean-up removes such
  copies before the joins; it is on by default.
- Traces are cut at the volume's box and sections are stacked face to face. Undoing the first
  alone gave about 5 points more recall on a checked stack in the investigation, but needs a new
  way to find the face.
- The test for exchanged partners looks at two neighbours at a time. A whole bundle joined one microtubule further
  along would pass it; that is the placement's to prevent.
- Of the sure joins, 8.4 % on the shared cases are sure only because they helped to shape the field
  themselves (1.3 % on the test stacks); with their own pull left out they would be possible ones.
  That would not remove the wrong ones: the checked stacks would keep about 93% and 73% recall with
  no wrong partner, and the judged wrong joins would stay.
- What the possible joins are worth is known only where people have judged them; the level ranks them.
- The labels are no longer unseen: the hidden half was used once and must not serve as a test again.
