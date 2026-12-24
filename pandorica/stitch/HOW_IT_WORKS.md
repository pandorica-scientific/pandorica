<p align="center">
  <img alt="pandorica.stitch" src="../../resources/assets/pandorica-tile-512.png" width="96">
</p>

# How the stitcher works — a plain-language tour

A short walkthrough you can hand to a colleague, student, or reviewer who is
not a specialist. No math required. The dense reference (algorithms, file
paths, citations) lives in [`README.md`](README.md) next door.

---

## The problem in one picture

A biological sample is often too thick to image at high resolution in one go.
So we **slice it** into thin sections, image each one in the microscope, and
then need to **glue them back** into a single 3D volume:

```
            REAL SAMPLE                      WHAT THE MICROSCOPE GIVES US

           ┌──────────┐                       ┌──────────┐  ← section 4
           │          │                       └──────────┘
           │          │                       ┌──────────┐  ← section 3
           │          │      →  cut  →        └──────────┘
           │          │                       ┌──────────┐  ← section 2
           │          │                       └──────────┘
           └──────────┘                       ┌──────────┐  ← section 1
                                              └──────────┘
                                              (each one rotated,
                                               shifted, and DISTORTED
                                               during prep — we don't
                                               know how)
```

The stitcher's job: figure out how each section was placed and deformed,
reverse it, and paste them all into one consistent volume.

---

## Two kinds of distortion → two stages

The key to the whole tool is realising that a cut section is messed up in
**two very different ways**, and each one needs a different fix.

**1. A global squish — from the knife.** As the diamond knife shaves off each
slice, it squashes the slice in the direction it is cutting — like a rolling
pin pushing dough: a little shorter along the roll, a little wider across.
Every part of the slice gets the *same* squash, so it is a **single
whole-slice stretch** (and it can stretch differently along x than along y —
that is what "anisotropic" means).

**2. A local, uneven shrink — from baking.** Before we image it, we "bake" the
slice under the electron beam so it stops moving — the beam shrinks the
plastic to stabilise it. But it does **not** shrink evenly: dense regions pull
in more, sparse regions less, so the slice ends up puckered — some spots
tugged in, others bulging out. Like a sheet of shrink-wrap heated unevenly. No
single stretch can describe that; it is **different in every spot**.

```
     GLOBAL squish (knife)              LOCAL uneven shrink (baking)
     same everywhere                    different in every spot

     ┌──────────────┐                   ┌──────────────┐
     │  ↘        ↙  │                   │   →   ←   ↗  │
     │      ↓↓      │   one stretch     │  ↖    ·    ↘ │   a different
     │      ↓↓      │   for the whole   │     ↗   ←    │   nudge at
     │  ↗        ↖  │   slice           │  ↙    →   ↖  │   each point
     └──────────────┘                   └──────────────┘
        → COARSE stage                     → FINE stage
```

So we undo them in two stages:

- **COARSE** — one big whole-slice move (rotate + shift + stretch) that gets
  the slices roughly on top of each other and undoes the knife squish.
- **FINE** — a gentle, spot-by-spot bend that undoes the uneven baking pucker.

And the two stages use **two different sources of evidence**, each suited to
its job:

- The **image** shows the whole slice at once, so it is the natural way to
  judge the big coarse move — including the knife squish, which is the same
  everywhere and easy to read from the overall picture.
- The **microtubules** (MTs for short: tiny tube-shaped fibres scattered densely
  through the cell) are the natural way to pin down the uneven local bend — they act like
  thousands of tiny survey markers, each saying "*this exact spot* moved
  here." Where there are no microtubules (often the corners), we fall back to
  matching the image content itself.

---

## What goes in and what comes out

You give the tool a folder with one 3D image (a *volume*) per section, and, if you have them,
the traced microtubules of each section (a *graph*). A graph belongs to the volume whose file
name it contains: `sec01.mrc` and `sec01.mod`, or `sec01.am` and `sec01_spatialGraph.am`.

- **Volumes** can come from Amira (`.am`, 8-bit, 16-bit or decimal values), from IMOD or other
  tomography software (MRC files, `.mrc` or `.rec`), or be a TIFF stack (`.tif`, one page per
  slice).
- **Graphs** can be Amira spatial graphs or IMOD models (`.mod`). In an IMOD model each open
  line is one microtubule; closed outlines and scattered points are skipped.

What comes out is in the same kind of file you put in, with the same kind of values: Amira in,
Amira out; MRC or TIFF in, MRC out; an IMOD model in, an IMOD model out, which opens on the
stitched MRC in IMOD's viewer. The stitched volume is as large as the sections need once they
are in place, so sections of different sizes all fit in whole.

What the tool checks, and puts right where it can, before it starts:

- **The size of a pixel**, in ångström. Amira and most MRC files record it; a TIFF stack does not,
  so you tell the tool with `--pixel-size`. If a file and you disagree by more than 1%, it stops
  and asks. If you know a file's value is wrong, `--force-pixel-size` replaces it in every file
  (the traced lines of an Amira graph are already in ångström and are left as they are).
- **That each graph was traced on its own volume.** A model traced on a cut-out, binned or
  rotated copy would land in the wrong place. The tool compares what the model records about its
  image with the volume next to it, and stops with the IMOD command that converts the model if
  they differ. A traced line that runs a little past its volume is cut where it leaves the
  volume, because the tomogram has no data there; the log counts these lines. An Amira graph of
  a volume that was cropped in Amira is moved back onto its volume.
- **One pixel size for the whole stack.** The tool takes the pixel size that most volumes share.
  A volume with another pixel size, or with voxels that are not cubes, is resampled to it while
  it is read. The traced lines are in ångström and stay as they are. Voxels that are not cubes
  get a warning: a wrong z spacing in a file header would stretch the section, and
  `--force-pixel-size` reads cubes instead.
- **Dense matter is dark.** A section that was stored with inverted contrast (dense matter
  bright) looks like another image to the tool. It is found from the grey values of its faces,
  and read flipped when the images then match its neighbours better. The flip undoes the
  inversion exactly (255 − value for 8-bit data, 4095 − value for 12-bit data), so empty
  borders stay empty. The check uses no microtubules.
- **Pixels without a value.** Zero means "no data here". In a volume of decimal values, a pixel
  that is not a number (NaN) is read the same way.

The log names each section's formats and pixel size, and where that pixel size came from.

---

## The pipeline at a glance

```mermaid
flowchart TB
    A[Stack of sections<br/>image volumes: Amira, MRC or TIFF<br/>+ optional microtubule (MT) graphs: Amira or IMOD] --> R[Clean the traced microtubules<br/>copies, tiny pieces, overlaps,<br/>jerks, breaks inside a section]
    R --> B[1. COARSE — read the whole-slice move<br/>from the IMAGE:<br/>rotation + shift + stretch]
    B --> C[Apply that same move<br/>to the microtubules too]
    C --> D[2. FINE, at every cut —<br/>find the real microtubule tips,<br/>search the bend, then decide which tips join<br/>and undo joins that cross;<br/>image features fill the gaps]
    D --> E[3. Check every joint<br/>quality-control certificate, QC]
    E -->|all pass| F[Stitched volume<br/>+ microtubules joined across the cuts,<br/>cleaned once more at the seams,<br/>in the input's file format]
    E -->|any fail| G[Flag for review<br/>never silently wrong]
```

Here is what each stage actually does, why it matters, and what could go
wrong if you skip it.

---

## Stage 1 — Coarse: line up the whole slice from the image

For each cut we compare the **bottom face of the upper section** with the
**top face of the lower section** — two pictures that, if the prep had been
perfect, would be identical. We read three things off them:

**Rotation.** We spin one image over every angle from 0° to 360° and, at each
angle, count how many small image patches find a confident partner on the
other face. The right angle has the most agreeing patches.

```
       angle = 0°     angle = 45°     angle = 90°    ...   angle = 130°
       ──────────     ──────────      ──────────           ──────────
        few patches    some patches    few patches          MOST patches
        agree          agree           agree                agree  ✓
```

Why brute-force every angle? A common shortcut reads the rotation from the
overall *shape* of the slice. But many slices are round-ish or symmetric, and
then the shape shortcut gives the wrong answer or none at all. Sweeping every
angle is slower but is far harder to fool. It can still fail on a near-round
slice with nothing distinctive inside it; the microtubule check described
later (a low match fraction) catches that case and re-estimates the rotation.

This also settles the **upside-down question** for free. A symmetric slice
turned 180° looks almost the same — the classic ambiguity — but a *wrong*
flip leaves only a handful of patches agreeing, so it simply loses the count.

```
   These two are near-mirror images...    ...but the wrong flip leaves
                                            far fewer patches matching,
   ●   ●   ●          ●   ●   ●             so it loses on the count.
     ●   ●      vs.     ●   ●               When the two are a true
   ●   ●   ●          ●   ●   ●             tie, we ABSTAIN (below).
```

When two angles genuinely tie (a nearly round slice with no strong cue), we
compare the images one more way over a fixed central disk, cross-check against
the traced **outline** of the slice — and if it is still a coin-flip, we
**ABSTAIN**: the interface is flagged for review rather than guessed at.
(Silently picking the wrong flip ruins the whole volume downstream.)

**Shift.** The same patch-matching that scored the rotation also tells us how
far the slice slid sideways. If too few patches agree (a featureless or
badly-decorrelated face), we drop the shift to zero and flag the interface
rather than inject a noisy guess.

**Stretch (the knife squish).** Once the rotation is locked, we measure how
much the slice was stretched — and crucially, **independently along x and y**
(it can be squished more one way than the other). A plain "zoom" number cannot
capture that, so we keep the full stretch. This is the part that undoes the
knife compression.

**Then — and this is the whole point — we apply this one coarse move to the
microtubules too.** Both the image and the fibres now sit in the same
roughly-aligned frame, so the fine stage can start from there.

**When the image gets it wrong — the microtubules can rescue it.** On a hard
interface (a near-round slice with no clear outline) the image can occasionally
read the rotation badly wrong. The fibres are the safety net: when the matched
fraction collapses — the tell-tale of a wrong coarse move — or when too few image
patches agreed for the image to trust its own reading, the tool re-estimates
the rotation *and* the x/y stretch straight from the dense microtubule stubs. A
right rotation can still sit far off to one side, so the tool also tries the shift
on which most stubs agree (a vote over all stub-to-stub offsets). A new move is
adopted only when it clearly joins more tips than the image's, judged with the same
warp the rest of the run uses; a stretch is tried only where it predicts joins it
was not fitted on better than rotation and shift alone. So a single bad image reading
does not sink the interface; the fibres correct it.

**A stretch that is not there.** Sometimes the image reads the rotation and the shift
right and then adds a stretch that does not exist. A wrong stretch also turns and moves
the slice, and the tips stop pairing. So before any rescue the tool asks the tips: do you
pair clearly better with the image's own rotation and shift, as they were before the
stretch? If they do, the stretch goes.

**Then one more fit.** A slice that was just corrected sits close, but not always exactly.
Its own joins say where it should be, so it is placed again on them, and the joins are
decided again, as long as more tips join each time (five times at most). A slice in the
wrong place gains nothing from this: its few joins do not agree with each other.

---

## Stage 2 — Fine: bend locally to undo the uneven shrink

The coarse move gets the slices close, but the uneven baking pucker remains.
To close it we need a *local* fix, and microtubules are the survey markers
that drive it.

**Find the real tip.** Every microtubule that crossed the cut leaves a **stub
on each side**. The stub on the top of section N is the same fibre as a stub
on the bottom of section N+1:

```
   section N+1   ──────────────────
                       ▲  ▲  ▲     ← MT stubs on the bottom face
                       │  │  │
                  ─ ─ ─│─ ─│─ ─│─ ─    ← (the slice cut)
                       │  │  │
                       ▼  ▼  ▼     ← matching stubs on the top face
   section N     ──────────────────
```

Each microtubule is traced as a line of points, and its tip at a face is the
**end of that line nearer the face**, found by walking along the line. (Simply
taking the point nearest the face fails for a wavy or flat microtubule: a bump
in the middle can sit closer to the face than either end.) The direction the
fibre travels is read from the stretch of line just behind the tip, skipping
the last 15 nm, because a hand-traced tip often bends at the very end:

```
       ════════════ cut face ════════════
              ·                 ╮  ← bent last bit: skipped
       bump → ●  ← NOT the end   │
             ╱ ╲                 │  ← direction read here
            ╱   ╲___● real tip   │
```

A tip counts as a boundary end when it lies **within 100 nm of the face**. A
tip deeper than that belongs to a microtubule that ended inside the section.

**Two jobs, two matchers.** The stubs serve two different purposes, and each
needs a different kind of pairing:

1. **Aligning** the sections (finding the bend) wants as many reliable pairs as
   possible: more pins, a better-supported bend.
2. **Joining** microtubules wants only the right pairs. Many tips near a cut are
   *real ends*, microtubules that stop there, and must stay unjoined.

So each cut is handled in two steps:

```mermaid
flowchart LR
    T[Tips near the cut<br/>within 100 nm] --> S1[Step 1 · search the bend<br/>pair as many tips as the gates allow,<br/>bend, pair again]
    S1 --> S2[Step 2 · decide the joins<br/>same fibre, or an unrelated tip nearby?<br/>tips may stay unpaired]
    S2 --> CG[Crossing guard<br/>undo joins that cross]
    CG --> W[Final bend<br/>from the joined pairs]
    W --> Q[QC certificate]
```

**Step 1 — search the bend.** We pair the stubs with **Hungarian matching** —
the math version of seating dinner guests so every guest gets exactly one chair
and the total closeness is best. Distances are measured in **ρ units** (the
typical spacing between fibres), and each stub's pointing direction counts too.
Obvious mismatched pairs are thrown out. The bend is then fitted on these pairs
(see below), the stubs are moved by it, and they are paired again: true
partners that the uneven shrink had pushed apart come within reach, while a
false neighbour is not pulled along coherently. This repeats until the pairing
stops improving. There is only ever **one bend**: each time it is fitted afresh
from where the stubs lay before any bending, so it changes whenever the pairs
change and is never laid on top of an earlier bend.

**Step 2 — decide the joins.** In the frame step 1 found, every candidate pair
(a tip on each side, close enough and pointing roughly the same way) gets one
question: *is this more likely the same microtubule, or an unrelated tip that
happens to be nearby?* The answer weighs:

```mermaid
flowchart TB
    P[Candidate pair:<br/>a tip on each side,<br/>within 250 nm and 60°] --> O[Offset between the tips<br/>sideways: strict<br/>along the fibre: more slack]
    P --> S[Where a slanted fibre<br/>should come out<br/>on the other side]
    P --> N[That offset compared with<br/>the neighbours' shared shift]
    P --> A[Angle between<br/>the two directions]
    P --> Z[How deep each tip<br/>sits below the cut]
    P --> B[How crowded<br/>the area is]
    O & S & N & A & Z & B --> L{Same microtubule<br/>more likely than<br/>an unrelated tip?}
    L -->|yes| J[Join · one partner each]
    L -->|no| U[Leave both unpaired]
```

- **Offset, with more slack along the fibre.** A tip traced a little too long or
  too short shifts *along* its microtubule; a wrong partner usually sits
  *beside* it. So an offset along the fibre is forgiven about twice as much as
  the same offset sideways. How much exactly is measured on each cut.
- **Slant and depth.** A microtubule that crosses the cut at a slant, with its
  tips a little below the two cut faces, comes out further along its own
  direction on the other side. Where enough clear pairs on a cut show this, the
  place where the partner is expected moves along by the measured share. Where
  they do not, nothing moves.
- **Neighbours.** If a whole region is still shifted by the same amount, that
  shift is not held against any single pair in it. How far a neighbourhood
  reaches is chosen on each cut.
- **Angle** between the two travel directions, **depth** of each tip below the
  cut (a tip 80 nm deep rarely continues), and **crowding** (in a dense bundle a
  nearby tip is weaker evidence than in an empty area).

None of these is a fixed threshold tuned to one dataset: how strongly each
counts is **learned on every cut** from the pairs themselves. Each tip gets at
most one partner, and only when "same microtubule" wins. The bend is then fitted
afresh on the joined pairs and the question asked again, until the answer stops
changing (it rarely takes more than a handful of rounds; 25 is the limit). The
final bend and the QC use the joined pairs.

**Undo joins that cross (the crossing guard).** Two microtubules that run side
by side, a few hundred ångström (Å; 10 Å are 1 nm) apart, can be joined the
wrong way round: each tip gets the other's partner. The two joined lines then
swap sides at the cut and make an X:

```
        RIGHT                          WRONG

     a'      b'                     a'      b'
     │       │    section N+1       │       │
     │       │                       ╲     ╱
     │       │                        ╲   ╱
  ───┼───────┼─── cut ───        ──────╳────── cut ───
     │       │                        ╱   ╲
     │       │                       ╱     ╲
     │       │    section N         │       │
     a       b                      a       b
```

Right after the last decision, and before the final bend is fitted, the guard
follows every joined line 3000 Å along its path on both sides of the cut, and
looks at each other line that comes within 150 Å of the join. Two lines make an
X when they run almost parallel (within 12°), stay side by side (on average at
most 900 Å apart, 1000 to 3000 Å before and after the cut) and swap sides at
the cut. The guard then swaps the two partners back; if the other line is a tip
with no partner, it gives the join to that tip instead. It keeps the change
only if the new joins pass the same distance and angle limits as any other join
and make no X themselves; otherwise it leaves both tips unjoined. Lines that
merely pass close are fine: flat microtubules stacked on each other often do.
The guard is always on, with or without images. It is part of deciding the
joins, not of the clean-up described below. It sees only microtubules that have
a tip near the cut.

**Bend to fit — safely.** The matched stub pairs say "this point should move
to there." We honour them with a **thin-plate spline** (TPS) warp: imagine
pressing a thin metal sheet onto a grid of pins — it bends just enough to
touch every pin while staying as flat as possible everywhere else. The pins
are our stub pairs.

This is powerful but **dangerous**: a bad set of pins can fold the sheet over
itself or spin it into a whirlpool — both physically impossible (cells do not
pass through themselves). So we **guard** every bend:

```
   ✗ FOLD (forbidden)         ✗ WHIRLPOOL (forbidden)        ✓ SAFE BEND

     ░░░░░░░░░                  ░░░    ░░░                     ░░░░░░░░░
     ░░░░░░░░░                  ░░░ ↻↻ ░░░                     ░░░▒▒▒░░░
     ▼▼ FOLDS BACK ▲▲           ░░░    ░░░                     ░░░░░░░░░
```

In plain terms: no area may collapse or turn inside-out, and no region may
swirl. If a bend breaks either rule we smooth it more and re-fit; if nothing
makes it safe, the bend is **rejected** and that spot just keeps the coarse
alignment — a bad warp is never applied.

The rules are checked on a grid over the whole joint *and* between every two
neighbouring pins. The second check matters: two pins close together that pull
in different directions can fold the sheet in the small gap between them, too
small for the grid to see.

**The final bend of a cut gets more care.** A tip lies a little below its cut
face, and most microtubules cross the cut at a slant, so the two tips of a right
pair are a little apart sideways. Each joined tip is therefore first moved to its
face along its own slant, and the bend is fitted there, where the two sections
touched. How stiff the bend is, is chosen by leaving some joins out and seeing how
well the others predict them. If the bend still breaks a rule, the few joins at the
trouble spot are followed less closely, step by step, before the whole bend is
given up. Last, the two image faces are compared with and without the bend: a bend
that makes them agree clearly worse than the coarse move alone is left out.

**Fill the gaps with image features.** Microtubules do not cover the whole
slice — the corners are often empty, and that is exactly where features like
mitochondria or dark vesicles were seen to *jump* between sections. So in the
MT-free regions we match the **image content** directly and fold those matches
into the *same* bend, so the corners are pinned too:

```
        WHERE THE MICROTUBULES ARE          WHAT FILLS THE REST

       ┌───────────────────┐               ┌───────────────────┐
       │ .  .   corner   . │               │ ▣  ▣   image    ▣ │
       │   . ███████████ . │               │ ▣  ███████████  ▣ │  ▣ = image
       │ .   ███ MTs ███   │   +   ───►     │    ███ MTs ███    │      feature
       │   . ███████████ . │               │ ▣  ███████████  ▣ │      match
       │ .  .   corner   . │               │ ▣  ▣   (corners) ▣│
       └───────────────────┘               └───────────────────┘
       (MTs only pin the middle)           (image pins the corners)
```

The two sets of matches — fibre stubs and image features — feed one guarded
bend per interface, so the whole slice lines up, middle and corners alike.

The image patches are measured in ångström, not in pixels: on a stack with finer pixels the
tool takes a coarser view of the face and larger patches, so each patch covers the same piece
of the cell. If the whole field of view is smaller than one patch and the distance it may move,
there is nothing safe to match, and that cut gets no fill (the log says so).

A few image matches are simply wrong: a patch of even texture, such as the inside of a nucleus,
can seem to match a spot far away. So before a fill is fitted, every match is compared with the
matches around it, once the overall shift, turn and stretch of the face are taken out. A match
that points somewhere quite different from its neighbours is left out. A few such
matches were enough to pull a whole fill hundreds of nanometres off and push the nuclear
envelope out of line.

The fill must also earn its place. It is fitted on half of the matches and must make the other
half of the face agree better, and by more than fills fitted to the same matches with their
directions scrambled, which carry no information. A fill that does not pass is not used.

A fill that helps the face as a whole can still spoil one part of it, for example around a
single false match whose neighbours disagree among themselves, so that the neighbour test above
cannot single it out. So once a fill is kept, the places where it makes the faces agree worse
are looked at again with the half-fits: where they lose there too, by more than the noise, the
fill is held at zero (the microtubule warp alone) and fitted once more. On a shared case this
lifted a seam's agreement from 0.077 to 0.103.

Both tips of every joined pair are pinned, so the fill should not pull a join apart. But a fill
that must be smoothed to stay safe smooths the pins too, and on the shared cases it pulled a few
joined pairs apart by up to 1,248 Å. So a pair the fill pulls apart further than right joins
are found apart in 19 cases out of 20 (measured on each cut's own joins) is held exactly, and
the fill is fitted again, until no pair is left that far apart. That holds a few pairs a cut;
holding every pin exactly made the faces agree worse at 7 seams.

---

## Stage 3 — Check every joint (the quality-control certificate, QC)

Every section-to-section joint gets a small report card:

- How many microtubule tips were joined (out of how many near the cut)?
- Was the bend safe, or did we have to reject it?
- Did the coarse rotation look confident, or was it a near-tie we had to
  flag?

A joint is **accepted only if every check passes**. Otherwise it is flagged
with the reason, and the report page and the log tell you exactly which joints are
confident and which need a human look (see *What the run tells you* below). This is the most important design
choice of the whole tool: **it would rather flag uncertainty than silently
produce a wrong stack.**

**One subtlety worth knowing: connecting is judged separately from bending.**
Whether two sections are *joined* (their microtubule networks linked) depends on
whether the decided joins are clean — not on whether the local bend passed.
So if the stubs pair up well but the bend comes out too twisty to apply safely,
the sections are still joined and that spot simply keeps the coarse alignment
(no bend there). A rejected bend never blocks a good connection — and a clean
connection never forces a bad bend onto the volume.

**When only few tips join.** On most cuts more than 30% of the tips find a partner. Where
few microtubules really continue, a slice in the right place can stay below that. Between
10% and 30% the two sections are still joined when there are at least 12 joins and at least
a third of them are sure, with odds of nine to one or better. Only the sure ones are kept,
and the cut is marked "few ends joined": look at it. Below 10% the sections are not joined.
In every test with a slice in the wrong place, none came through this rule.

One last filter looks at joins between two near-vertical tips, whose direction in
the plane says little. Such a join is not used to link the microtubules when its
sideways step is larger than the cut's own joins make plausible. The limit is about
11 times the spread of the offsets that the join decision fitted on that cut (a step
that large has a 1-in-1,000 chance), and never less than 2 times the typical spacing
between tips, the fixed limit used before. So it can only allow longer steps than
the fixed limit did; on the four test stacks it changed no join.

A natural cross-check falls out of the design for free: if the coarse
rotation were wrong, the microtubule stubs would not pair up in the fine
stage — so a **low match fraction is itself a warning** that the coarse move
needs a human look. (This warning reads step 1's very first pairing, before
any bending could hide a wrong rotation.)

---

## Cleaning the traced lines — before and after the joins

Traced microtubules are not perfect. A review of every microtubule end near a
cut in two stacks turned up lines traced twice, tiny fragments, a short line
lying on top of a longer one, microtubules broken inside one section,
microtubules that skip a section because nothing was traced there, and small
jerks along the lines. So when every section has a graph, the stitch cleans the
lines in two places, in the same run. It is on by default;
`--no-refine-tracks` turns it off.

**Before the joins, in each section:**

- a piece traced twice (the same points) keeps one copy;
- a piece shorter than 100 Å is dropped;
- a piece lying along a longer piece of the same section is dropped (the
  shorter one is the tracing error);
- small jerks are smoothed (see below);
- two pieces that face each other across a small gap (at most 800 Å apart,
  pointing at each other within 30°, at most 250 Å to the side) become one
  piece. Only ends deep inside the section take part, more than 1000 Å from
  both faces: an end near a face may still be needed for a join across the
  cut.

```
   a break inside a section                   joined
   ━━━━━━━━━●       ●━━━━━━━━━      →     ━━━━━━━━━●───────●━━━━━━━━━
             gap ≤ 800 Å                            straight step
```

**After the joins, on the stitched lines:**

- breaks still open, now also near a face, are joined by the same rule;
- a line that ends at the top of section k and one that starts at the bottom
  of section k+2, with nothing of either in section k+1, are joined across the
  missing section when they line up (at most 5000 Å apart, within 40°, at most
  600 Å to the side), when both cuts around section k+1 were trusted, and when
  nothing traced in section k+1 comes within 300 Å of the gap (then the
  section is not missing; the joins at its cuts were);
- a line shorter than 250 Å is dropped when another line comes within 150 Å
  of it (it is then most often a tracing error beside a real microtubule); a
  short line on its own stays, as the stub of a microtubule;
- a line lying along a longer line is dropped;
- jerks near each joint are smoothed;
- last, with the stitched volume written in the same run, each join across a
  missing section is checked against the image (see below).

```
   section k+2      ┃                         ┃
                    ●                         ●
   section k+1      (nothing traced)    →     │   straight step
                    ●                         ●
   section k        ┃                         ┃
```

**Following the microtubule through a missing section.** A join across a
missing section starts as a straight step, but the microtubule seldom runs
exactly along it. The tool first learns what a microtubule looks like in this
stack: it averages cross-sections of the traced lines, which gives a ring
about 250 Å across with a dark wall. Then it cuts the volume across the step
every 100 Å and looks, within 100 Å of the step, for the place that looks most
like that ring. The path it keeps changes little from one cut to the next and
starts and ends on the traced ends. Where the ring shows clearly along the
path, the join is drawn along it, one new point per cut; where it does not,
the step stays straight and the join is marked for review.

```
   section k+2      ┃                         ┃
                    ●                         ●
   section k+1      (not traced, but    →      ╲  drawn through the image,
                     visible in the image)     │  one point every 100 Å
                    ●                         ●
   section k        ┃                         ┃
```

This needs the volume at full resolution (`--downscale 1`); otherwise the
joins stay straight. The check finds a missing microtubule, not a wrong
partner: lines through plain background seldom pass it, but a join to the
wrong microtubule nearby can pass.

**Smoothing jerks, gently.** Over all the lines of a stack, the tool measures
how far each point lies from a smoothed copy of its own line. Most points lie
very close. A jerk is a point that lies much further out than is usual for
this stack; the limit is set from the stack itself, and is at least 30 Å. Only
the stretch around a jerk is pulled back towards the smooth line, by at most
70% and never more than 125 Å. The last 200 Å at each end of a line, where the
joins start, never move, and no point is added or removed.

**Every change can be checked.** In Amira the stitched graph marks every
smoothed point (`Smoothed`), the two points of every new join (`RefineJoin`: 1
inside a section, 2 across a missing section, 3 across a missing section where
no microtubule showed in the image), every point drawn through a missing
section (`RefineJoin` 4, `PieceId` −1) and the original traced piece of every
point (`PieceId`). The dropped lines go to a graph of their own,
`stitched_spatialGraph_removed.am`, each with the reason it was dropped
(`RemovedReason`). `stitch_record.json` lists every change by the original
piece and end, and the log counts them. (With IMOD models the dropped lines are
listed in the record and the log only.)

---

## How well it works

On a hand-curated stitch of five serial sections, made with the earlier Amira
Serial Section Aligner and checked by an expert (1,226 joins, after a review of
43 disputed cases), version 1.18.1 finds **98%** of the curated joins (1,199),
and about nine in ten of the joins it makes are curated ones. One curated
stack is still a small test: the numbers say the method works on this kind of
data, not that every stack will look the same.

---

## What if some sections have no microtubules?

Almost nothing changes — because the coarse stage was image-driven all along.
(And with microtubule graphs but no volumes, the tool solves the poses from the
microtubules alone and then decides the joins the same way.)
On a stack with no microtubule graphs, we run the same coarse step (rotation,
shift, stretch, all from the image) and then skip straight to the
**image-feature** fill for the local bend. The microtubules, when present, are
a bonus that makes the *fine* step sharper; they are not required to get
a result.

The one honest caveat: on a very round, featureless slice the image has little
to lock onto, so the rotation can be uncertain — and there the tool flags the
interface rather than guess. Microtubules, when you have them, are the best
cure for exactly that case.

---

## Tuning the export — two knobs that change wall time

The stitching math is the same regardless of settings, but the final step
(warping every input voxel into the output canvas) can be sped up by an
order of magnitude on a real-size dataset. Two knobs, each safe to leave
at its default:

### 1. Coarse warp grid — `warp_coarse_px`

The local bend is **smooth by construction** — neighbouring pixels get almost
the same nudge. So instead of asking "where does *each output pixel* come
from?" once per pixel (slow), we ask it on a coarse grid and fill in the gaps
by linear interpolation:

```
   FULL evaluation                COARSE + interpolate
   (one ? per pixel)              (one ? per 8 px, then interp.)

   ? ? ? ? ? ? ? ?                ?               ?
   ? ? ? ? ? ? ? ?
   ? ? ? ? ? ? ? ?                ?               ?
   ? ? ? ? ? ? ? ?                (4 questions, not 64)
```

Default is 8 px — the error you get back is sub-pixel, invisible at typical EM
contrast. Set `warp_coarse_px=0` for the full per-pixel evaluation.

The same grid also answers the question the right way round. The bend moves a
microtubule point `x` to `x + D(x)`, but to fill an output pixel `y` the volume
needs the point that *lands* on `y`. The export solves that exactly at
every grid point and every slice (a few rounds of "step back by the bend at the
point you would come from"), instead of the shortcut `y − D(y)`, which
puts the image up to ~10 px away from its microtubule where the bend changes fast
(FemalePN); the exact answer keeps them within half a pixel.

### 2. Auto GPU chunk size — `gpu_chunk`

On the GPU the warp runs a few Z-slices at a time so the device never holds
the whole multi-GB volume at once. Default `None` asks the card how much
memory is free and picks a chunk that uses about half of it — so a 24 GB card
gets a bigger chunk than an 8 GB card, automatically. (Apple's MPS cannot
report free memory, so it uses a small, safe chunk.) Pass an integer to
override.

### Writing — no knob

On a large stack most of the export's time is the disk: the stitched Monopoles
volume is 16.6 GB. Each warped chunk goes straight into the output file, written
by a second thread while the next chunk is warped, so the volume is written once
and the disk and the warp work at the same time. The file is called `stitched_volume.am.partial` until it is complete, so
a run that stops half way never leaves a file that looks finished.

---

## Running the cuts side by side — `workers`

Each cut between two sections is worked out on its own: its microtubule ends, the
coarse move between its two sections and the settings are all it needs. So the
stitcher hands the cuts out to several worker processes at once — the microtubule
bend, the join decision, the second look at weak cuts and the image fill — and
collects the answers in cut order. By default it uses the number of processor cores
minus two (`--workers` sets it; `--workers 1` does everything in one process). The
answer does not depend on the number of workers (on a Mac to the last bit; on Linux and
Windows the last digits of a few numbers can differ).

If you call the stitcher from your own Python script, put the call under
`if __name__ == "__main__":`. Each worker process starts by running the top of your
script; without that line every worker would start a stitch of its own, and the run
stops with an error that tells you so.

---

## What the run tells you — the report page and the log

Every run leaves two files next to its outputs.

**`stitch_report.html`** is a page to open in a browser. It starts with the answer to "can I use
this?": how many cuts were joined, and a short list of what to check, such as a cut that was not
joined, a rotation the images were unsure of, or a join across a missing section that the image
could not confirm. Beside it a bar for each section shows its microtubules: joined to the next
section, joined across a skipped section, not joined, or removed by the clean-up. Below come the
cuts, then the **seams**: the top of one section and the bottom of the next, as they look in the
stitched volume, with the joined ends, the free ends and the bend drawn on them, so a misaligned
cut is seen at a glance. Then the graph, the files written, the time of each step, and the
resources the run used: memory, processor, graphics card and disk, with a chart over the run.
The page is rebuilt as each step starts and ends, so you can open it while a long run is still
going and see which step it is in.

**`stitch_log.txt`** is the full record, written line by line as the run goes, each line with the
time since the start. It begins with every setting, so a run can be repeated exactly, and the
machine and software it ran on. Warnings start with `!`; they also show in the terminal's yellow
box and on the page.

If a run fails or is stopped (Ctrl-C, or a cluster's time limit), both files are still written
and say in which step it stopped and why. Keeping the report costs about a second per run and
changes nothing in the outputs.

---

## Sharing a case — `--share`, and rerunning it here

Every improvement to the stitcher so far came from running it again on a stack and comparing the
result with a truth. A user's log shows *where* a run went wrong, not *why*, and it cannot be
rerun; and nobody can send 7–13 GB of volumes for each case. But a stitch reads little of its
volumes: the image steps read the faces of each cut at half or quarter resolution, the joins depend
on the graphs, and judging a join needs only the image near each end. `pandorica stitch --share`
keeps that, in one ZIP file, the **case bundle**, which reruns here without the volumes.

**Asking first.** Before anything else the terminal shows the data-sharing terms and asks for
`y`/`yes` or `n`/`no`; no means a normal run. With no terminal to answer in (a cluster job, a
pipeline, a job started in the background) nothing is asked and the run goes on without sharing,
so it never waits for an answer that cannot come. The upload form's address and the contact
address in the terms are `UPLOAD_FORM_URL` and `CONTACT` in `pandorica/share/terms.py`; a build
with either left empty says `--share` is not available and the run goes on without it.

**Keeping what the run reads.** Once the output folder exists, the run opens the bundle as
`<name>.zip.partial`, copies each graph byte for byte and only the header bytes of each volume, and
installs a *recorder* behind `open_volume_file`, the one function every step uses to open a
section volume. From then on each section volume it returns is wrapped: it reads exactly what
the plain reader reads and tells the recorder which planes it read. Outside the export the
recorder stores each plane once, as read, at the resolution it was read (`read_d2`, `read_d4`):
that is all the image pose and the image fill need to run again exactly.

**Cutting pieces from the export's own reads.** To write the stitched volume the export reads every
slice of every section once, in order. Just before it writes, it gives the bundle the stitched
graph and where it placed each section (the export geometry), and a *planner* chooses
full-resolution boxes in the sections:

1. around every microtubule end: from the end to the nearer face plus 10 slices, ±500 Å across;
2. around every unconnected end within 1,000 Å of a seam: the seam inspector's crop (±1,000 Å
   across, ±1,500 Å in depth), mapped back into each section it covers;
3. around the blocks the density step will read (the clean-up's image check of joins across a
   missing section), mapped back the same way.

While the export reads, two *taps* see each slice go by: one averages blocks of 4 × 4 × 4 voxels
into a quarter-resolution copy of the section, the other copies the parts of the planned boxes,
writing each piece once its last slice has passed, so memory holds only the pieces in progress.
The density step's blocks of the stitched volume are kept as it reads them. The bundle needs no
reads of its own. Each of these hooks is guarded like the seam pictures: an error in one
turns sharing off with one warning and deletes the partial file, and the run goes on.

**A size limit.** The upload form takes at most 10 GB a file, so a bundle has a budget of 8 GB.
The planner knows every piece's size before the export starts. Over budget, it drops pieces in this
order until the bundle fits: the boxes around every end, section by section from the most crowded;
then the boxes around the seam ends, cut by cut from the last; then the boxes around the density
blocks; then the quarter copy. Each drop is a note in the bundle and a warning in the log. The same
drops apply when the output drive has less free space than the volume still to be written, the
bundle and 1 GB to spare. The planes the image steps read, the density blocks, the geometry, the
inputs and the run's own files are never dropped: without them the bundle cannot be rerun. On the
largest test stack (Monopoles) the bundle came to 7.7 GB at the budget: the boxes around every end
were left out for all sections, and the seam-end boxes of one cut.

**The end of the run.** After the outputs and the report page are written, the log gets a
`--- Case bundle ---` block (the file, its size, the size of each kind of piece, the notes, the
seconds it cost) and is closed. Then the run's own files (log, record, report page, graphs, with
the home folder written as `~`) are copied in, the bundle's description (`manifest.json`) is
written, and the file is renamed from `.partial` to `.zip`. The done panel names it and opens the
upload form in the browser on a desktop, or prints its address. pandorica sends nothing. A run that
fails, or is stopped with Ctrl-C, still finishes its bundle from what it kept, marked `failed` or
`stopped`; a run stopped by the system (SIGTERM, usually a time limit) deletes it, as there is no
time to write it. The stitched volume, the graphs and the record are the same bytes with or without
`--share` (EXP-021); keeping the bundle made the run 14 % longer on FemalePN (36 s) and 27 %
longer on Monopoles (178 s).

**Rerunning a bundle.** `pandorica replay BUNDLE OUTPUT` writes the bundle's graphs and volume
headers to a folder and runs the stitch there with the bundle's own settings. While it runs,
`open_volume_file` answers each volume header with a stand-in volume that serves the planes from
the bundle's stored reads and the boxes from its full-resolution pieces. Asked for anything the
bundle does not hold, it stops with a message naming the section and the planes or the box: it
never fills in zeros. The export does everything it does when it writes the volume except write it,
and the density step reads its blocks from the bundle. Then the graphs and the record are compared
with the bundle's copies byte for byte, and for each cut the joins added and removed and the
largest change of the pose are listed in `replay_check.txt`. On the four test stacks every bundle
replays to the same bytes. `pandorica bench` does this for a folder of bundles, scores each against
a truth file when one lies beside it, and so shows which joins a change to the stitcher won or lost
on real cases. `pandorica truth` makes such a truth file from the marks a reviewer sets on a bundle
in the seam inspector (a separate tool).

**Boxes of the stitched volume, without it.** A bundle cannot hold the stitched volume, but it holds
what makes it: the full-resolution pieces and the geometry. The stitched-box builder
(`pandorica/share/stitched.py`) renders any box of the stitched volume from them with the export's
own per-slice code: the same points, the same inverse warp, found slice by slice from the
section's first slice, and the same rounding. A box for the seam inspector takes about 0.5–0.7 s
on the curated stack. On Monopoles the first box in a section takes about 5 s, almost all of it
finding the inverse warp of each slice up to the box; the builder keeps those warps (up to
256 MiB a section), so the next boxes near the same cut take under 1 s. A
replay uses the builder to rebuild a density block the bundle lacks, or every block when the replay
places the sections otherwise than the run that made the bundle (after a change to the stitcher);
the seam inspector uses it to show a bundle, black where the bundle holds nothing.

**Limits.**

- *Exact only on the same kind of machine.* A replay and the builder are exact on the machine and
  linear-algebra library that made the bundle (measured on macOS with Accelerate: 0 of 8.76
  million voxels differ from a volume written on the processor). With OpenBLAS (Linux, Windows)
  fits can round differently in the last digits, so poses may differ slightly and, rarely, a join;
  the replay's check names the bundle's machine when it is not this one. A volume written on the
  graphics card differs from the builder's boxes by at most one grey level, because the card
  truncates where the processor rounds; the stored density blocks keep a replay exact anyway.
- *Downscale.* With `--downscale` other than 1 the export reads reduced slices: the full-resolution
  boxes are left out with a note, and the quarter copy is kept only when the factor divides 4.
- *What is never kept.* The faces are not kept whole at full resolution (1.3–3.4 GB more on our
  stacks), so a microtubule traced on neither side of a cut stays out of reach. A replay writes no
  stitched volume. On a dense stack the budget drops boxes, as above.

---

## Summary in one paragraph

A cut section is distorted two ways: a **global squish** from the knife (the
same everywhere) and an **uneven local pucker** from beam baking (different in
every spot). So the stitcher works in two stages. The **coarse** stage reads
one whole-slice move — rotation, shift, and an independent x/y **stretch** —
straight from the **image** (brute-force angle search, hard for symmetry to
fool; ABSTAIN when even that is unsure), and applies that same move to the
microtubules. The **fine** stage then bends locally to undo the pucker:
**microtubule cut-ends** pin the bend wherever fibres exist (paired with
direction-aware Hungarian matching), **image features** pin the empty corners,
and the whole bend is guarded so it can never fold or swirl. Which tips are
**joined** into one microtubule is decided separately, in the aligned frame: a
model learned on each cut asks of every candidate pair whether "same fibre" is
more likely than "unrelated tip nearby", so tips that really end at the cut stay
unjoined, and a guard undoes joins that cross a parallel neighbour. Before and
after the joins, the traced lines are cleaned of copies, fragments, overlaps,
breaks and jerks, and every change is marked for review. Every joint gets
a confidence report card, and joints the tool is not sure about are flagged —
never silently stitched; a report page lists them, with the seams as the stitched volume shows
them. When no microtubules are present, the same coarse
step runs and the fine bend relies on image features alone. With `--share`, a run also saves a
case bundle from which it can be rerun here, exactly, without the volumes.

---

## Glossary

- **Section** — one physical slice of the sample, imaged as its own small
  3D tomogram.
- **Tomogram** — the 3D image of one section, reconstructed from many 2D
  views in the microscope.
- **Coarse stage** — the first, whole-slice alignment (rotation + shift +
  stretch), read from the image and applied to image and microtubules alike.
- **Fine stage** — the second, local bend that undoes the uneven baking
  pucker, driven by microtubules and image features.
- **Knife compression** — the global, one-direction squish the diamond knife
  puts on every slice as it cuts. Undone by the coarse stretch.
- **Baking** — the electron beam shrinking the plastic to stabilise it;
  uneven, so it puckers the slice. Undone by the fine bend.
- **Anisotropic stretch** — a stretch that differs along x and y (not a single
  uniform zoom). The coarse stage measures both, so the knife squish is
  captured correctly.
- **Microtubule (MT)** — a long, narrow tube-shaped fibre in the cell.
  Crosses section cuts, leaving stubs on both sides.
- **Stub / endpoint / tip** — where a microtubule meets the cut face of a
  section: the end of its traced line nearer the face, within 100 nm of it.
  The fine-alignment signal lives here.
- **Search matcher** — step 1 of the fine stage: the pairing: as many pairs as the gates allow, to
  find the bend.
- **Join decision** — step 2 of the fine stage: a two-way model (same microtubule vs unrelated
  tip nearby), learned on each cut, that decides which tips are joined; a tip
  may stay unpaired.
- **Crossing guard** — the check after the join decision that swaps back, or
  refuses, a join whose line makes an X with a parallel neighbour at the cut.
- **Track clean-up** — the clean-up of the traced lines before and after the
  joins (`--refine-tracks`, on by default): copies, tiny pieces, overlaps,
  breaks and jerks.
- **Tracing break** — one microtubule traced as two pieces inside a section,
  with a small gap between them.
- **Interface** — the cut between two neighbouring sections. There are
  (n − 1) interfaces in a stack of n sections.
- **ρ (rho)** — the typical spacing between microtubules in a section. Used as
  a ruler so the same code works at any voxel size without retuning.
- **Hungarian matching** — a classical algorithm that finds the best
  one-to-one pairing between two sets, minimizing total cost.
- **TPS warp** — Thin-Plate Spline. A smoothly bending transform that honours
  a set of landmark pairs while staying as flat as possible.
- **Image-fill** — matching the image content directly in microtubule-free
  regions (e.g. corners) so they are pinned into the same fine bend.
- **Diffeomorphism** — a warp that does not fold or tear. The two safety
  checks (no inversion, no swirl) together guarantee it.
- **ABSTAIN** — the tool's policy of flagging an interface as "I don't know"
  rather than guessing, when no check is confident enough.
- **QC certificate** — QC stands for quality control: the per-interface report card that summarises every
  check; used to accept or flag each joint.
- **Case bundle** — the ZIP file a run saves with `--share`: the graphs, the image pieces the run
  read and boxes around the microtubule ends, from which the run can be repeated without the
  volumes (`pandorica replay`).
- **Amira, MRC, TIFF** — three file formats for 3D images. Amira (`.am`) is the format of the
  Amira program; MRC (`.mrc`, `.rec`) is the common format of electron microscopy, written by
  IMOD and most reconstruction software; a TIFF stack stores one 2D image per page.
- **IMOD model** — the file (`.mod`) in which IMOD's viewer, 3dmod, stores traced lines and
  points. Its coordinates are in pixels of the image it was traced on.
