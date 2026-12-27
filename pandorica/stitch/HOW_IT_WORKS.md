<p align="center">
  <img alt="pandorica.stitch" src="../../resources/assets/pandorica-tile-512.png" width="96">
</p>

# How the stitcher works — a plain-language tour

A short walkthrough you can hand to a colleague, student, or reviewer who is
not a specialist. No math required. The dense reference (algorithms, file
paths, citations) lives in [`README.md`](README.md) next door.

In a hurry? Read [the summary](#summary-in-one-paragraph), then
[Reading the result](#reading-the-result).

The worked examples use an **artificial cut**: 200 microtubules that cross it, 60 more ends on each
side that lead nowhere, a section that is turned, stretched and bent, and 200 Å missing in between.
It comes from the program's own test code, so the right answer is known. No picture and no number
here describes anybody's sample.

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
reverse it, and paste them all into one consistent volume. Many samples contain
**microtubules** (MTs for short): long, thin tubes that run from one section into the
next. The second job is to say which microtubule on one side of a cut goes on as which
one on the other side.

---

## Three things happened to every section

Each one needs its own fix, so it helps to keep them apart.

**1. A global squish — from the knife.** As the diamond knife shaves off each
slice, it squashes the slice in the direction it is cutting — like a rolling
pin pushing dough: a little shorter along the roll, a little wider across.
Every part of the slice gets the *same* squash. So one **stretch** for the whole
slice undoes it. The stretch can differ along x and y.

**2. A local, uneven shrink — from baking.** Before we image it, we "bake" the
slice under the electron beam so it stops moving. The beam shrinks the plastic,
but **not** evenly: dense regions pull in more, sparse regions less. The slice ends
up puckered, like a sheet of shrink-wrap heated unevenly. This is **different in
every spot**, so it needs a gentle local bend.

```
     GLOBAL squish (knife)              LOCAL uneven shrink (baking)
     same everywhere                    different in every spot

     ┌──────────────┐                   ┌──────────────┐
     │  ↘        ↙  │                   │   →   ←   ↗  │
     │      ↓↓      │   one stretch     │  ↖    ·    ↘ │   a different
     │      ↓↓      │   for the whole   │     ↗   ←    │   nudge at
     │  ↗        ↖  │   slice           │  ↙    →   ↖  │   each point
     └──────────────┘                   └──────────────┘
        → PLACE the section                → BEND it
```

**3. A missing layer — at every cut.** The knife and the beam take some material away, and
nobody can trace a microtubule right up to the very edge of a section. So a thin layer
between two sections is in no file. The next part shows why this small thing matters so much.

---

## The missing height at the seam

Take a microtubule that runs at a slant. In the sample it is one straight line. In the
files a layer is missing in the middle. When the two sections are put face to face, the two
ends of that one microtubule no longer meet:

```
        THE SAMPLE                         THE TWO SECTIONS, FACE TO FACE

              ╱                                      ╱
             ╱   upper section                      ╱   upper section
            ●                                      ●
   ········╱········                       ────────────────────
          ╱   missing height                   ●
   ······╱··········                          ╱    lower section
        ●                                    ╱
       ╱     lower section                     ↑   ↑
      ╱                                      a step to the side
```

The step is easy to work out: it is the **missing height times the slant** of the
microtubule. An upright microtubule makes no step. One that leans left steps to the left, one that
leans right steps to the right:

```
        leans left           upright           leans right
            ╲                   │                   ╱
             ●                  ●                  ●
   ───────────────────────  face to face  ───────────────────────
               ●                ●                ●
                ╲               │               ╱
        step to the left     no step      step to the right
```

An example: a microtubule that leans by 60° travels 1.7 Å sideways for every Å of height. With 200 Å
missing (20 nm), its two ends lie 350 Å apart, more than the microtubule is wide (250 Å).

This is what makes it treacherous. The step looks like a sideways shift of the section, or like
a local bend, but it is neither. If the tool took it for a shift, it would slide the whole
section away from its true place. If it took it for a bend, it would pull right partners apart and
wrong ones together.

So the tool takes the step out **before** it compares anything. It carries every end along
its own microtubule to the middle of the missing layer, and asks there which ends meet. How high
the missing layer is, it works out for each cut: from nothing at all to a few tens of nanometres. In
the artificial cut 200 Å are missing, and it finds 193 Å.

What the three corrections do to the two ends of a right pair in the artificial cut:

| After | The two ends lie apart by (middle value) |
|---|---|
| placing the section | 358 Å |
| adding the missing height | 161 Å |
| bending | 59 Å |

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
are in place, so sections of different sizes all fit in whole. The files are listed under
[Reading the result](#reading-the-result).

What the tool checks, and puts right where it can, before it starts:

- **The size of a pixel**, in ångström (Å; 10 Å are 1 nm). Amira and most MRC files record it; a
  TIFF stack does not, so you tell the tool with `--pixel-size`. If a file and you disagree by more
  than 1%, it stops and asks. If you know a file's value is wrong, `--force-pixel-size` replaces it
  in every file (the traced lines of an Amira graph are already in ångström and are left as they
  are).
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
    A[Stack of sections<br/>image volumes: Amira, MRC or TIFF<br/>+ microtubule graphs: Amira or IMOD] --> M{A graph for<br/>every section?}
    M -->|yes| R[Clean the traced microtubules<br/>copies, tiny pieces, overlaps,<br/>jerks, breaks inside a section]
    R --> P[1 · PLACE each section on the one below:<br/>rotation, shift and stretch<br/>from the microtubule ends and the images]
    P -->|enough evidence| J[2 · JOIN<br/>which microtubules go on across the cut?<br/>SURE joins and POSSIBLE joins]
    P -->|too little evidence| N[NOT PLACED<br/>no joins, no bend, and a clear warning]
    J --> B[3 · BEND<br/>undo the uneven shrink,<br/>from the sure joins alone]
    B --> F[4 · FILL<br/>where there are no microtubules,<br/>image features guide the bend]
    M -->|no| I[Rotation, shift and stretch<br/>from the images alone]
    I --> F
    F --> E[Stitched volume<br/>+ microtubules joined across the cuts,<br/>cleaned once more at the seams,<br/>+ a report that says what to check]
    N --> E
```

Two ideas run through all of it:

- **What is certain does the work; what is doubtful only gets a label.** Only joins the tool is sure
  about are drawn, and no other join moves or bends a section. Every other likely join is written
  down for you to judge, and changes nothing.
- **"I don't know" is an answer.** Where neither the microtubules nor the images show where a
  section lies, the tool says so. It does not make up a place that looks right.

The next parts follow one cut, the one between a lower section and the section above it.

---

## Step 1 — Place: where does the section lie?

The tool compares the **top face of the lower section** with the **bottom face of the upper
section**. It has two witnesses:

- the **ends of the microtubules** near the two faces: where they are and which way they point;
- the **images** of the two faces.

```
   section N+1   ──────────────────
                       ▲  ▲  ▲     ← microtubule ends at the bottom face
                       │  │  │
                  ─ ─ ─│─ ─│─ ─│─ ─    ← (the cut)
                       │  │  │
                       ▼  ▼  ▼     ← microtubule ends at the top face
   section N     ──────────────────
```

**Finding the real end.** Each microtubule is traced as a line of points. Its end (its **tip**) at a
face is the end of that line nearer the face, found by walking along the line. Taking the point
nearest the face would fail for a wavy microtubule: a bump in the middle can sit closer to the face
than either end. The direction is read from the stretch of line just behind the tip. The last 15 nm
are skipped, because a hand-traced line often bends at the very end:

```
       ════════════ cut face ════════════
              ·                 ╮  ← bent last bit: skipped
       bump → ●  ← NOT the end   │
             ╱ ╲                 │  ← direction read here
            ╱   ╲___● real tip   │
```

A tip counts when it lies **within 100 nm of the face**. A deeper one belongs to a microtubule that
ended inside the section.

**Suggestions.** The tool turns the upper section through the full circle. At each angle it counts
how many pairs of ends that point the same way would meet, for the best shift. The three best turns
are kept. It does the same with the two images and keeps the best. No angle is left out, so a
section that was mounted turned by 90° or 180° is found the same way.

**Improving a suggestion.** Every pair of ends that lie near each other pulls the section a little:
near pairs strongly, far pairs weakly. The reach is then made smaller, step by step, until only the
closest pairs still pull. This is done once with rotation and shift, and once with a stretch along x
and y as well. The images may then move the section to where they agree best.

**The missing height is part of the search.** Each suggestion is tried with four heights missing at
the seam: 0, 15, 30 and 45 nm. This matters where all microtubules lean the same way. There the ends
alone cannot tell a missing layer from a shift of the whole section. The images can.

**The verdict.** Both witnesses give a score:

- *the ends*: how strongly the sure pairs of ends speak for "one microtubule" at this place. Pairs
  with a rival as good do not count: in a dense bundle every end finds some partner anywhere;
- *the images*: how much better the two faces agree here than at 30 wrong places of the same two
  faces.

Each score has a limit: 61 for the ends and 22 for the images. To find them, we showed the tool faces
that cannot match, for example because one of the two was mirrored: each limit is twice the highest
score any of them reached. The section is **placed** when the two shares together reach 1:

```
   ends / 61  +  images / 22  ≥  1
```

The artificial cut, with less and less to go on (here its images are poor on purpose):

| What the tool gets | Ends | Images | Together | |
|---|---|---|---|---|
| all ends and the images | 20.5 | 0.7 | 21.2 | placed |
| 12 microtubules, no images | 1.2 | – | 1.2 | placed |
| 8 microtubules, no images | 0.6 | – | 0.6 | not placed |
| the images, no ends | – | 0.6 | 0.6 | not placed |
| 8 microtubules and the images | 0.6 | 0.7 | 1.3 | placed |
| all ends and images, upper section mirrored | 0 | 0.2 | 0.2 | not placed |

Eight microtubules alone are not enough, and neither are these images. Together they are.

```
   ends say yes  +  images say yes   →   placed
   ends say yes  +  no images        →   placed, when there are enough ends
   few ends      +  images say yes   →   placed
   both say "perhaps"                →   placed, when it adds up
   few ends      +  images unclear   →   NOT PLACED: "I don't know"
```

**What "not placed" means.** The section keeps the best rotation and shift that was found, but that
is a guess. No microtubule is joined across the cut, nothing is bent there, and the terminal, the
log, the report page and the record all say so. Every section above it sits on that guess too. What
you can do is written under [What to do with a cut that is
marked](#what-to-do-with-a-cut-that-is-marked).

---

## Step 2 — Join: which microtubules go on?

Many ends near a cut are *real ends*: the microtubule stops there. So the tool must not pair as many
ends as it can. For every pair of ends that lie close enough (within 250 nm) and point roughly the
same way (within 60°), it asks one question:

> Is this more likely **one microtubule**, or **two that have nothing to do with each other**?

First the step at the seam is taken out, as described above. Then the answer weighs:

```mermaid
flowchart TB
    P[Two ends, one on each side,<br/>carried to the middle of the missing layer] --> O[How far apart are they?<br/>To the side counts more than<br/>along the microtubule]
    P --> N[Did the neighbours move<br/>the same way?]
    P --> A[How much does the<br/>direction change?]
    P --> Z[How deep below the face<br/>does each end lie?]
    P --> B[How crowded<br/>is the place?]
    O & N & A & Z & B --> L{One microtubule<br/>or two?}
    L -->|clearly one, and<br/>no rival partner| S[SURE join]
    L -->|probably one| Q[POSSIBLE join<br/>level 3, 2 or 1, with the reason]
    L -->|two| U[No join]
```

None of these is a fixed threshold made for one dataset. How far apart right partners lie, how much
they turn, and how often an end at a given depth goes on at all is **learned on every cut** from its
own ends: the tool starts with a rough guess, gives every pair a chance of being right, measures the
right pairs again with those chances, and repeats this 15 times.

**Evidence in points.** Every answer becomes points for or against "one microtubule", and the points
are added up. One point multiplies the odds by 2.7, so 3 points are 20 to 1. (A point is one unit of
the natural logarithm of the odds.) Below 0 the pair is not joined. Five pairs of the artificial cut:

| Pair | Apart, face to face | Apart, height added and bent | Turn | Distance and crowding | Direction | Depth | Sum |
|---|---|---|---|---|---|---|---|
| an ordinary pair | 230 Å | 72 Å | 3° | +3.7 | +2.2 | +1.2 | **7.1** |
| a strongly leaning one (68°) | 2,014 Å | 9 Å | 3° | +4.6 | +2.2 | −0.2 | **6.6** |
| near, but it turns | 91 Å | 106 Å | 17° | +1.8 | −0.6 | +1.2 | **2.3** |
| one with a rival | 160 Å | 153 Å | 5° | +0.4 | +1.7 | +1.2 | **3.4** |
| a real end and the best of its 9 candidates | 387 Å | 445 Å | 12° | −5.3 | +0.7 | +1.2 | **−3.3** |

(The parts are rounded.) The second and the third row show why the missing height matters: judged
face to face, the pair 2,014 Å apart would look hopeless and the one 91 Å apart perfect.

**One partner at most.** The tool does not pick the best pair, then the next best, and so on. It
picks the *set* of pairs with the largest sum. In this made-up example, taking the best pair first (A
with X) would leave B with nothing:

| Points | upper X | upper Y |
|---|---|---|
| lower A | 6.0 | **5.0** |
| lower B | **5.5** | below 0 |

A with Y and B with X give 5.0 + 5.5 = 10.5, more than 6.0. But each of the two has a rival that is as
good or better, so neither will be called sure.

**Sure and possible.** A pair can have many points and still be doubtful, if another partner has as
many. So what counts is not the sum but the **lead**: the points of the join, less those of the best
other explanation. That is another partner for one of the two ends, or no join at all (0 points).

```
   lead  =  points of this join  −  points of the best alternative

   an ordinary pair       7.1 − 0    =  7.1   sure
   near, but it turns     2.3 − 0    =  2.3   possible, level 3
   one with a rival       3.4 − 2.2  =  1.2   possible, level 2
```

The lead decides the group:

| Group | When | Drawn in the graph? | Shapes the stitch? |
|---|---|---|---|
| **Sure** | a lead of 3 or more: at least 20 to 1 ahead of every other explanation, by the tool's own reckoning | yes, as one microtubule | yes: the bend, and the last correction of the section's place |
| **Possible, level 3** | a lead of 2 to 3: ahead, but not by enough | as a labelled link | no |
| **Possible, level 2** | a lead of 1 to 2 | as a labelled link | no |
| **Possible, level 1** | a lead under 1: barely ahead | as a labelled link | no |

A level is a **rank, not a percentage**: level 3 is better than level 2, but level 3 does not mean
"90% right". Each possible join comes with its reason:

- *another partner is nearly as good*: two microtubules lie so close together that the tool cannot
  tell which one goes on;
- *hardly better than unrelated ends*: for this cut, the ends lie far apart or point too
  differently;
- *an end lies deep below its face* (more than 30 nm), added to either of these.

**Five rounds.** The question is asked five times. After each round, the missing height and the bend
(next step) are worked out again, from the **sure** joins of that round only. The next round then
asks in this better frame. A doubtful join never moves anything, so a wrong one cannot drag its
neighbours along. In the artificial cut the first round makes 194 sure and 6 possible joins, and
the second 196 and 4; after that nothing changes. All 200 are right.

---

## Step 3 — Bend: undo the uneven shrink

The sure joins act like survey markers. Each says "*this exact spot* moved here". A smooth field is
laid through them, like a thin sheet that gives way a little at every marker. Four things keep it
gentle:

- **Only sure joins** hold it.
- **It takes only bending.** The step from the missing height was taken out before, so it is never
  bent into the volume.
- **It does not follow every marker exactly.** A soft sheet passes through every marker, tracing errors
  included; a stiff one ignores real shrink. So the tool tries eight stiffnesses, leaves each join out
  in turn and looks how well the others predict it. The stiffness that predicts best is used. In the
  artificial cut the softest sheet meets every marker, but misses a left-out one by 81 Å. The one
  chosen misses it by 68 Å, the stiffest by 86 Å.
- **It calms down away from the markers.** Between and beyond the joins the field levels off, so it
  does not run away towards the corners.

Fewer than **8** sure joins are too few for a bend. Such a cut keeps its joins and its place, has no
bend, and is marked *few sure joins*.

**The plain part goes to the section, not to the bend.** Whatever the field has of a plain rotation,
shift or stretch is given to the section's place. The reason lies in how a bend is applied: it is
shared between the two sections, half each, and fades out through their thickness. A plain shift
shared like that would make both sections lean over, like a pushed deck of cards.

```
   a shift, given to the section          the same shift, shared as a bend

      ┌────────┐                              ╱────────╱
      │        │   moved, still upright      ╱        ╱    leaning
      └────────┘                            ╱────────╱
```

---

## Step 4 — Fill: where there are no microtubules

Microtubules do not cover the whole slice. The corners are often empty, and there features like
mitochondria or dark vesicles can *jump* between sections. So in the regions without microtubules
the tool matches the **images** directly and adds what they say to the bend:

```
        WHERE THE MICROTUBULES ARE          WHAT FILLS THE REST

       ┌───────────────────┐               ┌───────────────────┐
       │ .  .   corner   . │               │ ▣  ▣   image    ▣ │
       │   . ███████████ . │               │ ▣  ███████████  ▣ │  ▣ = image
       │ .   ███ MTs ███   │   +   ───►     │    ███ MTs ███    │      feature
       │   . ███████████ . │               │ ▣  ███████████  ▣ │      match
       │ .  .   corner   . │               │ ▣  ▣   (corners) ▣│
       └───────────────────┘               └───────────────────┘
       (MTs only hold the middle)          (the image holds the corners)
```

This **image fill** is a bend of its own. It is zero at the sure joins, so it does not disturb them.
Image matches can be wrong in ways a sure join is not, so this bend passes several checks:

- **It may not fold or swirl.** A bad set of matches can fold the image over itself or spin it into
  a whirlpool. Both are physically impossible: cells do not pass through themselves. The rules are
  checked on a grid over the whole face *and* between every two neighbouring matches. If a bend
  breaks a rule, it is made stiffer and fitted again; if nothing makes it safe, there is no fill at
  this cut.

```
   ✗ FOLD (forbidden)         ✗ WHIRLPOOL (forbidden)        ✓ SAFE BEND

     ░░░░░░░░░                  ░░░    ░░░                     ░░░░░░░░░
     ░░░░░░░░░                  ░░░ ↻↻ ░░░                     ░░░▒▒▒░░░
     ▼▼ FOLDS BACK ▲▲           ░░░    ░░░                     ░░░░░░░░░
```

- **A match must agree with its neighbours.** A patch of even texture, such as the inside of a
  nucleus, can seem to match a spot far away. So every match is compared with the matches around it,
  once the overall shift, turn and stretch of the face are taken out. One that points somewhere
  quite different is left out.
- **It must earn its place.** The fill is fitted on half of the matches and must make the other half
  of the face agree better. It must also do better than fills fitted to the same matches with their
  directions scrambled, which carry no information. A fill that does not pass is not used.
- **It is held at zero where it does harm.** A fill that helps the face as a whole can still spoil
  one part of it. Those places are found with the same half-fits, held at zero, and the fill is
  fitted once more.
- **It may not pull joins apart.** Both ends of every sure join are pinned. A fill that had to be
  made stiffer can still move a pin a little. Where it pulls a pair further apart than right joins
  are found apart in 19 cases out of 20, that pair is held exactly and the fill is fitted again.

The image patches are measured in ångström, not in pixels, so each covers the same piece of the cell
on every stack. If the whole field of view is smaller than one patch and the distance it may move,
there is nothing safe to match, and that cut gets no fill (the log says so). A section that was not
placed gets no fill either.

---

## Cleaning the traced lines — before and after the joins

Traced microtubules are not perfect. There are lines traced twice, tiny fragments, a short line
lying on top of a longer one, microtubules broken inside one section, microtubules that skip a
section because nothing was traced there, and small jerks along the lines. So when every section has
a graph, the stitch cleans the lines in two places, in the same run. It is on by default;
`--no-refine-tracks` turns it off.

**Before the joins, in each section:**

- a piece traced twice (the same points) keeps one copy. This helps the joins too: of two copies
  each is as good a partner as the other, so their joins could only be *possible*;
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

**After the joins, on the stitched lines** (an end that has a possible join is left alone here:
it is never joined to anything else):

- breaks still open, now also near a face, are joined by the same rule;
- a line that ends at the top of section k and one that starts at the bottom
  of section k+2, with nothing of either in section k+1, are joined across the
  missing section when they line up (at most 5000 Å apart, within 40°, at most
  600 Å to the side), when both cuts around section k+1 have at least 8 sure
  joins, and when nothing traced in section k+1 comes within 300 Å of the gap
  (then the section is not missing; the joins at its cuts were);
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

**Every change can be checked.** The graph marks every changed point, the dropped lines go to
a graph of their own, and `stitch_record.json` lists every change by the original piece and end
([Reading the result](#reading-the-result) has the names).

---

## Reading the result

### In the terminal

After the sections are placed, the terminal shows one line for each cut. An example with made-up
names and numbers:

```
  ✓ sec01 → sec02   joined · 212 sure, 31 possible
  ! sec02 → sec03   joined · 5 sure, 9 possible · few sure joins: look at this seam
  ✗ sec03 → sec04   not placed · its position is a guess: look at this seam
```

| Mark | Meaning |
|---|---|
| ✓ | **joined**: placed, with enough sure joins for a bend |
| ! | **few sure joins**: placed, but fewer than 8 sure joins (or none: "not joined"), so without a bend. Look at this seam |
| ✗ | **not placed**: neither the ends nor the images show where the section lies. Look at this seam |

There is no "percent joined". Many ends near a cut are real ends, so a low share says nothing bad. A
terminal that cannot print these marks shows `ok`, `!` and `x`. At the end of the run the *Result*
panel says how many cuts were joined and lists what to check.

### The files

| File | What it is |
|---|---|
| `stitched_volume.am` or `.mrc` | the stitched 3D image |
| `stitched_spatialGraph.am` or `stitched_model.mod` | the stitched microtubules, joined across the cuts by the sure joins; in the Amira graph also one short labelled segment for each possible join |
| `stitched_spatialGraph_removed.am` | the lines the clean-up took out, each with the reason (Amira graphs only) |
| `stitch_report.html` | the report page: open it in a browser |
| `stitch_record.json` | every join and every change, for scripts |
| `stitch_log.txt` | the full log |

The file of removed lines is written only when there is something to put in it.

### Seeing the joins in Amira

The stitched graph carries a label group and fields you can colour by:

- `Joins`, the label group: a possible join is labelled `Possible_level_3` (the best),
  `Possible_level_2` or `Possible_level_1`; a microtubule has no label;
- `PossibleJoin`: the **number** of a possible join, the same as in the report and the record; 0 for
  a microtubule. The joins are numbered 1, 2, 3 … through the whole stack;
- `SectionIdx`: the section each point came from (0 for the first);
- `AtJoint`: 1 at the two points of every joint, where a microtubule passes from one section to the
  next;
- `JointAngleDeg` and `JointOverallDeg`: how much the microtubule turns at a joint, close to it and
  over the whole pieces. 0° means straight on. The angle is taken in 3D between the direction before
  the cut and the direction after it. The sideways step at the seam is left out, because it comes
  from the missing height and is not a bend. `MaxJointAngleDeg` and `MaxJointOverallDeg` give the
  largest one of each microtubule;
- `ChainLength` and `NJoints`: how many sections a microtubule runs through, and how many joints it
  has;
- `PieceId`, `Smoothed`, `RefineJoin`, `BreakJoins`, `GapJoins`, `WeakGapJoins`: what the clean-up
  did. `RefineJoin` is 1 at a join inside a section, 2 across a missing section, 3 across a missing
  section where no microtubule showed in the image, and 4 at the points drawn through a missing
  section (`PieceId` −1).

To judge the possible joins:

1. Load `stitched_spatialGraph.am` with the stitched volume and colour its segments by the label
   group `Joins`. The microtubules are grey; the possible joins are yellow (level 3, the best),
   orange (2) and red (1).
2. Each short segment bridges the two ends the tool thinks may belong together. It is a segment of
   its own that meets the two microtubules at their end nodes. They themselves are not changed: each
   keeps its own length and number.
3. Look at the image around it. If you disagree, delete the segment. If you agree, keep it; to make
   one microtubule of the three segments, remove the two nodes between them.
4. To leave out a whole level, select it by its label and hide or delete it. Without any of the
   possible joins the graph holds the sure joins only.

If you count microtubules or measure their lengths in another program, leave out the segments whose
`PossibleJoin` is not 0.

With IMOD models the possible joins are listed in `stitch_record.json` only. There each one has its
number, its level, its reason, and the two pieces and ends it would join, by their
number in your own graphs.

### What to do with a cut that is marked

**✗ Not placed.** Do not trust how the part above this cut lies on the part below it. Each of the
two parts is fine in itself, but the upper one, as a whole, sits on a guess. What to try:

1. Check the stack: is a section missing here, out of order, or upside down? A flipped or mirrored
   section can never match.
2. Look at the two faces in the *Seams* part of the report. Do you recognise the same cell in both?
3. If you ran with graphs only, run again with the volumes: the images are the second witness.
4. Trace more microtubules near the two faces, if there are any, and run again.
5. If nothing helps, stitch the sections below and above the cut as two stacks, and treat them as
   two samples.

**! Few sure joins.** The section is placed, and the joins that are drawn are sure ones. But nothing
was bent here, so away from the middle the seam may not fit well. Look at the seam in the report. If
the two faces lie well on each other, all is fine: perhaps few microtubules cross here. If many do
cross, check the tracing near the faces. Lines that stop far below the face, or that were traced
twice, leave few sure joins. Then look at the possible joins.

**Possible joins.** They are normal on any cut with a dense bundle; you may leave them as they are.
Go through them, level 3 first, when a full count or the length of single microtubules matters to
you. If you count microtubules, say which joins you counted. With the sure joins alone some
microtubules are cut in two; with all possible joins some are joined wrongly. The truth lies
between.

And if the result looks wrong to you although nothing is marked, please share the case (`--share`,
below).

---

## What the tool cannot do

- **A handful of microtubules without images is not enough.** Even perfect pairs do not reach the
  limit when there are only a few of them. Such a cut is not placed. With volumes, the images
  can make up for it.
- **Microtubules traced twice have only possible joins.** The two copies are equal rivals. The
  clean-up removes copies before the joins (it is on by default), but copies that lie further apart
  can stay.
- **The missing layer is not put back.** The tool knows about how high it is, but it still stacks
  the sections face to face. So the stitched volume is a little too thin, and slanted microtubules
  make a small step at each cut.
- **Traced lines are cut at the edge of the volume.** What was traced beyond it is lost, though it
  could help the joins.
- **A possible join's level is a rank, not a chance.**
- **Two sure joins that cross are not looked for.** Two microtubules that run side by side could be
  joined the wrong way round. We looked for such pairs among the sure joins and found none: they are
  usually each other's rivals, and so only possible.
- **The bend from the sure joins has no guard against folding.** Its joins are certain and it is
  kept gentle, so none is expected. If it is too steep somewhere for the volume to follow the
  microtubules, the log warns.

---

## How well it works

The joins of two stacks have been checked one by one by a person.

| | Right joins found | Wrong ones |
|---|---|---|
| sure joins, many microtubules cross | 94% | none has a wrong partner |
| sure joins, few microtubules cross | 79% | none |
| sure and possible joins, many cross | 98% | under 1% have a wrong partner |
| sure and possible joins, few cross | 92% | 2% |

In the first stack 8% of the sure joins are at ends for which the checked truth names no partner.
Nobody knows whether these are right or wrong.

The levels rank the possible joins as they should. Of those a person judged, about 19 in 20 were
right at levels 3 and 2, and 4 in 5 at level 1.

The tool places 98% of the real cuts we tried, and 90% without images. Of the pairs of faces that do
not belong together it places none.

Sure does not mean never wrong. The 20 to 1 is the tool's own reckoning, not a measured error rate,
and among the difficult joins that a person judged a few wrong ones had been called sure. Two checked
stacks are also a small test: the numbers say that the method works, not that every stack will look
the same.

---

## What if some sections have no microtubules?

Then the images do it all. If even one section has no graph, the whole stack is stitched **from the
images alone**. (The other way round works too: with graphs but no volumes, the tool places the
sections by the microtubule ends alone.)

**Rotation.** We turn one image over every angle from 0° to 360° and, at each angle, count how many
small image patches find a confident partner on the other face. The right angle has the most
agreeing patches.

```
       angle = 0°     angle = 45°     angle = 90°    ...   angle = 130°
       ──────────     ──────────      ──────────           ──────────
        few patches    some patches    few patches          MOST patches
        agree          agree           agree                agree  ✓
```

Why try every angle? A common shortcut reads the rotation from the overall *shape* of the slice. But
many slices are round-ish or symmetric, and then the shortcut gives the wrong answer or none at all.

This also settles the **upside-down question**. A symmetric slice turned by 180° looks almost the
same, but the wrong turn leaves only a handful of patches agreeing, so it loses the count. When two
angles really tie, the tool compares the images one more way over a central disk, and checks the
answer against the traced **outline** of the slice. The cut is then marked for you to look at.

**Shift.** The same patches tell how far the slice slid sideways. If too few agree, the shift is set
to zero and the cut is marked, rather than using a noisy guess.

**Stretch.** Once the rotation is fixed, the stretch is measured, separately along x and y. An
impossible stretch is refused.

**Bend.** The image fill (step 4) then does the local bend over the whole face.

Without microtubules nothing confirms the images, so the run starts with a warning. On a very round,
featureless slice the rotation can be wrong. Traced microtubules are the best cure for exactly that
case.

---

## Tuning the export — two knobs that change wall time

The stitching itself is the same regardless of these settings. But the final step
(warping every input voxel into the output canvas) can be sped up a lot on a real-size
dataset. Two knobs, each safe to leave at its default:

### 1. Coarse warp grid — `--warp-coarse-px`

The local bend is **smooth** — neighbouring pixels get almost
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
contrast. Set `--warp-coarse-px 0` for the full per-pixel evaluation.

The same grid also answers the question the right way round. The bend moves a
microtubule point `x` to `x + D(x)`, but to fill an output pixel `y` the volume
needs the point that *lands* on `y`. The export solves that exactly at
every grid point and every slice (a few rounds of "step back by the bend at the
point you would come from"). The shortcut `y − D(y)` would put the image several
pixels away from its microtubule where the bend changes fast.

### 2. GPU chunk size — `--gpu-chunk`

On the graphics processor (GPU) the warp runs a few Z-slices at a time, so the device never holds
the whole multi-GB volume at once. By default the tool asks the card how much
memory is free and picks a chunk that uses about half of it — so a 24 GB card
gets a bigger chunk than an 8 GB card, automatically. (Apple's MPS cannot
report free memory, so it uses a small, safe chunk.) Pass a whole number to
override.

### Writing — no knob

On a large stack most of the export's time is the disk. Each warped chunk goes straight into the
output file, written by a second thread while the next chunk is warped, so the volume is written
once and the disk and the warp work at the same time. The file is called
`stitched_volume.am.partial` until it is complete, so a run that stops half way never leaves a file
that looks finished.

---

## Running the cuts side by side — `--workers`

Each cut between two sections is worked out on its own: its microtubule ends and the pictures of
its two faces are all it needs. So the stitcher hands the cuts out to several worker processes at
once — placing, joining and bending first, the image fill afterwards — and collects the answers in
cut order. By default it uses the number of processor cores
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
this?": how many cuts were joined, and a short list of what to check, such as a section that could
not be placed, a cut with few sure joins, or a join across a missing section that the image could
not confirm. Beside it a bar for each section shows its microtubules: joined to a neighbouring
section, joined across a skipped section, not joined, or removed by the clean-up; between the bars
stand the cuts with their sure and possible joins. Below come the cuts as a table, then the
**seams**: the top of one section and the bottom of the next, as they look in the stitched volume,
laid over each other. Where the two faces agree the picture turns yellow (you can choose other
colours). Lines with dots are the sure joins; dashed lines with diamonds are the possible ones, and
pointing at one shows its number and level. Circles are ends without any partner. Arrows show the
bend. So a misaligned cut is seen at a glance. Then come the graph, the files written, the time of
each step, and the resources the run used: memory, processor, graphics card and disk, with a chart
over the run. The page is rebuilt as each step starts and ends, so you can open it while a long run
is still going and see which step it is in.

**`stitch_log.txt`** is the full record, written line by line as the run goes, each line with the
time since the start. It begins with every setting, so a run can be repeated exactly, and the
machine and software it ran on. For each cut it says how the section was placed and with what score,
the missing height that was found, and how many joins of each level there are. Warnings start with
`!`; they also show in the terminal's yellow box and on the page.

If a run fails or is stopped (Ctrl-C, or a cluster's time limit), both files are still written
and say in which step it stopped and why. Keeping the report costs about a second per run and
changes nothing in the outputs.

---

## Sharing a case — `--share`, and rerunning it here

Every improvement to the stitcher so far came from running it again on a stack and comparing the
result with a truth. A user's log shows *where* a run went wrong, not *why*, and it cannot be rerun;
and nobody can send all the volumes of a stack for each case. But a stitch reads little of its
volumes: the image steps read the faces of each cut at reduced resolution, the joins depend on the
graphs and those faces, and judging a join needs only the image near each end. `pandorica stitch
--share` keeps that, in one ZIP file, the **case bundle**, which reruns here without the volumes.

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
that is all the image steps need to run again exactly.

**Cutting pieces from the export's own reads.** To write the stitched volume the export reads every
slice of every section once, in order. Just before it writes, it gives the bundle the stitched
graph and where it placed each section (the export geometry), and a *planner* chooses
full-resolution boxes in the sections:

1. around every microtubule end: from the end to the nearer face plus 10 slices, ±500 Å across;
2. around every end within 1,000 Å of a seam that has no join: a box around it (±1,000 Å
   across, ±1,500 Å in depth), mapped back into each section it covers;
3. the same around the ends of the possible joins;
4. around the blocks the density step will read (the clean-up's image check of joins across a
   missing section), mapped back the same way.

While the export reads, two *taps* see each slice go by: one averages blocks of 4 × 4 × 4 voxels
into a quarter-resolution copy of the section, the other copies the parts of the planned boxes,
writing each piece once its last slice has passed, so memory holds only the pieces in progress.
The density step's blocks of the stitched volume are kept as it reads them. The bundle needs no
reads of its own. Each of these hooks is guarded like the seam pictures: an error in one
turns sharing off with one warning and deletes the partial file, and the run goes on.

**Two size limits.** The full-resolution boxes together hold at most half of your volumes, as the
terms say. And the upload form takes at most 10 GB a file, so a bundle has a budget of 8 GB. The
planner knows every piece's size before the export starts. Over a limit, it drops pieces in this
order until the bundle fits: the boxes around every end, section by section from the most crowded;
then the boxes around the ends without a join, cut by cut from the last; then, the same way, those
around the ends of possible joins; then the boxes around the density blocks; then, for the budget
only, the quarter copy. Each drop is a note in the bundle and a warning in the log. The same drops
apply when the output drive has less free space than the volume still to be written, the bundle and
1 GB to spare. The planes the image steps read, the density blocks, the geometry, the inputs and the
run's own files are never dropped: without them the bundle cannot be rerun.

**The end of the run.** After the outputs and the report page are written, the log gets a
`--- Case bundle ---` block (the file, its size, the size of each kind of piece, the notes, the
seconds it cost) and is closed. Then the run's own files (log, record, report page, graphs, with
the home folder written as `~`) are copied in, the bundle's description (`manifest.json`) is
written, and the file is renamed from `.partial` to `.zip`. The done panel names it and opens the
upload form in the browser on a desktop, or prints its address. pandorica sends nothing. A run that
fails, or is stopped with Ctrl-C, still finishes its bundle from what it kept, marked `failed` or
`stopped`; a run stopped by the system (SIGTERM, usually a time limit) deletes it, as there is no
time to write it. The stitched volume, the graphs and the record are the same bytes with or without
`--share`. Keeping the bundle makes the run about a third longer.

**Rerunning a bundle.** `pandorica replay BUNDLE OUTPUT` writes the bundle's graphs and volume
headers to a folder and runs the stitch there with the bundle's own settings. While it runs,
`open_volume_file` answers each volume header with a stand-in volume that serves the planes from the
bundle's stored reads and the boxes from its full-resolution pieces. Asked for a plane or box the
bundle does not hold, it stops with a message naming the section and what is missing: it never fills
in zeros. Only the clean-up's image check goes on without a block it lacks: it leaves that join
unmeasured, and says so. The export does everything it does when it writes the volume except write
it, and the density step reads its blocks from the bundle. Then the graphs and the record are
compared with the bundle's copies byte for byte. For each cut, `replay_check.txt` says which joins
are still sure, now possible, gone or new, and how far the section moved.

A bundle made by an older version still replays. Settings that no longer exist are ignored, with a
note, and its one group of joins is looked up in both of today's groups. `pandorica bench` does this
for a folder of bundles, scores each against a truth file when one lies beside it, and so shows
which joins a change to the stitcher won or lost on real cases.

**Boxes of the stitched volume, without it.** A bundle cannot hold the stitched volume, but it holds
what makes it: the full-resolution pieces and the geometry. The stitched-box builder
(`pandorica/share/stitched.py`) renders any box of the stitched volume from them with the export's
own per-slice code: the same points, the same inverse warp, found slice by slice from the section's
first slice, and the same rounding. A box around an end takes under a second. On a very large
section the first box takes a few seconds, almost all of it finding the inverse warp of each slice
up to the box; the builder keeps those warps (up to 256 MiB a section), so the next boxes near the
same cut take under 1 s. A replay uses the builder to rebuild a density block the bundle lacks, or
every block when the replay places the sections otherwise than the run that made the bundle (after a
change to the stitcher).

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
- *What is never kept.* The faces are not kept whole at full resolution (several gigabytes more), so
  a microtubule traced on neither side of a cut stays out of reach. A replay writes no stitched
  volume. On a dense stack the limits drop boxes, as above.

---

## Which numbers are fixed, and which are found

A few numbers are the same for every stack. Most are found at each cut.

| Fixed | Value |
|---|---|
| An end counts within this depth of the face | 100 nm |
| The direction is read behind the end | from 15 to 115 nm |
| A partner is looked for within | 250 nm and 60° |
| Lead of a sure join | 3 points (20 to 1) |
| Rounds of joining and bending | 5 |
| Sure joins needed for a bend | 8 |
| Limits of the placement | 61 (ends), 22 (images) |
| Missing heights tried when placing | 0, 15, 30, 45 nm |

| Found at the cut | In the artificial cut |
|---|---|
| Missing height | 193 Å (200 Å are true) |
| How far off a right partner lies at the face | 38 Å |
| How much a right pair turns | 7° |
| Ends that go on: at the face / 30 to 50 nm deep / deeper | 77% / 32% / 5% |
| Typical spacing of the ends | 539 Å |
| Stiffness of the bend | 20, one of eight |

The log gives the missing height, the scores of the placement and the stiffness for every cut.

---

## Summary in one paragraph

Three things happen to a section on its way into the microscope: the knife squeezes it all over, the
electron beam shrinks it unevenly, and a thin layer is lost at every cut. So the stitcher first
**places** each section on the one below, with a rotation, a shift and a stretch, from two
witnesses: the ends of the microtubules and the images of the two faces. If they do not say enough,
the section is **not placed**, and you are told. Then it takes out the step that the missing layer
makes along every slanted microtubule, and asks of every pair of ends whether they are one
microtubule or two. Distance, direction, depth and crowding are weighed as points, and what counts
is how far a join is ahead of the best other explanation. **Sure** joins (at least 20 to 1 ahead)
are drawn, and they alone bend the section to undo the uneven shrink. **Possible** joins get a
number, a level from 3 to 1 and a reason. They are labelled for you to judge, and change nothing.
Where there are no microtubules, features in the images guide the bend; that part is checked so that
it can never fold or swirl. Before and after the joins, the traced lines are cleaned of copies,
fragments, overlaps, breaks and jerks, and every change is marked. A report page shows the seams and
says what to check. Without graphs for every section, the images alone place and bend the sections.
With `--share`, a run also saves a case bundle from which it can be rerun here, exactly, without the
volumes.

---

## Glossary

- **Section** — one physical slice of the sample, imaged as its own small
  3D tomogram.
- **Tomogram** — the 3D image of one section, reconstructed from many 2D
  views in the microscope.
- **Cut** (also *interface* or *seam*) — where two neighbouring sections meet. A stack of n sections
  has n − 1 cuts.
- **Face** — the top or bottom surface of a section, at a cut.
- **Knife compression** — the squish the diamond knife puts on every slice as it cuts, the same
  everywhere. Undone by the stretch.
- **Baking** — the electron beam shrinking the plastic to stabilise it;
  uneven, so it puckers the slice. Undone by the bend.
- **Microtubule (MT)** — a long, narrow tube-shaped fibre in the cell that can run through several
  sections.
- **End / tip** — the end of a traced line nearer a face, within 100 nm of it.
- **Missing height** — how much is missing between two sections, in height: material lost in cutting
  and baking. It makes the two ends of a slanted microtubule lie apart.
- **Seam step** — the sideways step between those two ends: the missing height times the slant.
- **Slant / lean** — how far a microtubule travels sideways for each ångström of height.
- **Placement** — the rotation, shift and stretch that put a section on the one below.
- **Placed / not placed** — whether the ends and the images together say enough to trust the
  placement.
- **Sure join** — two ends that are at least 20 to 1 one microtubule, against every other
  explanation. Drawn in the graph, and used to bend the section.
- **Possible join** — two ends that may be one microtubule. It has a number, a level (3 best, 1
  weakest) and a reason, and changes nothing.
- **Lead** — how far a join is ahead of the best other explanation. It decides the group and the
  level.
- **Bend / warp** — a smooth, local change of position, different in every spot.
- **Image fill** — matching the images directly where there are no microtubules (for example in the
  corners), so that these regions are bent into place too.
- **Fold and swirl guard** — the check of the image fill: no area may collapse or turn inside out,
  and none may spin.
- **Track clean-up** — the clean-up of the traced lines before and after the
  joins (`--refine-tracks`, on by default): copies, tiny pieces, overlaps,
  breaks and jerks.
- **Tracing break** — one microtubule traced as two pieces inside a section,
  with a small gap between them.
- **Record** — the file `stitch_record.json`: every section's position, every join and every change,
  for scripts.
- **Case bundle** — the ZIP file a run saves with `--share`: the graphs, the image pieces the run
  read and boxes around the microtubule ends, from which the run can be repeated without the
  volumes (`pandorica replay`).
- **Amira, MRC, TIFF** — three file formats for 3D images. Amira (`.am`) is the format of the
  Amira program; MRC (`.mrc`, `.rec`) is the common format of electron microscopy, written by
  IMOD and most reconstruction software; a TIFF stack stores one 2D image per page.
- **IMOD model** — the file (`.mod`) in which IMOD's viewer, 3dmod, stores traced lines and
  points. Its coordinates are in pixels of the image it was traced on.
