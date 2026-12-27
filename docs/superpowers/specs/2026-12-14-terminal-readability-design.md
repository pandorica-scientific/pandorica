# Terminal output that a first-time reader can follow (1.15.0)

**Status:** approved by Robert and built (2026-12-14). Option B of three (A colour only, B colour and
meaning, C B plus tidying); Robert chose B.

Edited on 2026-12-27: figures and details of the data are not published; the design is unchanged.

## Why

The terminal output of `pandorica stitch` has every important fact, but in big blocks of plain
text. Someone who sees it for the first time does not know what to look at, or whether a number
such as "61% agree" is good or bad.

## Goals

1. Colour a number by thresholds where its value means something on its own (matched %).
2. One dim line under each heading saying what its numbers mean and what is usual.
3. A mark before each cut line, ✓, ! or ✗, so colour is never the only signal.
4. A **Result** panel at the end: the same verdict as the report page (headline, the things to
   check, the things the run checked itself) and where the page is.

## Not in this change (option C, not chosen)

The Settings block, the live "aligned … (n/10)" lines, the folder paths in the start panel and
the "overall accepted" line stay as they are.

## Must not happen

- Colouring agree % by a fixed threshold. On one test stack every cut had a low agree share and
  all its rotations were right; on another, one cut had a similar share and its rotation was
  wrong. Agree is shown dim, without a verdict colour.
- Any change to what the run computes or writes: the volume, graphs, record, report page and
  `stitch_log.txt` stay the same (the log's times apart).

## Decisions

**Terminal only.** The new lines and styles reach the terminal, never `stitch_log.txt`. A Python
caller that passes its own `log` receives the explanation lines as plain text, as it receives the
other terminal lines now.

**Cut lines (the joins).** One line per cut, as now, with a mark, the matched % and a note:

| Mark | Colour | When |
|---|---|---|
| ✗ | red | the cut was not joined |
| ! | yellow | joined, but at this cut the run used the microtubules' rotation instead of the image's, left the warp out (too twisty), or the crossing guard refused joins |
| ✓ | green | joined otherwise |

Matched %: green from 50 %, yellow from 30 % to 49 %, red under 30 % (30 % is the stitcher's own
join gate). Every joined cut on the test stacks matched far above that gate; the 50 % line is a
judgment call, as no test cut fell between 30 % and 60 %.

The words follow the report page: "joined" and "not joined" (now "connected" and "not
connected"). "warp applied" is dropped from ✓ lines; the note names what differs instead, for
example "image rotation unsure; the microtubules confirmed it" or "the image rotation
(−130°) was wrong; the microtubules set −1°".

**Pose lines (rotation and shift from the images).** These print as each cut is measured, before
the microtubules check them, so they get no verdict colour. Agree % is dim. A pose the image step
was unsure of gets a yellow `!` and, in place of "— REVIEW (verify visually)": "unsure of the
direction; the microtubules check it next" (image-only runs: "unsure of the direction; look at
this seam", which the Result panel repeats).

**Explanation lines.** Dim, one or two lines, under these headings only:

| Heading | Line |
|---|---|
| Loaded … sections | MTs: microtubules traced in each section's graph. |
| Track clean-up before the joins | Fixes to the traced microtubules before they are joined; counts only, nothing to act on. |
| Coarse poses from image | A first guess of each cut's rotation and shift, from the images. agree: the share of image patches that fit it; 20–90 % is usual. The microtubules check the guess next. |
| MT fine residual warp | Fits each cut to the microtubule ends; cuts finish in any order. |
| Joints | matched: the share of microtubule ends joined across the cut; 60–90 % is usual; under 30 % the cut is not joined. |
| MT rotation rescue | Where the image rotation was wrong, the microtubules' rotation was used. Nothing to do. |
| MT scale-gate | Where the image stretch made the match worse, it was dropped. Nothing to do. |
| Image-fill | Aligns the areas without microtubules from the image. A refused cut keeps the microtubule warp; that is normal. |

**Result panel.** After a finished run, before the "done" panel. Built by the same function as
the page's verdict (`_verdict` in `pandorica/stitch/report/view.py`), so the two never disagree:
the headline ("All 5 cuts joined."), each thing to check with its mark and where to look, the
things the run checked itself as one dim line each, and the path of `stitch_report.html`. Green
border when there is nothing to check, yellow otherwise. A failed or stopped run shows its error
panel as now, with no Result panel.

**No colour, no Unicode.** Without a colour terminal (or with `NO_COLOR`) the marks still carry the
meaning. If the terminal cannot print ✓ and ✗, the marks are `ok`, `!` and `x`.

## Left to the builder

How the explanation lines and marks travel from the stitcher to the terminal printer
(`_PrettyLog` in `pandorica/cli.py`), and where the Result panel's data comes from, as long as the
log file does not change.

## Checks

- `stitch_log.txt` without its times: the same before and after on the checked stack; the outputs
  the same bytes.
- Tests: the matched % colours at 29/30/49/50 %; each mark; the explanation lines never in the
  log; the Result panel says what the page's verdict says; the plain-text fallback.
- Look at the terminal on the checked stack and on test stacks with unsure rotations, a refused
  join and a rotation rescue.
- Docs: the terminal sample in `docs/stitch-workflow.html`, the terminal lines in
  `docs/stitch-map.html`, one CHANGELOG line under 1.15.0.
