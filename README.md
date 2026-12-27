<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="resources/assets/pandorica-lockup-dark.png">
    <img alt="PANDORICA" src="resources/assets/pandorica-lockup.png" width="520">
  </picture>
</p>

# PANDORICA

Analytical tools for electron microscopy.

The stitcher keeps two groups of microtubule joins. **Sure** joins make one microtubule
of two, and only they shape the stitch. **Possible** joins are short links with a label, a level and
a reason, for you to judge. A section whose place cannot be told is marked *not placed*.

What makes a join sure is its **lead**: how far the evidence for it is ahead of the best other
explanation, which is another partner for one of the two ends, or no join at all. From odds of 20 to
1 on it is sure. [How it works](pandorica/stitch/HOW_IT_WORKS.md#step-2--join-which-microtubules-go-on)
explains this with worked examples.

Status, measured on two stacks whose joins a person checked one by one (EXP-026, with version 1.20.0;
1.20.1 is the same program):

- The sure joins hold 94% of the right joins on the one stack and 79% on the other, where few
  microtubules cross. None has a wrong partner.
- With the possible joins it is 98% and 92%, with a wrong partner in under 1% and 2% of the joins.
- On the first stack 8% of the sure joins are at ends for which the checked truth names no partner.
  They are not known to be right or wrong.
- 98% of the real cuts we tried are placed, 90% without the images. Of the pairs of faces that do not
  belong together none is placed.

More reviewed stacks are needed before the numbers can be called general. A new version is published
to PyPI automatically when it reaches main. Since 1.7.0 the lock file pins fixed releases of every
package with a GitHub security alert (Pillow, filelock, nbconvert, setuptools, soupsieve and
tornado).

## Bundled tools

- **`pandorica.stitch`** — serial-section tomogram stitcher. For each cut between two sections it
  1. **places** the upper section on the lower one (rotation, shift, and a stretch that may differ
     along x and y), from the ends of the microtubules and the images of the two faces;
  2. **decides** which microtubules continue across the cut, after taking out the step that the
     material missing at the cut makes along every slanted microtubule;
  3. **bends** the sections gently onto each other, by the sure joins only, and aligns the regions
     without microtubules from the images.

  The volume is exported on the processor or a graphics card. Without volumes, the sections are
  placed by the microtubule ends alone. Without a graph for every section, the images do it all.
  Plain-language tour: [`HOW_IT_WORKS.md`](pandorica/stitch/HOW_IT_WORKS.md).
  Dense reference: [`pandorica/stitch/README.md`](pandorica/stitch/README.md).

## Install

```bash
pip install pandorica                # core stitcher + CLI
```

## Use

```bash
pandorica stitch --input-dir <input_dir>
```

```python
from pandorica.stitch.cli import run_stitch

if __name__ == "__main__":  # in a script: each worker process re-runs its top level
    run_stitch("path/to/sections")  # writes <input_dir>/stitched_output/
```

The input folder holds one volume per section, with an optional microtubule graph whose name
contains the volume's name (`sec01.mrc` and `sec01.mod`, or `sec01.am` and `sec01_spatialGraph.am`).
Volumes can be Amira (`.am`; 8-bit, 16-bit or float), MRC (`.mrc`, `.rec`) or TIFF stacks (`.tif`,
`.tiff`); graphs can be Amira spatial graphs or IMOD models (`.mod`) drawn on the volume they are
paired with. The output keeps the input's format and data type (TIFF gives MRC). TIFF files carry no
pixel size, so pass `--pixel-size` (Å); `--force-pixel-size` (Å) replaces a wrong one. Another pixel
size, voxels that are not cubes, inverted contrast and traced points outside their volume are put
right on loading, each with a note in the log. In Fiji, open an 8-bit MRC output with Plugins >
Bio-Formats > Bio-Formats Importer: File > Open shows its darker half wrongly. The rules in full:
[formats](pandorica/stitch/README.md#input-and-output-formats).

### The result

For each cut the terminal shows one line:

| Mark | Meaning | What to do |
|---|---|---|
| ✓ joined | placed, with enough sure joins | nothing |
| ! few sure joins | placed, but with fewer than 8 sure joins, so without a bend | look at this seam in the report |
| ✗ not placed | neither the ends nor the images show where the section lies: its position is a guess | check the stack for a missing or turned-over section; add volumes or traces ([more](pandorica/stitch/HOW_IT_WORKS.md#what-to-do-with-a-cut-that-is-marked)) |

In the Amira graph every possible join is a short segment of its own between the two ends. The
label group `Joins` names its level (`Possible_level_3` is the best), so you can colour, hide or
delete the possible joins there; `PossibleJoin` holds the join's number. A program that counts
segments must leave these out. With IMOD models the possible joins are listed in
`stitch_record.json` only.

When every section has a graph, the stitch also cleans the microtubule tracks (on by default;
`--no-refine-tracks` turns it off): it removes exact copies, very short pieces and pieces traced on
top of another, smooths small jerks, joins breaks in the tracing and joins tracks across one missing
section. With Amira graphs the removed tracks go to `stitched_spatialGraph_removed.am`; every change
is listed in `stitch_record.json`.

Every run leaves two files in the output folder that say how it went. `stitch_report.html` is a page
to open in a browser: what to check, the cuts with their sure and possible joins, the seams as seen
in the stitched volume, and the time and resources (memory, processor, graphics card, disk) each
step used. `stitch_log.txt` is the full log, written line by line as the run goes. The page is
rebuilt as each step starts and ends, so it can be opened during a long run, and a run that fails or
is stopped (Ctrl-C, or a cluster's time limit) still leaves both, saying where it stopped.

The cuts between sections are worked out side by side in worker processes, the number of
processor cores minus 2 by default; `--workers N` sets the number. On macOS the result is the
same, to the last bit, for every number; on Linux and Windows the last digits of a few numbers can
differ unless `OPENBLAS_NUM_THREADS=1` is set.

Score a stitch against a curated ground truth: an Amira Serial Section Aligner `SerialSectionStack`
file, or a truth JSON (format in [`pandorica/stitch/score.py`](pandorica/stitch/score.py)). It
reports recall, precision and F1 of the sure joins, splits the wrong ones by kind, says how many of
the possible joins are right, and, with `--data`, gives each cut's pose error against the
hand-recorded `coarse_gt.json`:

```bash
pandorica score <input_dir>/stitched_output SerialSectionStack.am --data <input_dir>
```

## Sharing a case

When a stitch goes wrong on your data, you can share the case with us without sending your
volumes. Add `--share`:

```bash
pandorica stitch --input-dir <input_dir> --share
```

Before anything runs, the terminal shows the data-sharing terms (version 1) in full and asks you to
type `y` or `yes` to agree, or `n` or `no` to run as normal. Read them there: they are the only
wording that counts (they are also in [`pandorica/share/terms.py`](pandorica/share/terms.py) and
saved in every bundle as `terms.txt`). The question is asked only in a terminal, with the run in
the foreground: a cluster job or a pipeline goes on without `--share`.

With your agreement the run also saves one ZIP file, the case bundle, in the output folder:
`pandorica_case_<YYYY-MM-DD_HHMMSS>.zip`. It holds your microtubule graphs and the file headers; a
copy of every section at a quarter of its resolution, and the image slices the stitch read;
full-resolution boxes around microtubule ends near each cut (on a dense stack, up to about half of
your volume); and the run's log, record and report. A bundle can be several gigabytes. Above 8 GB
the run leaves out boxes, the least useful first, and names each in the bundle and the log. Your
home folder is written as `~` in its paths. At the end the run opens the upload form in your
browser, or prints its address when there is no desktop (for example over a remote SSH connection).
The form is a Google Form: attaching the bundle there needs a Google account. **pandorica sends
nothing itself:** you decide whether to upload the bundle. A run that fails, or that you stop with
Ctrl-C, still saves its bundle. Without `--share`, or with a no, the run saves nothing extra. With
it, the stitched volume, the graphs and the record are the same bytes as without it
([EXP-021](docs/experiments/EXP-021-share-case-bundle.md)). The run takes about a third longer.

Two commands work on bundles, mainly for the people who develop pandorica:

```bash
pandorica replay pandorica_case_<date>.zip <output_dir>   # rerun the case without the volumes
pandorica bench <folder_of_bundles>                       # rerun every bundle in a folder
```

`replay` writes the graphs, the record, the log and the report page (no volume) and
`replay_check.txt`, which says whether the result is the same as the bundle's, cut by cut. `bench`
lists, for each bundle and cut, the sure and possible joins before and now and, when
`<bundle name>.truth.json` lies next to the bundle, recall, precision and F1 before and now. Details:
[`pandorica/stitch/README.md`](pandorica/stitch/README.md#sharing-a-case---share-replay-and-bench).

## Citation

If `pandorica` contributes to a publication or presentation, please cite the
software:

```bibtex
@software{kiewisz_pandorica_2026,
  author  = {Kiewisz, Robert},
  title   = {pandorica: analytical tools for electron microscopy},
  year    = {2026},
  version = {1.20.1},
  url     = {https://github.com/pandorica-scientific/pandorica},
  license = {PolyForm-Noncommercial-1.0.0}
}
```

### Related prior work (scholarly context; not required by pandorica's license)

Pandorica's stitcher is a from-scratch Python reimplementation in the
serial-section EM lineage; it does not include code from these projects.
Citing them is a scholarly courtesy when positioning your work, not a
legal obligation imposed by pandorica:

- Lindow *et al.*, *Journal of Microscopy* (2021), SerialSectionAligner —
  [doi:10.1111/jmi.13039](https://doi.org/10.1111/jmi.13039)
- Weber *et al.*, *PLoS ONE* (2014), microtubulestitching

See [`pandorica/stitch/README.md`](pandorica/stitch/README.md) for full author
lists and the wider related-work list (IMOD, msemalign, Okapi-EM, …).

## License

**PolyForm Noncommercial License 1.0.0** — free for research, study, and use
by educational, public-research, charitable, public-health, environmental,
and government institutions, regardless of funding source. Commercial use
requires a separate license; see [COMMERCIAL.md](COMMERCIAL.md) to request
one. Full terms in [LICENSE](LICENSE).

Contributions require a Developer Certificate of Origin sign-off — see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Contact

Robert Kiewisz — <robert.kiewisz@gmail.com>
