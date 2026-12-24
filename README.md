<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="resources/assets/pandorica-lockup-dark.png">
    <img alt="PANDORICA" src="resources/assets/pandorica-lockup.png" width="520">
  </picture>
</p>

# PANDORICA

Analytical tools for electron microscopy.

Status (2026-12-24): version 1.19.0 is measured against two reviewed stacks of five sections each. On
an expert-reviewed Amira stitch the stitcher finds 98% of the microtubule joins (1,199 of 1,226), and
91% of the joins it makes are curated ones (F1 0.94; F1 is one number that combines the two shares).
On a *C. elegans* stack with few microtubules, whose joins were judged one by one, it finds 92% (160 of
174), and 9 of the 169 joins it makes are wrong
([EXP-025](docs/experiments/EXP-025-release-1.19.0-placement-and-few-joins.md)).
Its track clean-up is checked against hand reviews of two more stacks
([EXP-017](docs/experiments/EXP-017-track-clean-up.md)), and each change since 1.17.0
against four cases users shared with `--share`
([EXP-022](docs/experiments/EXP-022-release-1.17.0-each-change-measured.md),
[EXP-023](docs/experiments/EXP-023-release-1.18.0-open-items.md),
[EXP-024](docs/experiments/EXP-024-pins-held-where-the-fill-pulls-joins-apart.md)); those of
1.17.0 also against 30 altered copies of a demo specimen whose poses and joins are known.
More reviewed stacks are needed before the numbers can be called general. A new version is published to
PyPI automatically when it reaches main. Since 1.7.0 the lock file pins fixed releases of every package with a
GitHub security alert (Pillow, filelock, nbconvert, setuptools, soupsieve and tornado).

## Bundled tools

- **`pandorica.stitch`** — serial-section tomogram stitcher. It aligns in two steps,
  coarse then fine: the image fixes each section's pose (its rotation, its shift and a
  stretch that may differ along x and y), and the microtubules then drive only the fine
  warp that is left, a thin-plate spline (TPS): a smooth local bend, checked so that it
  can neither fold nor swirl. The section poses are chained from the first section, and
  the volume is exported on the processor or a graphics card. Without volumes, the poses
  come from the microtubules alone.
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
contains the volume's name (`sec01.mrc` and `sec01.mod`, or `sec01.am` and
`sec01_spatialGraph.am`). Volumes can be Amira (`.am`; 8-bit, 16-bit or float), MRC (`.mrc`,
`.rec`) or TIFF stacks (`.tif`, `.tiff`); graphs can be Amira spatial graphs or IMOD models
(`.mod`). The output keeps the input's format and data type: Amira volumes give an Amira volume,
MRC and TIFF volumes an MRC volume, and each kind of graph gives the same kind back (the Amira
graph in binary). TIFF files carry no pixel size, so pass `--pixel-size` (Å); for files whose
recorded pixel size is wrong, `--force-pixel-size` (Å) replaces it. A stack has one pixel size,
the one most of its volumes share: a volume of another pixel size, or whose voxels are not cubes,
is read resampled to it. A section stored with inverted contrast (dense matter bright) is found
and read flipped. Traced points outside their own volume are removed on loading. The log notes
each of these. An IMOD model must be drawn
on the volume it is paired with. An 8-bit MRC output stores signed bytes, as the MRC standard and
IMOD do; in Fiji open it with Plugins > Bio-Formats > Bio-Formats Importer, because Fiji's
File > Open reads 8-bit MRC as unsigned and wraps the darker half of the values to the top.

When every section has a graph, the stitch also cleans the microtubule tracks (on by default;
`--no-refine-tracks` turns it off): it removes exact copies, very short pieces and pieces traced on
top of another, smooths small jerks, joins breaks in the tracing and joins tracks across one missing
section. With Amira graphs the removed tracks go to `stitched_spatialGraph_removed.am`; every change
is listed in `stitch_record.json`.

Every run leaves two files in the output folder that say how it went. `stitch_report.html` is a page
to open in a browser: what to check, the cuts, the microtubules of each section that were joined, the
seams as seen in the stitched volume, and the time and resources (memory, processor, graphics card,
disk) each step used. `stitch_log.txt` is the full log, written line by line as the run goes. The page
is rebuilt as each step starts and ends, so it can be opened during a long run, and a run that fails
or is stopped (Ctrl-C, or a cluster's time limit) still leaves both, saying where it stopped.

The cuts between sections are aligned and filled side by side in worker processes, the number of
processor cores minus 2 by default; `--workers N` sets the number. On macOS the result is the
same, to the last bit, for every number; on Linux and Windows the last digits of a few numbers can
differ unless `OPENBLAS_NUM_THREADS=1` is set.

Score a stitch against a curated ground truth: an Amira Serial Section Aligner
`SerialSectionStack` file, or a truth JSON (format in
[`pandorica/stitch/score.py`](pandorica/stitch/score.py)). It reports join recall,
precision and F1, splits the wrong joins by kind, and, with `--data`, gives each
interface's pose error against the hand-recorded `coarse_gt.json`:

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
your volume); and the run's log, record and report. A bundle can be several gigabytes (1.4 to 7.7
GB on our four test stacks). Above 8 GB the run leaves out boxes, the least useful first, and
names each in the bundle and the log. Your home folder is written as `~` in its
paths. At the end the run opens the upload form in your browser, or prints its address when there
is no desktop (for example over a remote SSH connection). The form is a Google Form: attaching
the bundle there needs a Google account. **pandorica sends nothing itself:** you
decide whether to upload the bundle. A run that fails, or that you stop with Ctrl-C, still saves
its bundle. Without `--share`, or with a no, the run saves nothing extra. With it, the stitched
volume, the graphs and the record are the same bytes as without it. On our test stacks the run
took 14 % longer on a mid-sized stack (36 s) and 27 % longer on a dense one (3 minutes)
([EXP-021](docs/experiments/EXP-021-share-case-bundle.md)).

Three commands work on bundles, mainly for the people who develop pandorica:

```bash
pandorica replay pandorica_case_<date>.zip <output_dir>   # rerun the case without the volumes
pandorica bench <folder_of_bundles>                       # rerun every bundle in a folder
pandorica truth <marks>.json pandorica_case_<date>.zip    # seam-inspector marks to a truth file
```

`replay` writes the graphs, the record, the log and the report page (no volume) and
`replay_check.txt`, which says whether the result is the same as the bundle's, cut by cut. `bench`
lists, for each bundle and cut, the joins before and now and, when `<bundle name>.truth.json` lies
next to the bundle, recall, precision and F1 before and now. `truth` turns the marks made on a
bundle in the seam inspector (a separate tool, not part of this package) into such a truth file.
Details: [`pandorica/stitch/README.md`](pandorica/stitch/README.md#sharing-a-case---share-replay-bench-and-truth).

## Citation

If `pandorica` contributes to a publication or presentation, please cite the
software:

```bibtex
@software{kiewisz_pandorica_2026,
  author  = {Kiewisz, Robert},
  title   = {pandorica: analytical tools for electron microscopy},
  year    = {2026},
  version = {1.19.0},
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
