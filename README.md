<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="resources/assets/pandorica-lockup-dark.png">
    <img alt="PANDORICA" src="resources/assets/pandorica-lockup.png" width="520">
  </picture>
</p>

# PANDORICA

Analytical tools for electron microscopy.

Status (2026-12-13): version 1.13.0 is measured against one curated ground truth, an expert-reviewed
five-section Amira stitch: the stitcher finds 98% of its microtubule joins (F1 0.940, up from 0.787 in 1.5.0).
Its track clean-up is checked against hand reviews of two more stacks (EXP-017).
More curated stacks are needed before the numbers can be called general. A new version is published to
PyPI automatically when it reaches main. Since 1.7.0 the lock file pins fixed releases of every package with a
GitHub security alert (Pillow, filelock, nbconvert, setuptools, soupsieve and tornado). Open: how to
credit the Bepler group's origin of the stitching work.

## Bundled tools

- **`pandorica.stitch`** — serial-section tomogram stitcher: image-driven
  coarse→fine alignment — the image fixes each section's global pose (rotation,
  shift, anisotropic stretch) and the microtubules drive only the fine residual
  warp — with a diffeomorphism-guarded TPS warp, global pose solve, and CPU/GPU
  volume export. Falls back to an MT-only pose solve when volumes are absent.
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
recorded pixel size is wrong, `--force-pixel-size` (Å) replaces it. An IMOD model must be drawn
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

## Citation

If `pandorica` contributes to a publication or presentation, please cite the
software:

```bibtex
@software{kiewisz_pandorica_2026,
  author  = {Kiewisz, Robert},
  title   = {pandorica: analytical tools for electron microscopy},
  year    = {2026},
  version = {1.15.0},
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
