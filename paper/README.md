# Predict, Then Inspect

**When Does Adaptive Perception Become More Expensive Than Detection?**

Bo Kizildag and Alex Sun · Columbia University · COMS 6998 · Fall 2026

[Paper (PDF)](blink.pdf) · [Graphical abstract (PDF)](graphical-abstract.pdf) · [Figures](figures/README.md) · [Measurements](../results/README.md)

[![Graphical abstract comparing the same 120 skipped frames under FP32 and byte uploads, CPU tracking costs and hardware measurements.](graphical-abstract.png)](graphical-abstract.pdf)

## Compile the paper

The eight-page report includes ten figures, four tables and thirteen references. All LaTeX inputs are in this directory. The compiled figures and table rows are included, so compilation needs no dataset, GPU or Python environment.

Run this from the repository root to create an Overleaf upload with `main.tex` at its root.

```bash
git archive --format=zip --output=blink-overleaf.zip HEAD:paper '*.tex' references.bib 'figures/*.pdf'
```

In Overleaf, select **New Project → Upload Project**, upload `blink-overleaf.zip`, choose **XeLaTeX** and compile `main.tex`. For a local build with BibTeX, run the following.

```bash
cd paper
latexmk -xelatex main.tex
```

Alternatively, run `tectonic main.tex` in this directory.

## Rebuild the analysis

The commands below run from the repository root and overwrite derived tables and figures. Use a fresh checkout to compare your output with the published files. The [read-only checker](../results/verify.py) verifies the main comparisons without changing any files.

```bash
python3 -m venv paper/.venv
paper/.venv/bin/python -m pip install numpy matplotlib reportlab
paper/.venv/bin/python paper/scripts/diagnostics.py
paper/.venv/bin/python paper/scripts/crossover.py
paper/.venv/bin/python paper/scripts/table.py
paper/.venv/bin/python paper/scripts/plots.py
paper/.venv/bin/python paper/scripts/scaling.py
paper/.venv/bin/python paper/scripts/triggers.py
paper/.venv/bin/python paper/scripts/upload.py
```

[Diagnostics](scripts/diagnostics.py) fits the per-replay tracking models and rebuilds Table 2. [Crossover](scripts/crossover.py) aligns the same skipped frames under four FP32 settings. [Table generation](scripts/table.py) builds Tables 1, 3 and 4. The remaining commands rebuild Figures 3–8 and 10 from [the published measurements](../results).

Figures 1, 2 and 9 use images from [VisDrone2019-VID](https://github.com/VisDrone/VisDrone-Dataset). The yellow boxes show ground truth. To redraw those figures, [obtain the validation split](../docs/data.md) under `data/visdrone/val` or set `BLINK_VAL` to its directory. The scripts locate `sequences/uav0000137_00458_v` under that path.

```bash
paper/.venv/bin/python paper/scripts/pipeline.py
paper/.venv/bin/python paper/scripts/visual_evidence.py
```

Typefaces may vary by operating system. The figure gallery contains the published PNG previews. The scripts write the PDFs used for typesetting.

<details>
<summary>Verify the original measurement folders</summary>

With the original monitoring logs, matrix summaries, completion records, manifests, timings and metrics, the following command regenerates the five primary CSVs. Run the analysis steps above afterwards to regenerate the derived tables.

```bash
python3 paper/scripts/extract.py /path/blink-gcp-dev /path/blink-gcp-dev-02 /path/blink-gcp-dev-03
```

The extraction checks file digests, replay identity, input and model fingerprints, timing percentiles, calls, scores and energy. It uses recorded matches. The raw folders remain on experiment storage.

</details>
