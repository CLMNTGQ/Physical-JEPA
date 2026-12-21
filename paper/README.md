# Physical memory and action · paper layout

[Study 01 · Physical-JEPA](https://github.com/CLMNTGQ/Physical-JEPA/blob/main/paper/main.pdf) · [Study 02 · Probe-or-Step](https://github.com/CLMNTGQ/probe-or-step/blob/main/paper/main.pdf) · [Research sequence](../nextstep.md)

Study 01 forecasts a new load and floor combination before any interaction on that pair. Study 02 compares the costs and benefits of additional observations and movements. This is the reading order. Both now use the same MicroDuck floor grid under distinct prediction and decision protocols.

Each repository keeps its own identical copy of [series.sty](series.sty) so either paper can be built without the other checkout. Use pdfLaTeX with the LaTeX packages listed in the style file, including Latin Modern, titlesec, fancyhdr, caption and microtype. Each manuscript includes its own figures. The numerical figure can be rebuilt with `python sweep/plot.py` from the repository root using Matplotlib 3.10.8. The Study 02 frames can be regenerated with `python sweep/render.py --assets "$ASSETS"` and the verified assets from its sweep. Run from the repository root.

```bash
cd paper
pdflatex -halt-on-error -interaction=nonstopmode main.tex
pdflatex -halt-on-error -interaction=nonstopmode main.tex
```

Set the study metadata with `\SeriesSetup`, then use `\PaperTitle`, `\Companion` and the `StudyAbstract` environment. Keep the study date distinct from the formatting revision. Change shared typography in the style file and copy the same version to the companion repository. Compare the style files with `cmp` and check for unresolved references, clipped equations, missing figures, changing scientific results and broken companion links before committing both PDFs.
