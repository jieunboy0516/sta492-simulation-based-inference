# AI-use reflection talk (STA492)

About a five-minute Beamer talk reflecting on AI use in the SBI project, framed as a "performance review" of the AI tools.

| File | What it is |
| --- | --- |
| [slides.pdf](slides.pdf) | The deck. Text is revealed with overlays |
| [slides-notes.pdf](slides-notes.pdf) | Presenter view: slide on the left, point-form speaker notes on the right (works with pdfpc or a second screen) |
| [candidates.md](candidates.md) | Every candidate point with its sources, both used and unused |
| `slides.tex`, `slides-notes.tex`, `content.tex`, `preamble.tex` | Source. The frames and notes are in `content.tex` |
| [make_figures.py](make_figures.py) | Builds `figures/runtime.pdf`, `figures/feasibility.pdf` and `figures/abc-parabola.png` |

Build from this folder:

```bash
~/fun/sbi/.venv/bin/python make_figures.py
latexmk -pdf slides.tex slides-notes.tex
```

`data/feasibility.csv` is copied from `../../artifacts/report-experiments/observation_schedules/results/`.
`figures/nre-nle.png` is copied from `~/fun/sbi/artifacts/nre-nle-comparison/comparison.png`.
`template.tex` / `template.pdf` are the group's original placeholder template.
