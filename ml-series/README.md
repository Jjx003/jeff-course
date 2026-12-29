# Learning Machines

A thirteen-volume self-study library of machine learning: from the first vector
to frontier-scale language models. Written to be read alone and offline, with
nobody around to ask "wait, why?". Every step is shown, every idea gets a
picture, and the history and people behind each idea are part of the story.

- **Series plan** (volumes, chapters, dependencies): [`SERIES_PLAN.md`](SERIES_PLAN.md)
- **House style** (what every chapter must do): [`STYLE_BIBLE.md`](STYLE_BIBLE.md)
- **Shared theme and tooling**: [`shared/`](shared/)

## Reading order

Volumes 1–3 are the foundations (linear algebra, calculus and optimization,
probability and information). Volume 4 covers classical ML and Volume 5 neural
networks. After that the series branches: 6 Vision, 7 Sequences & Attention →
8 LLMs → 10 Generative Models and 11 Alignment, 9 Reinforcement Learning, and
12 Systems.

## Building a volume

Each volume compiles to its own `main.pdf`.

Native build (TeX Live + Python with matplotlib/numpy/scipy):

```bash
cd ml-series/vol01-linear-algebra
bash ../shared/build.sh          # whole book -> main.pdf
bash ../shared/build.sh ch03     # one chapter -> preview/ch03.pdf
```

With Docker (any OS), from a volume directory:

```powershell
../shared/build.ps1
```

## Status

| Vol | Title | Chapters | Pages | PDF |
|---|---|---|---|---|
| 1 | Vectors, Matrices, and the Shape of Data | 8 | 359 | `vol01-linear-algebra/main.pdf` |
| 2 | Change and Descent | 7 | 310 | `vol02-calculus-optimization/main.pdf` |
| 3 | Uncertainty | 8 | 358 | `vol03-probability-information/main.pdf` |
| 4 | Learning from Data | 8 | 374 | `vol04-classical-ml/main.pdf` |
| 5 | Neural Networks | 8 | 347 | `vol05-neural-networks/main.pdf` |
| 6 | Seeing | 7 | 301 | `vol06-vision/main.pdf` |
| 7 | Sequences and Attention | 8 | 327 | `vol07-sequences-attention/main.pdf` |
| 8 | Large Language Models | 8 | 349 | `vol08-llm-pretraining/main.pdf` |
| 9 | Reinforcement Learning | 8 | 358 | `vol09-reinforcement-learning/main.pdf` |
| 10 | Making Things | 8 | 349 | `vol10-generative-models/main.pdf` |
| 11 | From Predictor to Assistant | 8 | 343 | `vol11-alignment/main.pdf` |
| 12 | Machines That Learn at Scale | 9 | 387 | `vol12-systems-scale/main.pdf` |
| 13 | The Dark Arts: Deep Learning by Experiment | 8 | 323 | `vol13-dark-arts/main.pdf` |

All 103 chapters are written, independently edited and built. The built PDFs are committed alongside the sources; rerun the build after any edit.
