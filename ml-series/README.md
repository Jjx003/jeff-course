# Learning Machines

A twelve-volume self-study library of machine learning: from the first vector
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

| Vol | Title | Status |
|---|---|---|
| 1 | Vectors, Matrices, and the Shape of Data | in progress |
| 2 | Change and Descent | planned |
| 3 | Uncertainty | planned |
| 4 | Learning from Data | planned |
| 5 | Neural Networks | planned |
| 6 | Seeing | planned |
| 7 | Sequences and Attention | planned |
| 8 | Large Language Models | planned |
| 9 | Reinforcement Learning | planned |
| 10 | Making Things | planned |
| 11 | From Predictor to Assistant | planned |
| 12 | Machines That Learn at Scale | planned |
