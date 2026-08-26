---
name: textbook
description: >
  Turn a jeff-course course (a folder under courses/) into a beautifully typeset
  LaTeX textbook PDF, built reproducibly with Docker. Use this skill whenever the
  user asks for a textbook, book, PDF, printable version, or offline/deep-reading
  companion for a course or track — even if they don't say "LaTeX" or "textbook"
  explicitly (e.g. "make an offline version of the immunology course", "I want
  something I can read on my tablet", "print-friendly notes for number theory").
  Also use it when updating or rebuilding an existing textbook under textbooks/.
---

# Course → Textbook

Produce a textbook that is *more* informative than the course it comes from: same
topic arc, but with more depth, more worked examples, explicit warnings about the
details students trip on, and carefully written transitions. The output is a PDF
built with LaTeX inside Docker, so it works on any machine (especially Windows,
where native LaTeX is painful).

The reader is a student who chose the book because they want depth and offline
focus. Write for them: generous type, one idea at a time, honest about what is
hard.

## Workflow

### 1. Read the whole course first

Before writing anything, read all of it:

- `courses/<slug>/course.yaml` — title, description, difficulty, audience.
- Every module's `module.yaml` (type, order, estimatedMinutes) and its content
  files: `theory.md`, `problem.md`, `tips.md`, `quiz.yaml`, `drill.yaml`,
  `cards.yaml`, starter/solution code.
- `FIGURES.md` if present, plus `static/courses/<slug>/` for existing figures
  (SVGs are usable directly — the build converts them; check `ATTRIBUTION.md`
  for photo licences).

You cannot write good transitions or a coherent chapter map from module titles
alone. Quiz/drill `explanation` fields are especially valuable: each one records
a misconception a student actually had — harvest them for pitfall boxes.

### 2. Plan the chapter map

Draft a short plan (keep it in a comment at the top of `main.tex` or a
`PLAN.md` in the textbook folder):

- **Chapters** — usually 1 chapter per substantial reading module; merge thin
  adjacent modules; quizzes/tests/drills become end-of-chapter exercises, not
  chapters. Group chapters into `\part`s if the course has natural phases.
- **Narrative arc** — one sentence per chapter saying what question it answers
  and how it hands off to the next. If you can't write the hand-off sentence,
  the chapter order needs work.
- **Figure list** — which course figures to reuse, which Mermaid diagrams to
  redraw in TikZ, which new figures the added depth needs.
- **Where the book goes beyond the course** — the textbook must add value:
  fuller derivations, context and history, extra worked examples, alternative
  intuitions. Aim for roughly 1.5–2× the depth of the course text. Never just
  concatenate `theory.md` files.

For a full course expect a 60–150 page book. If the user asks for a mini or
sample textbook, cover 2–3 modules faithfully rather than the whole course
thinly.

### 3. Scaffold the textbook folder

Textbooks live in `textbooks/<course-slug>/` at the repo root:

```
textbooks/<course-slug>/
├── main.tex          # from assets/main.tex — title, \input list
├── preamble.tex      # from assets/preamble.tex — the shared theme; customize ONLY the accent color
├── chapters/         # one .tex per chapter, NN-slug.tex
├── figures/          # .svg (auto-converted), .pdf, .jpg/.png
├── Dockerfile        # from assets/Dockerfile
├── build.sh          # from assets/build.sh  (runs inside the container)
└── build.ps1         # from assets/build.ps1 (host entry point)
```

Copy `Dockerfile`, `build.sh`, `build.ps1`, `preamble.tex` verbatim from this
skill's `assets/` directory, and start `main.tex` from `assets/main.tex`.
The theme is the product's visual identity — every textbook in the repo should
feel like a volume of the same series. Per-book customization is limited to the
accent color (one `\definecolor` in `preamble.tex`; pick a hue that suits the
subject) and the title page fields.

### 4. Write the chapters

Read `references/content-guide.md` (how course material maps to book prose) and
`references/style-guide.md` (every environment and macro the theme provides,
with usage examples) before writing the first chapter. The short version:

- Open every chapter with a `bridge` environment: 2–4 sentences connecting what
  the reader just learned to what this chapter does. Close with a short
  hand-off paragraph pointing at the next chapter.
- Use `definition`/`theorem` boxes for formal content, `keyidea` for the one
  thing to remember per section, `pitfall` boxes for trip-ups (from `tips.md`,
  quiz explanations, and your own knowledge), `example` for worked examples,
  and `\sidenote{}` for asides that would break the flow.
- Exercises at the end of each chapter (from quiz/drill/test questions plus new
  ones), with solutions in the back of the book.

### 5. Figures

- Course SVGs: copy into `figures/`; the build converts them to PDF
  automatically. Photographs (`.jpg`/`.png`): copy directly, and carry the
  licence attribution into the caption or a credits page.
- Mermaid diagrams do not carry over — redraw them in TikZ using the theme
  colors (`accent`, `accentlight`, `warn`; see style guide) so they match the
  book instead of looking pasted in.
- New plots: pgfplots, again in theme colors.

### 6. Build with Docker

From the textbook directory, in PowerShell:

```powershell
./build.ps1
```

This builds a small image derived from `texlive/texlive:latest` (adds
`librsvg2-bin` for SVG→PDF), converts figures, and runs `latexmk -pdf`. First
build pulls/builds the image (large, one-time); later builds are fast. Never
try to run LaTeX natively on the host.

If the build fails, read the end of `main.log` — fix the first error, not the
cascade. After a successful build, also grep the log for `Overfull \hbox`
warnings worse than ~10pt and fix them (usually a long inline formula or URL).

### 7. Quality pass — actually look at the PDF

Render the pages as images with the same container (the host usually has no
PDF tooling):

```powershell
docker run --rm -v "${PWD}:/work" jeff-textbook-tex `
  bash -c "mkdir -p qc && gs -dNOPAUSE -dBATCH -sDEVICE=png16m -r110 -sOutputFile=qc/page-%02d.png main.pdf"
```

Then use the Read tool on the `qc/*.png` pages and page through them (title page, TOC, every
chapter opening, a spread from the middle of each chapter, exercises,
solutions). Check:

- No overflowing lines, no orphaned headings, no figure landing pages away from
  its reference, captions styled consistently.
- Boxes are used consistently (a `pitfall` in ch. 1 should look and read like a
  `pitfall` in ch. 5) and no page is a wall of boxes — prose carries the book,
  boxes punctuate it.
- Transitions exist and are real sentences, not "In this chapter we will…"
  boilerplate.

Fix, rebuild, re-check. Then report to the user: where the PDF is, page count,
chapter list, and anything you deliberately left out.
