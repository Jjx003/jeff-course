# Style Guide — the theme's environments and macros

Everything visual lives in `preamble.tex`. Chapters use only the constructs
below — no ad-hoc `\vspace`, colors, or font switches in chapter files. That
discipline is what makes page 12 and page 112 feel like the same book.

## Page anatomy

12pt Palatino-style type, narrow text column (~65 characters), wide right
margin reserved for side notes. The reader should be able to read a full page
without fatigue; the margin is where the book whispers.

## Numbered formal statements

`definition`, `theorem`, `lemma` share one counter per chapter. Syntax (note
the two brace groups: title, label — either may be empty):

```latex
\begin{definition}{Divisibility}{divides}
Let $a,b \in \mathbb{Z}$ with $a \neq 0$ ...
\end{definition}
% reference it: Definition~\ref{def:divides}
```

Label prefixes: `def:`, `thm:`, `lem:` (the fourth argument of each env's
declaration). Follow a `theorem` with a `proof` environment, or a sentence
saying where the proof appears.

## Worked examples

```latex
\begin{example}{Computing $\gcd(252, 198)$}{gcd-252}
...work it fully, showing intermediate steps a student would write...
\end{example}
```

At least one per major concept. Examples are where the reader checks they can
*do* the thing — always finish with the answer clearly stated.

## Callout boxes

```latex
\begin{keyidea}
One sentence, maybe two. The single thing to retain from this section.
\end{keyidea}

\begin{pitfall}
A concrete mistake, why it's tempting, and the correction. Best written from a
real misconception (quiz explanations, tips.md).
\end{pitfall}
```

Budget: at most one `keyidea` per section; `pitfall` wherever earned, but if a
page has more than two boxes of any kind, move something into prose or a
side note. Prose carries the book; boxes punctuate it.

## Chapter opening

```latex
\chapter{The Euclidean Algorithm}\label{ch:euclid}
\begin{bridge}
2--4 italic sentences connecting the previous chapter to this one.
\end{bridge}
```

## Side notes (wide right margin)

```latex
...as Gauss noticed\sidenote{Disquisitiones Arithmeticae, 1801 — written when
he was 21.}, the residues repeat...

...take the remainder\gotchanote{$-7 \bmod 3$ is $2$, not $-1$.}...
```

`\sidenote{}` for asides, history, cross-links; `\gotchanote{}` for one-line
warnings too small for a `pitfall` box, placed at the exact word where the
mistake happens. Keep them under ~40 words; don't stack two on one line.

## Exercises and solutions

```latex
\exercisesection
\begin{exlist}
  \item First exercise ...        % numbered 3.1, 3.2, ... automatically
  \item Second exercise ...
\end{exlist}
```

In the back-matter Solutions chapter:

```latex
\chapter{Solutions to the Exercises}
\section*{Chapter 1}
\solution{1.1} Worked reasoning ...
\solution{1.2} ...
```

## Figures

- Course SVGs: `\includegraphics[width=\linewidth]{figures/name.pdf}` (the
  build produces the `.pdf` next to each `.svg` — reference the `.pdf`).
- Every figure gets a `\caption` that *teaches* (states what to see, not just
  what it is) and a `\label{fig:...}`; every figure is referenced from the
  prose. CC-licensed photographs carry attribution at the end of the caption.
- Redraw Mermaid diagrams in TikZ with theme colors: `accent` for primary
  nodes/edges, `warn` for highlighted dangers, `black!30` for de-emphasis.
  Rounded corners, `\small\sffamily` labels, arrows `-{Stealth}`.
- Plots via pgfplots inherit the theme cycle list automatically — don't set
  colors manually.

## Misc

- Code: `lstlisting` with `language=Python` (or whichever); keep listings under
  ~25 lines by showing only the load-bearing routine.
- Display math: `equation`/`align`; never `$$`.
- Em-dashes closed (`word---word`), `\enskip` never manually; trust the theme.
- If a line overflows (check the log), rewrite the sentence or break the
  formula — don't shrink fonts.
