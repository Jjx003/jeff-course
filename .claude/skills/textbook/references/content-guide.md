# Content Guide — turning course modules into book chapters

The course is interactive and bite-sized; the book is linear and deep. Your job
is translation, not transcription. A reader who finished the course should still
learn new things from the book; a reader who only has the book should come out
*ahead* of a course-only student on depth, and behind only on hands-on practice.

## How each module type maps into the book

| Module type | Becomes |
|---|---|
| `reading` | The backbone of a chapter. Rewrite, don't paste: expand derivations that the course compressed, add context (why this concept exists, where it came from), and add at least one worked example per major concept. |
| `quiz` / `test` | End-of-chapter exercises. Convert `parametric` questions into one concrete instance (pick clean numbers). Multiple-choice becomes a direct question — drop the options, keep the substance. The `explanation` fields are a catalog of real misconceptions: mine them for `pitfall` boxes in the chapter body, not just for solutions. |
| `drill` | A "practice pattern" block: show the pattern once as a worked `example`, then 3–5 exercises of the same shape. Drills exist because the skill needs reps — say that to the reader and encourage doing them on paper. |
| `coding` | A section that develops the algorithm in prose + pseudocode or short real-code listings (`lstlisting`). Present the key routine and walk through it; don't dump entire starter/solution files. Mention the course module for readers who want to run it. |
| `flashcards` | A end-of-chapter "Terms to know" glossary list, and a cue that the course has a spaced-repetition deck. |

## What "more informative than the course" means concretely

For each course concept, ask these and include what's worth including:

- **Why does this concept exist?** What breaks without it, what question forced
  its invention. Courses often skip motivation; books shouldn't.
- **What's the full derivation?** If the course states a result, the book proves
  or derives it (or explicitly says why the proof is out of scope and where to
  find it).
- **What's a second example?** Courses usually show one; show a contrasting one
  (different regime, edge case, or a non-example that fails an assumption).
- **What connects sideways?** One or two sentences linking to neighboring fields
  or to later chapters. `\sidenote{}` is perfect for these.
- **What do people get wrong?** Sources, in priority order: quiz/test/drill
  `explanation` fields, `tips.md`, your own knowledge of the subject. Each
  becomes a `pitfall` box or a `\gotchanote{}` at the exact point of danger —
  place the warning where the mistake happens, not in a list at the end.

Do not pad. "More informative" means more insight per page, not more pages per
insight. If a paragraph doesn't teach, cut it.

## Transitions — the thing that makes it feel like a book

Every chapter needs three seams, all written as real prose:

1. **The `bridge` opening** (2–4 sentences): what the reader can now do, what
   they can't yet, and how this chapter closes the gap. It should only make
   sense in *this* book — if it could open any chapter, rewrite it.
2. **Section-to-section hand-offs**: the last sentence of a section should make
   the next section's heading feel inevitable.
3. **The closing hand-off** (short paragraph before the exercises): what was
   gained, and the one-sentence setup for the next chapter.

Test: read only the bridges and hand-offs, in order. They should form a
coherent summary of the whole book. If they don't, the arc is broken.

## Voice and register

- Direct address ("you"), present tense, confident but not chatty.
- One idea per paragraph. Prefer short sentences around the math; the formulas
  carry the density.
- Never reference the course mechanics inside chapter prose ("in the quiz you
  saw…") except in the explicit pointers described above (drills, coding
  modules, flashcard decks).
- It's a series: keep terminology identical to the course's, so students moving
  between the two never hit a renamed concept.

## Exercises and solutions

- 4–8 exercises per chapter, ordered easy → hard, using the `exlist`
  environment. Start from quiz/drill material, then add 1–2 harder ones that
  combine ideas across sections (these justify the book).
- Every exercise gets a real solution in the back-matter Solutions chapter —
  worked reasoning, not bare answers. Use `\solution{N.k}` labels matching the
  exercise numbers, in the same order.
