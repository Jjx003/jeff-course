"""Module 2 figures: the global index, and the bounds check."""

from __future__ import annotations

from gpu_fundamentals_figures import AMBER, INK, MUTED, VIOLET, Diagram

CELLS = 32
BLOCK = 8
CELL_W = 2.62
PITCH = 3.0
LEFT = 0.4


def _cell_x(i: int) -> tuple[float, float]:
    # A small gap between blocks, so the block boundaries read at a glance.
    x0 = LEFT + i * PITCH + (i // BLOCK) * 1.2
    return x0, x0 + CELL_W


def _array_row(d: Diagram, y: float, n: int, highlight: int | None) -> None:
    for i in range(CELLS):
        x0, x1 = _cell_x(i)
        if i >= n:
            kind = "ghost"
        elif i == highlight:
            kind = "solid"
        else:
            kind = "op"
        d.span(x0, x1, y, h=5.0, kind=kind)


def _mid(i: int) -> float:
    x0, x1 = _cell_x(i)
    return (x0 + x1) / 2


def fig_indexing() -> None:
    d = Diagram(56)

    # Top: 4 blocks of 8 threads over 32 elements; block 2, thread 5 -> element 21.
    d.note(0.4, 56, "blockDim.x = 8,  gridDim.x = 4,  n = 32", va="top", scale=0.9, color=INK)
    _array_row(d, 42, CELLS, highlight=21)
    for b in range(CELLS // BLOCK):
        x0, _ = _cell_x(b * BLOCK)
        _, x1 = _cell_x(b * BLOCK + BLOCK - 1)
        d.brace(x0, x1, 37.5, f"block {b}", color=VIOLET if b == 2 else MUTED)
    for i in (0, 8, 16, 24, 31):
        d.note(_mid(i), 47.6, str(i), ha="center", scale=0.84)
    d.note(_mid(21), 47.6, "21", ha="center", scale=0.84, color=VIOLET)
    d.note(50, 28.5, "blockIdx.x = 2,  threadIdx.x = 5   →   i = 2 × 8 + 5 = 21",
           ha="center", scale=0.92, color=VIOLET)

    # Bottom: the same launch over n = 29; the last three threads must do nothing.
    d.note(0.4, 20, "same launch, n = 29:  ceil(29 / 8) = 4 blocks = 32 threads", va="top",
           scale=0.9, color=INK)
    _array_row(d, 8, 29, highlight=None)
    x0, _ = _cell_x(29)
    _, x1 = _cell_x(31)
    d.brace(x0, x1, 3.5, "i ≥ n: idle", color=AMBER)
    for i in (0, 28):
        d.note(_mid(i), 13.6, str(i), ha="center", scale=0.84)

    d.finish(
        "02-indexing.svg",
        "Top: 4 blocks of 8 threads over 32 elements. Block b starts at element b × 8 and thread t "
        "is t elements further on, so block 2, thread 5 lands on element 21. Bottom: the same launch "
        "over 29 elements. Rounding the block count up gives 32 threads, and the last three must fail "
        "the bounds check, if (i < n), and do nothing.",
    )


FIGURES = [fig_indexing]
