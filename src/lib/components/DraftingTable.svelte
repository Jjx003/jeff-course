<script lang="ts">
  /**
   * DraftingTable
   *
   * The straightedge-and-compass canvas. Two rules shape the whole design:
   *
   *   1. **You cannot draw a point wherever you like.** Points come from the
   *      givens or from where two drawn objects cross. That restriction is
   *      not an inconvenience; it *is* the geometry. Everything Euclid can
   *      reach, you can reach, and nothing else.
   *
   *   2. **The drawing is a graph, not a picture.** Dragging a given replays
   *      every step from the new position, so a construction visibly holds
   *      together - or visibly falls apart, which is the same thing the
   *      grader will tell you, only sooner and more kindly.
   */
  import { onDestroy } from 'svelte';
  import {
    type Construction,
    type GeomObj,
    type Pt,
    type Step,
    type Tool,
    dist,
    evaluate,
    intersect,
    isCircle,
    isLine,
    isPoint,
    signedDistance,
    stepCost
  } from '$lib/geometry/kernel.ts';

  interface Props {
    /** The task's givens. Free steps here are draggable. */
    setup: Step[];
    /** The learner's steps. Bound, so the parent can submit them. */
    steps: Step[];
    /** Ids marked as the answer. Bound. */
    marks: string[];
    /** Tools this task permits. */
    tools?: Tool[];
    /** How many answer objects the task wants; >1 turns on the Mark tool. */
    markCount?: number;
    /** Lock the canvas (after a pass, or while grading). */
    readonly?: boolean;
    /** Show the author's solution instead of the learner's work. */
    overlay?: Step[] | null;
    height?: number;
  }

  let {
    setup,
    steps = $bindable(),
    marks = $bindable(),
    tools = ['line', 'circle', 'compass', 'intersect', 'point'],
    markCount = 1,
    readonly = false,
    overlay = null,
    height = 460
  }: Props = $props();

  type ActiveTool = 'drag' | 'pick' | 'line' | 'segment' | 'circle' | 'compass' | 'mark';

  let tool = $state<ActiveTool>('line');
  // A task can forbid a tool the previous one allowed, so keep the selection
  // inside whatever this task actually permits.
  $effect(() => {
    if (!available.includes(tool)) tool = available[0] ?? 'drag';
  });
  /** Point ids picked so far for the tool in progress. */
  let pending = $state<string[]>([]);
  let hoverPt = $state<Pt | null>(null);
  let dragId = $state<string | null>(null);
  /** Live positions of draggable givens; empty means "as authored". */
  let moved = $state<Record<string, Pt>>({});
  let svgEl = $state<SVGSVGElement | null>(null);
  let seq = $state(0);
  let flash = $state<string>('');

  const VIEW = 120; // world units across the canvas
  let width = $derived(Math.round(height * 1.35));

  let construction = $derived<Construction>({ steps: [...setup, ...steps] });
  let world = $derived(evaluate(construction, moved));
  let overlayWorld = $derived(overlay ? evaluate({ steps: [...setup, ...overlay] }, moved) : null);

  let setupIds = $derived(new Set(setup.map((s) => s.id)));
  let cost = $derived(stepCost(steps, setupIds));

  // -- Coordinate mapping -------------------------------------------------
  // World y points up; screen y points down. Authoring coordinates behave
  // like graph paper, which is what every geometry text assumes.
  let scale = $derived(width / VIEW);
  const X = (x: number) => x * (width / VIEW);
  const Y = (y: number) => height - y * (width / VIEW);
  const wx = (sx: number) => sx / (width / VIEW);
  const wy = (sy: number) => (height - sy) / (width / VIEW);

  function screenOf(p: Pt) {
    return { x: X(p.x), y: Y(p.y) };
  }

  // -- Hit testing --------------------------------------------------------

  /**
   * Snap radius in *screen* pixels, converted to viewBox units per hit test.
   * A constant in viewBox units (which is what this was) shrinks with the
   * rendered board, so a phone - where the pointer is a fingertip - ended up
   * with the tightest target of any device. Reading the element's real width
   * keeps the radius the same size under the finger everywhere.
   */
  const SNAP_PX = 14;

  function snapView(): number {
    const rect = svgEl?.getBoundingClientRect();
    if (!rect || rect.width === 0) return SNAP_PX;
    return (SNAP_PX * width) / rect.width;
  }

  function nearestPoint(p: Pt): string | null {
    let best: string | null = null;
    let bestD = snapView();
    for (const [id, o] of world.objects) {
      if (!isPoint(o)) continue;
      const s = screenOf(o);
      const d = Math.hypot(s.x - X(p.x), s.y - Y(p.y));
      if (d < bestD) {
        bestD = d;
        best = id;
      }
    }
    return best;
  }

  /** Curves/lines under the cursor, nearest first. */
  function objectsUnder(p: Pt): string[] {
    const hits: { id: string; d: number }[] = [];
    const snap = snapView();
    for (const [id, o] of world.objects) {
      let d = Infinity;
      if (isLine(o)) d = Math.abs(signedDistance(o, p)) * scale;
      else if (isCircle(o)) d = Math.abs(dist(o.center, p) - o.r) * scale;
      else continue;
      if (d < snap) hits.push({ id, d });
    }
    return hits.sort((a, b) => a.d - b.d).map((h) => h.id);
  }

  /**
   * Resolve a click into a point id, creating an intersection step when the
   * cursor sits on a crossing. This is the only way new points enter the
   * drawing, apart from the task's own givens: the constraint is the point.
   */
  function resolvePoint(p: Pt): string | null {
    const existing = nearestPoint(p);
    if (existing) return existing;

    const under = objectsUnder(p);
    for (let i = 0; i < under.length; i++) {
      for (let j = i + 1; j < under.length; j++) {
        const u = world.objects.get(under[i])!;
        const v = world.objects.get(under[j])!;
        const hits = intersect(u, v);
        for (let b = 0; b < hits.length; b++) {
          const s = screenOf(hits[b]);
          if (Math.hypot(s.x - X(p.x), s.y - Y(p.y)) < snapView() * 1.6) {
            const id = `x${seq++}`;
            steps = [
              ...steps,
              { kind: 'intersect', id, of: [under[i], under[j]], branch: b as 0 | 1 }
            ];
            return id;
          }
        }
      }
    }

    if (tools.includes('point')) {
      // A freely chosen point: legal, and sometimes required ("take any
      // point on the far side of l"). It is perturbed like any given, so it
      // can never smuggle in a measured position.
      const id = `p${seq++}`;
      steps = [...steps, { kind: 'free', id, x: p.x, y: p.y, chosen: true }];
      return id;
    }
    return null;
  }

  // -- Interaction --------------------------------------------------------

  function pointerWorld(ev: PointerEvent): Pt {
    const rect = svgEl!.getBoundingClientRect();
    return {
      x: wx(((ev.clientX - rect.left) / rect.width) * width),
      y: wy(((ev.clientY - rect.top) / rect.height) * height)
    };
  }

  let flashTimer: ReturnType<typeof setTimeout> | null = null;

  function say(msg: string) {
    flash = msg;
    if (flashTimer) clearTimeout(flashTimer);
    flashTimer = setTimeout(() => {
      if (flash === msg) flash = '';
      flashTimer = null;
    }, 2600);
  }

  onDestroy(() => {
    if (flashTimer) clearTimeout(flashTimer);
  });

  /** Every point currently on the board, in the order it appeared. */
  let selectablePoints = $derived(
    [...setup, ...steps].map((s) => s.id).filter((id) => isPoint(world.objects.get(id)))
  );
  /** Index into `selectablePoints` for the keyboard cursor; -1 for none. */
  let kbIndex = $state(-1);
  let kbId = $derived(kbIndex >= 0 ? (selectablePoints[kbIndex] ?? null) : null);

  function onBoardKeydown(ev: KeyboardEvent) {
    if (readonly || selectablePoints.length === 0) return;
    const n = selectablePoints.length;

    if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') {
      ev.preventDefault();
      kbIndex = kbIndex < 0 ? 0 : (kbIndex + 1) % n;
      announceCursor();
      return;
    }
    if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      kbIndex = kbIndex <= 0 ? n - 1 : kbIndex - 1;
      announceCursor();
      return;
    }
    if (ev.key === 'Escape') {
      ev.preventDefault();
      pending = [];
      kbIndex = -1;
      say('Selection cleared.');
      return;
    }
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      const id = kbId;
      if (!id) {
        say('Use the arrow keys to move to a point first.');
        return;
      }
      if (tool === 'mark') {
        marks = marks.includes(id)
          ? marks.filter((m) => m !== id)
          : [...marks, id].slice(-Math.max(1, markCount));
        say(marks.includes(id) ? `Marked ${id}.` : `Unmarked ${id}.`);
        return;
      }
      if (tool === 'drag' || tool === 'pick') {
        say('Nothing to do here with the keyboard — switch to a drawing tool.');
        return;
      }
      usePoint(id);
    }
  }

  function announceCursor() {
    const id = kbId;
    if (!id) return;
    const o = world.objects.get(id);
    say(isPoint(o) ? `Point ${id} at ${Math.round(o.x)}, ${Math.round(o.y)}.` : `${id}.`);
  }

  function onPointerDown(ev: PointerEvent) {
    if (readonly) return;
    const p = pointerWorld(ev);

    if (tool === 'drag') {
      const hit = nearestPoint(p);
      // Only the givens and freely chosen points can move; everything else
      // is determined by them, which is exactly the lesson.
      const isFree = [...setup, ...steps].some((s) => s.id === hit && s.kind === 'free');
      if (hit && isFree) dragId = hit;
      return;
    }

    if (tool === 'pick') {
      // Mark a crossing (or place a freely chosen point, where the task
      // allows one) without starting to draw anything with it.
      if (!resolvePoint(p)) {
        say('Points must come from the givens or from where two drawn objects cross.');
      }
      return;
    }

    if (tool === 'mark') {
      const hitPt = nearestPoint(p);
      const hit = hitPt ?? objectsUnder(p)[0];
      if (!hit) return;
      marks = marks.includes(hit)
        ? marks.filter((m) => m !== hit)
        : [...marks, hit].slice(-Math.max(1, markCount));
      return;
    }

    const id = resolvePoint(p);
    if (!id) {
      say('Points must come from the givens or from where two drawn objects cross.');
      return;
    }
    usePoint(id);
  }

  /**
   * Take one chosen point and advance the current tool: two points make a
   * line or a circle, three make a rigid-compass arc. Reached from a click
   * and from the keyboard, which is why it is not inline above.
   */
  function usePoint(id: string) {
    pending = [...pending, id];

    const needed = tool === 'compass' ? 3 : 2;
    if (pending.length < needed) return;

    const nid = `${tool[0]}${seq++}`;
    if (tool === 'line' || tool === 'segment') {
      if (pending[0] === pending[1]) {
        say('A straightedge needs two different points.');
        pending = [];
        return;
      }
      steps = [
        ...steps,
        { kind: 'line', id: nid, a: pending[0], b: pending[1], span: tool === 'segment' ? 'segment' : 'line' }
      ];
    } else if (tool === 'circle') {
      if (pending[0] === pending[1]) {
        say('A circle needs a centre and a different point to pass through.');
        pending = [];
        return;
      }
      steps = [...steps, { kind: 'circle', id: nid, center: pending[0], through: pending[1] }];
    } else if (tool === 'compass') {
      steps = [
        ...steps,
        { kind: 'compass', id: nid, center: pending[0], from: pending[1], to: pending[2] }
      ];
    }
    pending = [];
    if (markCount === 1) marks = [];
  }

  function onPointerMove(ev: PointerEvent) {
    if (!svgEl) return;
    const p = pointerWorld(ev);
    hoverPt = p;
    if (dragId && !readonly) {
      moved = { ...moved, [dragId]: p };
    }
  }

  function onPointerUp() {
    dragId = null;
  }

  export function undo() {
    if (steps.length === 0) return;
    // Drop the step plus any intersections that only existed to feed it.
    let next = steps.slice(0, -1);
    const referenced = new Set<string>();
    for (const s of next) {
      if (s.kind === 'line') [s.a, s.b].forEach((r) => referenced.add(r));
      if (s.kind === 'circle') [s.center, s.through].forEach((r) => referenced.add(r));
      if (s.kind === 'compass') [s.center, s.from, s.to].forEach((r) => referenced.add(r));
      if (s.kind === 'intersect') s.of.forEach((r) => referenced.add(r));
    }
    next = next.filter((s) => (s.kind === 'intersect' ? referenced.has(s.id) : true));
    steps = next;
    marks = marks.filter((m) => next.some((s) => s.id === m) || setupIds.has(m));
    pending = [];
  }

  export function clearAll() {
    steps = [];
    marks = [];
    pending = [];
  }

  export function resetGivens() {
    moved = {};
  }

  /**
   * Nudge every free point a little, so the learner can test their own work
   * before submitting. Deliberately includes the points *they* placed as well
   * as the givens, because that is what the grader perturbs — a self-check
   * that moved less than the real grader would be worse than none.
   */
  export function shake() {
    const next: Record<string, Pt> = {};
    for (const s of [...setup, ...steps]) {
      if (s.kind !== 'free') continue;
      const cur = moved[s.id] ?? { x: s.x, y: s.y };
      const a = Math.random() * Math.PI * 2;
      const r = 4 + Math.random() * 4;
      next[s.id] = { x: cur.x + Math.cos(a) * r, y: cur.y + Math.sin(a) * r };
    }
    moved = next;
  }

  let hasMoved = $derived(Object.keys(moved).length > 0);

  // -- Drawing ------------------------------------------------------------

  interface Drawable {
    id: string;
    kind: 'line' | 'circle' | 'point';
    role: 'given' | 'aux' | 'answer' | 'solution';
    d: string;
    cx?: number;
    cy?: number;
    r?: number;
    label?: string;
  }

  /** Clip an infinite line to the canvas rectangle, in screen space. */
  function lineEndpoints(o: GeomObj): [Pt, Pt] | null {
    if (!isLine(o)) return null;
    const dx = o.q.x - o.p.x;
    const dy = o.q.y - o.p.y;
    const len = Math.hypot(dx, dy);
    if (len === 0) return null;
    const ux = dx / len;
    const uy = dy / len;
    let tMin = -Infinity;
    let tMax = Infinity;
    const lo = { x: 0, y: 0 };
    const hi = { x: VIEW, y: height / scale };
    const slab = (p: number, d: number, a: number, b: number) => {
      if (Math.abs(d) < 1e-9) return p >= a && p <= b;
      const t1 = (a - p) / d;
      const t2 = (b - p) / d;
      tMin = Math.max(tMin, Math.min(t1, t2));
      tMax = Math.min(tMax, Math.max(t1, t2));
      return tMax >= tMin;
    };
    if (!slab(o.p.x, ux, lo.x, hi.x)) return null;
    if (!slab(o.p.y, uy, lo.y, hi.y)) return null;
    if (o.span === 'ray') tMin = Math.max(tMin, 0);
    if (o.span === 'segment') {
      tMin = Math.max(tMin, 0);
      tMax = Math.min(tMax, len);
    }
    if (tMax < tMin) return null;
    return [
      { x: o.p.x + ux * tMin, y: o.p.y + uy * tMin },
      { x: o.p.x + ux * tMax, y: o.p.y + uy * tMax }
    ];
  }

  function labelFor(id: string): string | undefined {
    const s = [...setup, ...steps].find((st) => st.id === id);
    return s && 'label' in s ? s.label : undefined;
  }

  let renderList = $derived.by(() => {
    const out: Drawable[] = [];
    const push = (id: string, o: GeomObj, role: Drawable['role']) => {
      if (isCircle(o)) {
        out.push({ id, kind: 'circle', role, d: '', cx: X(o.center.x), cy: Y(o.center.y), r: o.r * scale });
      } else if (isLine(o)) {
        const e = lineEndpoints(o);
        if (e) out.push({ id, kind: 'line', role, d: `M ${X(e[0].x)} ${Y(e[0].y)} L ${X(e[1].x)} ${Y(e[1].y)}` });
      } else if (isPoint(o)) {
        out.push({ id, kind: 'point', role, d: '', cx: X(o.x), cy: Y(o.y), label: labelFor(id) });
      }
    };

    if (overlayWorld) {
      for (const s of overlay ?? []) {
        const o = overlayWorld.objects.get(s.id);
        if (o) push(`sol_${s.id}`, o, 'solution');
      }
    }
    for (const s of setup) {
      const o = world.objects.get(s.id);
      if (o) push(s.id, o, 'given');
    }
    for (const s of steps) {
      const o = world.objects.get(s.id);
      if (o) push(s.id, o, marks.includes(s.id) ? 'answer' : 'aux');
    }
    return out;
  });

  let lines = $derived(renderList.filter((d) => d.kind === 'line'));
  let circles = $derived(renderList.filter((d) => d.kind === 'circle'));
  let points = $derived(renderList.filter((d) => d.kind === 'point'));

  /** Preview of the object the tool is about to make. */
  let preview = $derived.by(() => {
    if (!hoverPt || pending.length === 0 || readonly) return null;
    const a = world.objects.get(pending[0]);
    if (!isPoint(a)) return null;
    if (tool === 'circle') {
      return { kind: 'circle' as const, cx: X(a.x), cy: Y(a.y), r: dist(a, hoverPt) * scale };
    }
    if (tool === 'compass' && pending.length === 2) {
      const b = world.objects.get(pending[1]);
      if (!isPoint(b)) return null;
      return { kind: 'circle' as const, cx: X(a.x), cy: Y(a.y), r: dist(b, hoverPt) * scale };
    }
    if (tool === 'line' || tool === 'segment') {
      return { kind: 'line' as const, x1: X(a.x), y1: Y(a.y), x2: X(hoverPt.x), y2: Y(hoverPt.y) };
    }
    return null;
  });

  const TOOL_LABEL: Record<ActiveTool, string> = {
    drag: 'Move a given',
    pick: 'Mark a point',
    line: 'Straightedge',
    segment: 'Segment',
    circle: 'Compass',
    compass: 'Rigid compass',
    mark: 'Mark answer'
  };

  let available = $derived.by<ActiveTool[]>(() => {
    const out: ActiveTool[] = ['drag', 'pick'];
    if (tools.includes('line')) out.push('line', 'segment');
    if (tools.includes('circle')) out.push('circle');
    if (tools.includes('compass')) out.push('compass');
    if (markCount > 1) out.push('mark');
    return out;
  });

  let hint = $derived.by(() => {
    if (readonly) return 'Locked.';
    if (tool === 'drag') return 'Drag a green given and watch your construction follow. If it comes apart, it was never a construction.';
    if (tool === 'pick')
      return tools.includes('point')
        ? 'Click a crossing to mark it. You may also place one freely chosen point on empty paper.'
        : 'Click where two drawn objects cross to mark that point.';
    if (tool === 'mark') return `Click the ${markCount} objects that are your answer.`;
    if (pending.length === 0) {
      return tool === 'circle'
        ? 'Click the centre, then a point for the rim to pass through.'
        : tool === 'compass'
          ? 'Click the centre, then the two points whose distance sets the radius.'
          : 'Click two points.';
    }
    if (tool === 'compass') return pending.length === 1 ? 'Now the first radius point.' : 'Now the second radius point.';
    return tool === 'circle' ? 'Now a point on the rim.' : 'Now the second point.';
  });
</script>

<div class="table-wrap">
  <div class="toolbar">
    {#each available as t (t)}
      <button
        type="button"
        class="tool"
        class:active={tool === t}
        disabled={readonly}
        onclick={() => {
          tool = t;
          pending = [];
        }}
      >
        {TOOL_LABEL[t]}
      </button>
    {/each}
    <span class="spacer"></span>
    <button type="button" class="tool ghost" onclick={shake} title="Nudge the givens">Shake</button>
    {#if hasMoved}
      <button type="button" class="tool ghost" onclick={resetGivens}>Restore</button>
    {/if}
    <button type="button" class="tool ghost" disabled={readonly || steps.length === 0} onclick={undo}>Undo</button>
    <button type="button" class="tool ghost" disabled={readonly || steps.length === 0} onclick={clearAll}>Clear</button>
  </div>

  <!-- The viewBox must fill the element exactly: pointer positions are
       derived from the element's bounding box, so any letterboxing would
       silently shift every click. `preserveAspectRatio="none"` is wrong
       here (it would shear circles), so instead the element is sized by
       width with height following the aspect ratio. -->
  <!-- The board is a drawing surface, which is what role="application"
       is for: it tells assistive technology that the arrow keys belong to
       this widget rather than to the reader. The two rules below are written
       for `<svg>` as decoration and do not fit a canvas the learner draws
       on; the keyboard path they exist to protect is implemented in
       `onBoardKeydown`. Same call SplitPane makes for the same reason. -->
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
  <svg
    bind:this={svgEl}
    class="board"
    viewBox="0 0 {width} {height}"
    style="aspect-ratio: {width} / {height}"
    role="application"
    tabindex="0"
    aria-label="Straightedge and compass canvas. Arrow keys move the cursor, Enter places or selects, Escape cancels."
    onkeydown={onBoardKeydown}
    onpointerdown={onPointerDown}
    onpointermove={onPointerMove}
    onpointerup={onPointerUp}
    onpointerleave={() => {
      hoverPt = null;
      dragId = null;
    }}
  >
    <rect x="0" y="0" width={width} height={height} class="paper" />

    {#each circles as c (c.id)}
      <circle cx={c.cx} cy={c.cy} r={c.r} class="obj {c.role}" />
    {/each}
    {#each lines as l (l.id)}
      <path d={l.d} class="obj {l.role}" />
    {/each}

    {#if preview}
      {#if preview.kind === 'circle'}
        <circle cx={preview.cx} cy={preview.cy} r={preview.r} class="preview" />
      {:else}
        <line x1={preview.x1} y1={preview.y1} x2={preview.x2} y2={preview.y2} class="preview" />
      {/if}
    {/if}

    {#each points as p (p.id)}
      <circle
        cx={p.cx}
        cy={p.cy}
        r={p.role === 'given' ? 5 : 4}
        class="pt {p.role}"
        class:pending={pending.includes(p.id)}
      />
      {#if p.label}
        <text x={(p.cx ?? 0) + 9} y={(p.cy ?? 0) - 9} class="pt-label">{p.label}</text>
      {/if}
    {/each}
  </svg>

  <div class="status">
    <span class="hint" role="status" aria-live="polite">{flash || hint}</span>
    <span class="count">{cost} step{cost === 1 ? '' : 's'}</span>
  </div>
</div>

<style>
  .table-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    align-items: center;
  }
  .spacer {
    flex: 1;
  }
  .tool {
    padding: 0.32rem 0.7rem;
    border-radius: 0.45rem;
    border: 1px solid rgb(var(--jc-line2));
    background: rgb(var(--jc-bg3));
    color: rgb(var(--jc-slate-300));
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
  }
  .tool:hover:not(:disabled) {
    background: rgb(var(--jc-bg4));
    color: rgb(var(--jc-slate-100));
  }
  .tool.active {
    background: rgb(var(--jc-sky-500) / 0.18);
    border-color: rgb(var(--jc-sky-400) / 0.5);
    color: rgb(var(--jc-sky-200));
  }
  .tool.ghost {
    background: transparent;
    color: rgb(var(--jc-slate-400));
  }
  .tool:disabled {
    opacity: 0.4;
    cursor: default;
  }

  .board {
    width: 100%;
    height: auto;
    border-radius: 0.6rem;
    border: 1px solid rgb(var(--jc-line2));
    touch-action: none;
    cursor: crosshair;
    display: block;
  }
  .paper {
    fill: rgb(var(--jc-bg2));
  }

  .obj {
    fill: none;
    stroke-linecap: round;
  }
  .obj.given {
    stroke: rgb(var(--jc-emerald-400));
    stroke-width: 2.2;
  }
  .obj.aux {
    stroke: rgb(var(--jc-sky-400) / 0.85);
    stroke-width: 1.6;
  }
  .obj.answer {
    stroke: rgb(var(--jc-amber-400));
    stroke-width: 2.8;
  }
  .obj.solution {
    stroke: rgb(var(--jc-violet-400) / 0.7);
    stroke-width: 1.6;
    stroke-dasharray: 6 5;
  }

  .preview {
    fill: none;
    stroke: rgb(var(--jc-slate-400) / 0.6);
    stroke-width: 1.3;
    stroke-dasharray: 4 4;
  }

  .pt {
    stroke: rgb(var(--jc-bg1));
    stroke-width: 1.5;
  }
  .pt.given {
    fill: rgb(var(--jc-emerald-400));
  }
  .pt.aux {
    fill: rgb(var(--jc-sky-300));
  }
  .pt.answer {
    fill: rgb(var(--jc-amber-400));
  }
  .pt.solution {
    fill: rgb(var(--jc-violet-400) / 0.7);
  }
  .pt.pending {
    stroke: rgb(var(--jc-amber-300));
    stroke-width: 2.5;
  }
  .pt-label {
    fill: rgb(var(--jc-slate-200));
    font-size: 13px;
    font-weight: 600;
    user-select: none;
  }

  .status {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    font-size: 0.82rem;
    color: rgb(var(--jc-slate-400));
  }
  .count {
    font-variant-numeric: tabular-nums;
    color: rgb(var(--jc-slate-300));
    font-weight: 600;
  }
</style>
