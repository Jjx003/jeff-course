/**
 * Static SVG diagrams for geometry course text, plus the ```geom fence
 * parser that puts them inline in Markdown.
 *
 * A geometry course that keeps its figures somewhere else is the failure
 * this whole track is a reaction to, so the fence is deliberately cheap to
 * write: one directive per line, the same vocabulary the drafting table
 * uses for real constructions. Anything you can pose as a task you can also
 * draw in a paragraph.
 *
 *     ```geom
 *     size 520 300
 *     point A 20 60
 *     point B 100 60
 *     circle c1 A B
 *     circle c2 B A
 *     meet C c1 c2 0
 *     seg A B
 *     seg A C
 *     seg B C
 *     tick A B
 *     tick A C
 *     tick B C
 *     caption Elements I.1: the equilateral triangle on a given segment.
 *     ```
 *
 * Colours resolve through the app's `--jc-*` theme tokens, so diagrams
 * follow midnight/ember/forest/paper like everything else.
 */

import {
  type Circle,
  type GeomObj,
  type Line,
  type Pt,
  type Step,
  dist,
  evaluate,
  isCircle,
  isLine,
  isPoint
} from './kernel.ts';

// -- Style ---------------------------------------------------------------

export type Role = 'ink' | 'given' | 'aux' | 'accent' | 'error' | 'ghost';

const ROLE_COLOR: Record<Role, string> = {
  ink: 'rgb(var(--jc-slate-200))',
  given: 'rgb(var(--jc-emerald-400))',
  aux: 'rgb(var(--jc-sky-400) / 0.75)',
  accent: 'rgb(var(--jc-amber-400))',
  error: 'rgb(var(--jc-rose-400))',
  ghost: 'rgb(var(--jc-slate-500) / 0.45)'
};

const ROLE_WIDTH: Record<Role, number> = {
  ink: 1.9,
  given: 2.2,
  aux: 1.2,
  accent: 2.6,
  error: 2.2,
  ghost: 1.1
};

// -- Drawables -----------------------------------------------------------

interface Drawn {
  id: string;
  role: Role;
  dashed: boolean;
  hidden: boolean;
  /** Label text drawn next to the object, if any. */
  label?: string;
  /** Label placement around a point. */
  place?: 'above' | 'below' | 'left' | 'right' | 'above-left' | 'above-right' | 'below-left' | 'below-right';
}

interface Decoration {
  kind: 'tick' | 'angle' | 'right' | 'arrow' | 'note' | 'poly' | 'dim' | 'ellipse';
  args: string[];
  text?: string;
  role: Role;
  /** Tick count for congruence marks; ring index for angle arcs. */
  n?: number;
}

export interface DiagramSpec {
  steps: Step[];
  drawn: Map<string, Drawn>;
  decorations: Decoration[];
  width: number;
  height: number;
  caption?: string;
  view?: { x: number; y: number; w: number; h: number };
  /** Flip the y axis so authored coordinates read like school graph paper. */
  yUp: boolean;
}

// -- Fence parsing -------------------------------------------------------

export interface FenceError {
  error: string;
  line?: number;
}

/**
 * Parse a ```geom fence body. The grammar is line-oriented and forgiving:
 * blank lines and `#` comments are skipped, unknown directives are an error
 * (silence there costs more than it saves when a figure quietly loses a
 * line).
 */
export function parseGeomFence(source: string): DiagramSpec | FenceError {
  const spec: DiagramSpec = {
    steps: [],
    drawn: new Map(),
    decorations: [],
    width: 520,
    height: 320,
    yUp: true
  };

  const lines = source.split(/\r?\n/);
  const ensure = (id: string): Drawn => {
    let d = spec.drawn.get(id);
    if (!d) {
      d = { id, role: 'ink', dashed: false, hidden: false };
      spec.drawn.set(id, d);
    }
    return d;
  };

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('#')) continue;
    const parts = raw.split(/\s+/);
    const verb = parts[0].toLowerCase();
    const a = parts.slice(1);
    const fail = (msg: string): FenceError => ({ error: msg, line: i + 1 });

    switch (verb) {
      case 'size': {
        const w = Number(a[0]);
        const h = Number(a[1]);
        if (!isFinite(w) || !isFinite(h)) return fail('size needs two numbers');
        spec.width = w;
        spec.height = h;
        break;
      }
      case 'view': {
        const [x, y, w, h] = a.map(Number);
        if ([x, y, w, h].some((v) => !isFinite(v))) return fail('view needs four numbers');
        spec.view = { x, y, w, h };
        break;
      }
      case 'ydown':
        spec.yUp = false;
        break;
      case 'caption':
        spec.caption = a.join(' ');
        break;

      case 'point': {
        const [id, x, y] = [a[0], Number(a[1]), Number(a[2])];
        if (!id || !isFinite(x) || !isFinite(y)) return fail('point needs: point <id> <x> <y>');
        spec.steps.push({ kind: 'free', id, x, y });
        ensure(id).label = a[3] ?? id;
        break;
      }
      case 'line':
      case 'seg':
      case 'ray': {
        // Either `seg A B` (auto id) or `seg id A B`.
        let id: string;
        let p: string;
        let q: string;
        if (a.length >= 3 && !spec.drawn.has(a[0]) && !spec.steps.some((s) => s.id === a[0])) {
          [id, p, q] = [a[0], a[1], a[2]];
        } else {
          [p, q] = [a[0], a[1]];
          id = `${verb}_${p}${q}`;
        }
        if (!p || !q) return fail(`${verb} needs two point ids`);
        spec.steps.push({
          kind: 'line',
          id,
          a: p,
          b: q,
          span: verb === 'seg' ? 'segment' : verb === 'ray' ? 'ray' : 'line'
        });
        ensure(id);
        break;
      }
      case 'circle': {
        const [id, center, through] = a;
        if (!id || !center || !through) return fail('circle needs: circle <id> <center> <through>');
        spec.steps.push({ kind: 'circle', id, center, through });
        ensure(id).role = 'aux';
        break;
      }
      case 'compass': {
        const [id, center, from, to] = a;
        if (!id || !center || !from || !to) return fail('compass needs: compass <id> <center> <from> <to>');
        spec.steps.push({ kind: 'compass', id, center, from, to });
        ensure(id).role = 'aux';
        break;
      }
      case 'meet': {
        const [id, u, v] = a;
        const branch = a[3] === undefined ? 0 : Number(a[3]);
        if (!id || !u || !v || (branch !== 0 && branch !== 1)) {
          return fail('meet needs: meet <id> <objA> <objB> [0|1]');
        }
        spec.steps.push({ kind: 'intersect', id, of: [u, v], branch: branch as 0 | 1 });
        ensure(id).label = id;
        break;
      }

      // Styling
      case 'given':
      case 'aux':
      case 'accent':
      case 'error':
      case 'ghost':
      case 'ink':
        for (const id of a) ensure(id).role = verb as Role;
        break;
      case 'dashed':
        for (const id of a) ensure(id).dashed = true;
        break;
      case 'hide':
        for (const id of a) ensure(id).hidden = true;
        break;
      case 'nolabel':
        for (const id of a) ensure(id).label = undefined;
        break;
      case 'label': {
        const [id, ...rest] = a;
        if (!id) return fail('label needs an id');
        const d = ensure(id);
        const placements = [
          'above',
          'below',
          'left',
          'right',
          'above-left',
          'above-right',
          'below-left',
          'below-right'
        ];
        if (rest.length && placements.includes(rest[rest.length - 1])) {
          d.place = rest.pop() as Drawn['place'];
        }
        if (rest.length) d.label = rest.join(' ');
        break;
      }

      // Decorations
      case 'tick':
        spec.decorations.push({ kind: 'tick', args: [a[0], a[1]], role: 'ink', n: Number(a[2]) || 1 });
        break;
      case 'angle':
        spec.decorations.push({
          kind: 'angle',
          args: [a[0], a[1], a[2]],
          role: 'accent',
          n: Number(a[3]) || 1,
          text: a.slice(4).join(' ') || undefined
        });
        break;
      case 'right':
        spec.decorations.push({ kind: 'right', args: [a[0], a[1], a[2]], role: 'ink' });
        break;
      case 'arrow':
        spec.decorations.push({ kind: 'arrow', args: [a[0], a[1]], role: 'accent' });
        break;
      case 'poly':
        spec.decorations.push({ kind: 'poly', args: a, role: 'accent' });
        break;
      case 'ellipse': {
        // ellipse <centre> <end of major axis> <degree 0..90>
        // The kernel has no ellipse - it is not constructible with the two
        // tools, so it has no business being a step. But a course about
        // circles in perspective has to be able to draw one, and a figure
        // that draws a foreshortened circle as a straight chord teaches the
        // error it is warning against.
        const deg = Number(a[2]);
        if (!a[0] || !a[1] || !isFinite(deg) || deg < 0 || deg > 90) {
          return fail('ellipse needs: ellipse <centre> <major-axis end> <degree 0-90>');
        }
        spec.decorations.push({
          kind: 'ellipse',
          args: [a[0], a[1]],
          role: 'accent',
          n: deg,
          text: a.slice(3).join(' ') || undefined
        });
        break;
      }
      case 'dim':
        spec.decorations.push({
          kind: 'dim',
          args: [a[0], a[1]],
          role: 'ghost',
          text: a.slice(2).join(' ') || undefined
        });
        break;
      case 'note': {
        const x = Number(a[0]);
        const y = Number(a[1]);
        if (!isFinite(x) || !isFinite(y)) return fail('note needs: note <x> <y> <text>');
        spec.decorations.push({ kind: 'note', args: [a[0], a[1]], role: 'ghost', text: a.slice(2).join(' ') });
        break;
      }

      default:
        return fail(`unknown directive "${parts[0]}"`);
    }
  }

  if (spec.steps.length === 0) return { error: 'empty diagram' };
  return spec;
}

// -- Rendering -----------------------------------------------------------

export function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function fmt(n: number): string {
  return Number.isInteger(n) ? String(n) : n.toFixed(2);
}

/** Clip an infinite line (or ray) to the view box, with a small overhang. */
function clipLine(l: Line, box: { x: number; y: number; w: number; h: number }): [Pt, Pt] | null {
  const dx = l.q.x - l.p.x;
  const dy = l.q.y - l.p.y;
  const len = Math.hypot(dx, dy);
  if (len === 0) return null;
  const ux = dx / len;
  const uy = dy / len;
  // Parameter range that keeps the point inside the box.
  let tMin = -Infinity;
  let tMax = Infinity;
  const slab = (p: number, d: number, lo: number, hi: number): boolean => {
    if (Math.abs(d) < 1e-12) return p >= lo && p <= hi;
    const t1 = (lo - p) / d;
    const t2 = (hi - p) / d;
    tMin = Math.max(tMin, Math.min(t1, t2));
    tMax = Math.min(tMax, Math.max(t1, t2));
    return tMax >= tMin;
  };
  if (!slab(l.p.x, ux, box.x, box.x + box.w)) return null;
  if (!slab(l.p.y, uy, box.y, box.y + box.h)) return null;
  if (l.span === 'ray') tMin = Math.max(tMin, 0);
  if (l.span === 'segment') {
    tMin = Math.max(tMin, 0);
    tMax = Math.min(tMax, len);
  }
  if (tMax < tMin) return null;
  return [
    { x: l.p.x + ux * tMin, y: l.p.y + uy * tMin },
    { x: l.p.x + ux * tMax, y: l.p.y + uy * tMax }
  ];
}

/** Bounding box of everything worth showing, with padding. */
function autoView(objects: Map<string, GeomObj>, spec: DiagramSpec) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const add = (x: number, y: number) => {
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  };
  for (const [id, o] of objects) {
    if (spec.drawn.get(id)?.hidden) continue;
    if (isPoint(o)) add(o.x, o.y);
    else if (isCircle(o)) {
      add(o.center.x - o.r, o.center.y - o.r);
      add(o.center.x + o.r, o.center.y + o.r);
    } else if (isLine(o) && o.span === 'segment') {
      add(o.p.x, o.p.y);
      add(o.q.x, o.q.y);
    }
  }
  if (!isFinite(minX)) return { x: 0, y: 0, w: 100, h: 100 };
  const padX = Math.max((maxX - minX) * 0.12, 6);
  const padY = Math.max((maxY - minY) * 0.12, 6);
  return { x: minX - padX, y: minY - padY, w: maxX - minX + padX * 2, h: maxY - minY + padY * 2 };
}

const PLACE_OFFSET: Record<NonNullable<Drawn['place']>, [number, number, string]> = {
  above: [0, -1, 'middle'],
  below: [0, 1.25, 'middle'],
  left: [-1, 0.3, 'end'],
  right: [1, 0.3, 'start'],
  'above-left': [-0.8, -0.8, 'end'],
  'above-right': [0.8, -0.8, 'start'],
  'below-left': [-0.8, 1.05, 'end'],
  'below-right': [0.8, 1.05, 'start']
};

/**
 * Render a parsed spec to standalone SVG markup.
 *
 * The SVG carries its own `<style>` so it survives being dropped into any
 * container, and every stroke resolves a theme token rather than a literal
 * colour.
 */
export function renderDiagram(spec: DiagramSpec): string {
  const ev = evaluate({ steps: spec.steps });
  const objects = ev.objects;
  const box = spec.view ?? autoView(objects, spec);

  // World -> SVG. The y flip makes authored coordinates behave like graph
  // paper instead of screen pixels, which is what a geometry author expects.
  const sx = spec.width / box.w;
  const sy = spec.height / box.h;
  const s = Math.min(sx, sy);
  const offX = (spec.width - box.w * s) / 2;
  const offY = (spec.height - box.h * s) / 2;
  const X = (x: number) => offX + (x - box.x) * s;
  const Y = (y: number) =>
    spec.yUp ? spec.height - offY - (y - box.y) * s : offY + (y - box.y) * s;
  const P = (p: Pt) => `${fmt(X(p.x))},${fmt(Y(p.y))}`;

  const out: string[] = [];
  const stroke = (role: Role, dashed: boolean, extra = '') =>
    `stroke="${ROLE_COLOR[role]}" stroke-width="${ROLE_WIDTH[role]}" fill="none" ` +
    `stroke-linecap="round"${dashed ? ' stroke-dasharray="5 4"' : ''}${extra ? ' ' + extra : ''}`;

  // Pass 1: circles and lines, so points land on top of them.
  for (const step of spec.steps) {
    const d = spec.drawn.get(step.id);
    if (!d || d.hidden) continue;
    const o = objects.get(step.id);
    if (!o) continue;

    if (isCircle(o)) {
      out.push(
        `<circle cx="${fmt(X(o.center.x))}" cy="${fmt(Y(o.center.y))}" r="${fmt(o.r * s)}" ${stroke(d.role, d.dashed)} />`
      );
    } else if (isLine(o)) {
      const seg = clipLine(o, box);
      if (seg) {
        out.push(`<line x1="${fmt(X(seg[0].x))}" y1="${fmt(Y(seg[0].y))}" x2="${fmt(X(seg[1].x))}" y2="${fmt(Y(seg[1].y))}" ${stroke(d.role, d.dashed)} />`);
      }
    }
  }

  // Pass 2: decorations sit under the point dots but over the strokes.
  for (const dec of spec.decorations) {
    out.push(...renderDecoration(dec, objects, X, Y, P, s));
  }

  // Pass 3: points and labels.
  for (const step of spec.steps) {
    const d = spec.drawn.get(step.id);
    if (!d || d.hidden) continue;
    const o = objects.get(step.id);
    if (!isPoint(o)) continue;
    const role = d.role === 'ink' && step.kind === 'free' ? 'given' : d.role;
    out.push(
      `<circle cx="${fmt(X(o.x))}" cy="${fmt(Y(o.y))}" r="3.6" fill="${ROLE_COLOR[role]}" stroke="rgb(var(--jc-bg1))" stroke-width="1.4" />`
    );
    if (d.label) {
      const [dx, dy, anchor] = PLACE_OFFSET[d.place ?? 'above-right'];
      out.push(
        `<text x="${fmt(X(o.x) + dx * 11)}" y="${fmt(Y(o.y) + dy * 13)}" text-anchor="${anchor}" class="gd-label">${esc(d.label)}</text>`
      );
    }
  }

  const caption = spec.caption
    ? `<figcaption class="geom-caption">${esc(spec.caption)}</figcaption>`
    : '';

  return (
    `<figure class="geom-diagram">` +
    `<svg viewBox="0 0 ${spec.width} ${spec.height}" width="${spec.width}" height="${spec.height}" ` +
    `role="img" xmlns="http://www.w3.org/2000/svg">` +
    `<style>.gd-label{font:600 13px ui-sans-serif,system-ui,sans-serif;fill:rgb(var(--jc-slate-200))}` +
    `.gd-note{font:500 12px ui-sans-serif,system-ui,sans-serif;fill:rgb(var(--jc-slate-400))}</style>` +
    out.join('') +
    `</svg>${caption}</figure>`
  );
}

function renderDecoration(
  dec: Decoration,
  objects: Map<string, GeomObj>,
  X: (x: number) => number,
  Y: (y: number) => number,
  P: (p: Pt) => string,
  s: number
): string[] {
  const pt = (id: string): Pt | null => {
    const o = objects.get(id);
    return isPoint(o) ? o : null;
  };
  const color = ROLE_COLOR[dec.role];
  const out: string[] = [];

  switch (dec.kind) {
    case 'tick': {
      const a = pt(dec.args[0]);
      const b = pt(dec.args[1]);
      if (!a || !b) break;
      const mx = X((a.x + b.x) / 2);
      const my = Y((a.y + b.y) / 2);
      // Perpendicular to the segment, in screen space.
      const dx = X(b.x) - X(a.x);
      const dy = Y(b.y) - Y(a.y);
      const len = Math.hypot(dx, dy) || 1;
      const nx = (-dy / len) * 5;
      const ny = (dx / len) * 5;
      const tx = (dx / len) * 3;
      const ty = (dy / len) * 3;
      const n = dec.n ?? 1;
      for (let k = 0; k < n; k++) {
        const shift = (k - (n - 1) / 2) * 4;
        const cx = mx + (dx / len) * shift;
        const cy = my + (dy / len) * shift;
        out.push(
          `<line x1="${fmt(cx - nx - tx)}" y1="${fmt(cy - ny - ty)}" x2="${fmt(cx + nx + tx)}" y2="${fmt(cy + ny + ty)}" stroke="${color}" stroke-width="1.7" stroke-linecap="round" />`
        );
      }
      break;
    }

    case 'angle': {
      const [a, v, b] = [pt(dec.args[0]), pt(dec.args[1]), pt(dec.args[2])];
      if (!a || !v || !b) break;
      const r = 20 + ((dec.n ?? 1) - 1) * 5;
      const ang = (p: Pt) => Math.atan2(Y(p.y) - Y(v.y), X(p.x) - X(v.x));
      let a1 = ang(a);
      let a2 = ang(b);
      let delta = a2 - a1;
      while (delta <= -Math.PI) delta += 2 * Math.PI;
      while (delta > Math.PI) delta -= 2 * Math.PI;
      const sweep = delta > 0 ? 1 : 0;
      const p1 = { x: X(v.x) + Math.cos(a1) * r, y: Y(v.y) + Math.sin(a1) * r };
      const p2 = { x: X(v.x) + Math.cos(a1 + delta) * r, y: Y(v.y) + Math.sin(a1 + delta) * r };
      out.push(
        `<path d="M ${fmt(p1.x)} ${fmt(p1.y)} A ${r} ${r} 0 0 ${sweep} ${fmt(p2.x)} ${fmt(p2.y)}" stroke="${color}" stroke-width="1.8" fill="none" />`
      );
      if (dec.text) {
        const mid = a1 + delta / 2;
        out.push(
          `<text x="${fmt(X(v.x) + Math.cos(mid) * (r + 13))}" y="${fmt(Y(v.y) + Math.sin(mid) * (r + 13) + 4)}" text-anchor="middle" class="gd-note">${esc(dec.text)}</text>`
        );
      }
      break;
    }

    case 'right': {
      const [a, v, b] = [pt(dec.args[0]), pt(dec.args[1]), pt(dec.args[2])];
      if (!a || !v || !b) break;
      const unit = (p: Pt) => {
        const dx = X(p.x) - X(v.x);
        const dy = Y(p.y) - Y(v.y);
        const l = Math.hypot(dx, dy) || 1;
        return { x: dx / l, y: dy / l };
      };
      const u = unit(a);
      const w = unit(b);
      const k = 13;
      const c = { x: X(v.x), y: Y(v.y) };
      out.push(
        `<path d="M ${fmt(c.x + u.x * k)} ${fmt(c.y + u.y * k)} L ${fmt(c.x + (u.x + w.x) * k)} ${fmt(c.y + (u.y + w.y) * k)} L ${fmt(c.x + w.x * k)} ${fmt(c.y + w.y * k)}" stroke="${color}" stroke-width="1.6" fill="none" />`
      );
      break;
    }

    case 'arrow': {
      const a = pt(dec.args[0]);
      const b = pt(dec.args[1]);
      if (!a || !b) break;
      const dx = X(b.x) - X(a.x);
      const dy = Y(b.y) - Y(a.y);
      const l = Math.hypot(dx, dy) || 1;
      const ux = dx / l;
      const uy = dy / l;
      const tip = { x: X(b.x) - ux * 4, y: Y(b.y) - uy * 4 };
      out.push(
        `<line x1="${fmt(X(a.x))}" y1="${fmt(Y(a.y))}" x2="${fmt(tip.x)}" y2="${fmt(tip.y)}" stroke="${color}" stroke-width="2" stroke-linecap="round" />`,
        `<path d="M ${fmt(tip.x)} ${fmt(tip.y)} L ${fmt(tip.x - ux * 9 - uy * 5)} ${fmt(tip.y - uy * 9 + ux * 5)} L ${fmt(tip.x - ux * 9 + uy * 5)} ${fmt(tip.y - uy * 9 - ux * 5)} Z" fill="${color}" />`
      );
      break;
    }

    case 'ellipse': {
      const c = pt(dec.args[0]);
      const m = pt(dec.args[1]);
      if (!c || !m) break;
      const semiMajor = Math.hypot(m.x - c.x, m.y - c.y) * s;
      const semiMinor = semiMajor * Math.sin(((dec.n ?? 45) * Math.PI) / 180);
      // Screen rotation: Y is flipped relative to world coordinates, so the
      // major-axis angle has to be measured in screen space, not world space.
      const angle = (Math.atan2(Y(m.y) - Y(c.y), X(m.x) - X(c.x)) * 180) / Math.PI;
      out.push(
        `<ellipse cx="${fmt(X(c.x))}" cy="${fmt(Y(c.y))}" rx="${fmt(semiMajor)}" ry="${fmt(semiMinor)}" ` +
          `transform="rotate(${fmt(angle)} ${fmt(X(c.x))} ${fmt(Y(c.y))})" fill="none" stroke="${color}" stroke-width="2" />`
      );
      break;
    }

    case 'poly': {
      const ps = dec.args.map(pt);
      if (ps.some((p) => !p)) break;
      const d = (ps as Pt[]).map((p, i) => `${i === 0 ? 'M' : 'L'} ${P(p)}`).join(' ');
      out.push(`<path d="${d} Z" fill="${ROLE_COLOR[dec.role]}" fill-opacity="0.13" stroke="none" />`);
      break;
    }

    case 'dim': {
      const a = pt(dec.args[0]);
      const b = pt(dec.args[1]);
      if (!a || !b) break;
      out.push(
        `<line x1="${fmt(X(a.x))}" y1="${fmt(Y(a.y))}" x2="${fmt(X(b.x))}" y2="${fmt(Y(b.y))}" stroke="${color}" stroke-width="1.2" stroke-dasharray="3 3" />`
      );
      if (dec.text) {
        out.push(
          `<text x="${fmt((X(a.x) + X(b.x)) / 2)}" y="${fmt((Y(a.y) + Y(b.y)) / 2 - 6)}" text-anchor="middle" class="gd-note">${esc(dec.text)}</text>`
        );
      }
      break;
    }

    case 'note': {
      out.push(
        `<text x="${fmt(X(Number(dec.args[0])))}" y="${fmt(Y(Number(dec.args[1])))}" class="gd-note">${esc(dec.text ?? '')}</text>`
      );
      break;
    }
  }
  return out;
}

/** Fence entry point used by `MarkdownRenderer.svelte`. */
export function renderGeomFenceHtml(source: string): { html: string } | FenceError {
  const spec = parseGeomFence(source);
  if ('error' in spec) return spec;
  try {
    return { html: renderDiagram(spec) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : 'diagram render failed' };
  }
}

/** Helper shared with the drafting table: distance in scene units. */
export { dist };
