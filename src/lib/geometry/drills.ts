/**
 * drills.ts - eye-calibration drill generators for `kind: geometry` items.
 *
 * These train the half of geometry a proof cannot reach: judging an angle,
 * an ellipse, a ratio, or a convergence *by eye*, and finding out by how
 * much you were wrong. Artists already do this constantly and mostly
 * without feedback; a drill closes that loop in about four seconds.
 *
 * Every prompt is generated with a known-exact answer computed from the
 * same geometry that drew the figure, so the answer key can never drift
 * from the picture. Authors reference generators by id from drill.yaml:
 *
 *   items:
 *     - id: angles
 *       kind: geometry
 *       generator: angle_estimate
 *       weight: 2
 */

// -- Prompt shape --------------------------------------------------------

export interface GeomFigure {
  /** Inner SVG markup in the figure's own user space. */
  svg: string;
  /** viewBox: x, y, w, h. */
  view: [number, number, number, number];
}

export interface GeomDrillPrompt {
  /** Markdown prompt text. */
  prompt: string;
  figure?: GeomFigure;
  answerKind: 'choice' | 'numeric' | 'point';
  /** answerKind 'choice'. */
  choices?: string[];
  correctIndex?: number;
  /** answerKind 'numeric'. */
  correctNumber?: number;
  suffix?: string;
  /** Absolute slack on a numeric answer, in answer units. */
  tolerance?: number;
  /** answerKind 'point': where to tap, in figure user space. */
  correctPoint?: { x: number; y: number };
  /** Slack on a tapped point, in figure user-space units. */
  pointTolerance?: number;
  /** Markdown explanation shown after answering. */
  explanation: string;
  /** Extra SVG revealed over the figure with the explanation: the truth. */
  reveal?: string;
}

export interface Options {
  [key: string]: unknown;
}

// -- Drawing helpers -----------------------------------------------------

const INK = 'rgb(var(--jc-slate-200))';
const AUX = 'rgb(var(--jc-sky-400) / 0.8)';
const ACCENT = 'rgb(var(--jc-amber-400))';
const GOOD = 'rgb(var(--jc-emerald-400))';
const GHOST = 'rgb(var(--jc-slate-500) / 0.5)';

interface P {
  x: number;
  y: number;
}

const f = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(2));

function seg(a: P, b: P, color = INK, w = 2, dash = ''): string {
  return `<line x1="${f(a.x)}" y1="${f(a.y)}" x2="${f(b.x)}" y2="${f(b.y)}" stroke="${color}" stroke-width="${w}" stroke-linecap="round"${dash ? ` stroke-dasharray="${dash}"` : ''} />`;
}

function dot(p: P, color = ACCENT, r = 3.4): string {
  return `<circle cx="${f(p.x)}" cy="${f(p.y)}" r="${r}" fill="${color}" />`;
}

function poly(ps: P[], stroke = INK, w = 2, fill = 'none'): string {
  const d = ps.map((p, i) => `${i === 0 ? 'M' : 'L'} ${f(p.x)} ${f(p.y)}`).join(' ');
  return `<path d="${d} Z" stroke="${stroke}" stroke-width="${w}" fill="${fill}" stroke-linejoin="round" />`;
}

function ellipse(c: P, rx: number, ry: number, rot: number, stroke = INK, w = 2): string {
  return `<ellipse cx="${f(c.x)}" cy="${f(c.y)}" rx="${f(rx)}" ry="${f(ry)}" transform="rotate(${f(rot)} ${f(c.x)} ${f(c.y)})" stroke="${stroke}" stroke-width="${w}" fill="none" />`;
}

function label(p: P, text: string, color = INK, size = 13): string {
  return `<text x="${f(p.x)}" y="${f(p.y)}" fill="${color}" font-size="${size}" font-family="ui-sans-serif, system-ui, sans-serif" font-weight="600">${text}</text>`;
}

const rand = (lo: number, hi: number) => lo + Math.random() * (hi - lo);
const pick = <T,>(xs: T[]): T => xs[Math.floor(Math.random() * xs.length)];
const deg = (r: number) => (r * 180) / Math.PI;
const rad = (d: number) => (d * Math.PI) / 180;
const lerp = (a: P, b: P, t: number): P => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

function meet(a: P, b: P, c: P, d: P): P | null {
  const r = { x: b.x - a.x, y: b.y - a.y };
  const s = { x: d.x - c.x, y: d.y - c.y };
  const den = r.x * s.y - r.y * s.x;
  if (Math.abs(den) < 1e-9) return null;
  const t = ((c.x - a.x) * s.y - (c.y - a.y) * s.x) / den;
  return { x: a.x + r.x * t, y: a.y + r.y * t };
}

// -- Generators ----------------------------------------------------------

type Generator = (o: Options) => GeomDrillPrompt;

/** Estimate the angle between two rays. The bedrock calibration drill. */
const angle_estimate: Generator = () => {
  const target = Math.round(rand(12, 168));
  const base = rand(0, 360);
  const V: P = { x: 130, y: 110 };
  const L = 92;
  const A = { x: V.x + Math.cos(rad(base)) * L, y: V.y + Math.sin(rad(base)) * L };
  const B = { x: V.x + Math.cos(rad(base + target)) * L, y: V.y + Math.sin(rad(base + target)) * L };
  return {
    prompt: 'Estimate this angle, in degrees. No protractor, no tracing - look and commit.',
    figure: {
      view: [0, 0, 260, 220],
      svg: seg(V, A) + seg(V, B) + dot(V, ACCENT, 4)
    },
    answerKind: 'numeric',
    correctNumber: target,
    suffix: '°',
    tolerance: 7,
    explanation:
      `It is **${target}°**. Two anchors carry most of the work: 90° you already know, and 45° is the diagonal of a square. ` +
      'Compare against those anchors before naming a number, then use the revealed angle to check your estimate.',
    reveal:
      `<path d="M ${f(V.x + Math.cos(rad(base)) * 34)} ${f(V.y + Math.sin(rad(base)) * 34)} A 34 34 0 ${target > 180 ? 1 : 0} 1 ${f(V.x + Math.cos(rad(base + target)) * 34)} ${f(V.y + Math.sin(rad(base + target)) * 34)}" stroke="${GOOD}" stroke-width="2" fill="none" />` +
      label({ x: V.x + Math.cos(rad(base + target / 2)) * 52 - 12, y: V.y + Math.sin(rad(base + target / 2)) * 52 + 5 }, `${target}°`, GOOD)
  };
};

/** Estimate the slope of a single line against horizontal. */
const angle_to_horizontal: Generator = () => {
  const target = Math.round(rand(5, 85)) * (Math.random() < 0.5 ? 1 : -1);
  const A: P = { x: 40, y: 120 };
  const B: P = { x: A.x + Math.cos(rad(-target)) * 170, y: A.y + Math.sin(rad(-target)) * 170 };
  return {
    prompt:
      'How many degrees off horizontal is this line? Answer with the size of the tilt (0-90), ignoring which way it leans.',
    figure: {
      view: [0, 0, 260, 220],
      svg:
        seg({ x: 20, y: 120 }, { x: 240, y: 120 }, GHOST, 1.2, '4 4') +
        seg(A, B, INK, 2.4) +
        dot(A, ACCENT, 3.2)
    },
    answerKind: 'numeric',
    correctNumber: Math.abs(target),
    suffix: '°',
    tolerance: 7,
    explanation:
      `**${Math.abs(target)}° off horizontal.** This is the single most useful measurement in observational drawing: ` +
      'almost every "my drawing is subtly wrong" problem is a handful of edges whose tilts are each off by ten degrees. ' +
      'Hold your pencil horizontal against the subject and compare - that is exactly this judgement, made on purpose.'
  };
};

/**
 * Judge ellipse openness using the orthographic convention b/a = sin(t).
 * This is not a recovery of a circle's spatial tilt in general perspective.
 */
const ellipse_degree: Generator = () => {
  const degree = pick([10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80]);
  const major = 78;
  const minor = major * Math.sin(rad(degree));
  const rot = rand(-35, 35);
  const c: P = { x: 130, y: 110 };
  return {
    prompt:
      'Estimate this ellipse\'s **degree** using the orthographic convention: minor/major = sin(degree). (0° is edge-on; 90° is a circle.)',
    figure: {
      view: [0, 0, 260, 220],
      svg: ellipse(c, major, minor, rot, INK, 2.4)
    },
    answerKind: 'numeric',
    correctNumber: degree,
    suffix: '°',
    tolerance: 8,
    explanation:
      `A **${degree}° ellipse**: its minor axis is ${(minor / major).toFixed(2)} of its major axis, and ` +
      `$\\sin ${degree}° = ${Math.sin(rad(degree)).toFixed(2)}$. **Minor ÷ major = sin(degree)** defines this exercise. ` +
      'It describes a projected circle exactly under orthographic viewing. In perspective, estimate openness from observation ' +
      'or construct the circle in its projected square; this ratio alone does not recover its spatial tilt.',
    reveal:
      seg(
        { x: c.x - Math.cos(rad(rot)) * major, y: c.y - Math.sin(rad(rot)) * major },
        { x: c.x + Math.cos(rad(rot)) * major, y: c.y + Math.sin(rad(rot)) * major },
        GOOD,
        1.6,
        '5 4'
      ) +
      seg(
        { x: c.x + Math.sin(rad(rot)) * minor, y: c.y - Math.cos(rad(rot)) * minor },
        { x: c.x - Math.sin(rad(rot)) * minor, y: c.y + Math.cos(rad(rot)) * minor },
        ACCENT,
        1.6,
        '5 4'
      )
  };
};

/** Tap the point that divides a segment in a named ratio. */
const divide_segment: Generator = () => {
  const ratios: [number, number][] = [
    [1, 2],
    [1, 3],
    [2, 3],
    [1, 4],
    [3, 4],
    [2, 5],
    [3, 5],
    [1, 5]
  ];
  const [num, den] = pick(ratios);
  const t = num / den;
  const A: P = { x: 26, y: rand(60, 160) };
  const B: P = { x: 234, y: rand(60, 160) };
  const answer = lerp(A, B, t);
  return {
    prompt: `Tap the point **${num}/${den} of the way** from the marked end to the far end.`,
    figure: {
      view: [0, 0, 260, 220],
      svg: seg(A, B, INK, 2.6) + dot(A, ACCENT, 5) + dot(B, GHOST, 4)
    },
    answerKind: 'point',
    correctPoint: answer,
    pointTolerance: 11,
    explanation:
      `${num}/${den} lands here. Compare your estimate with the halfway point and the revealed answer. ` +
      'For an exact paper division, use equal steps on an auxiliary ray and parallel transfer lines.',
    reveal: dot(answer, GOOD, 6) + seg(A, answer, GOOD, 2.4)
  };
};

/**
 * Tap the vanishing point of three receding edges. Deliberately placed off
 * the drawn convergence so the learner has to extend the lines mentally.
 */
const vanishing_point: Generator = () => {
  const vp: P = { x: rand(200, 330), y: rand(70, 150) };
  const startX = rand(20, 45);
  const ys = [rand(30, 70), rand(90, 130), rand(150, 190)];
  const lines = ys
    .map((y) => {
      const a: P = { x: startX, y };
      // Stop well short of the vanishing point.
      const b = lerp(a, vp, rand(0.42, 0.6));
      return seg(a, b, INK, 2.2);
    })
    .join('');
  return {
    prompt: 'These three edges recede to one vanishing point. Tap where it is.',
    figure: { view: [0, 0, 360, 220], svg: lines },
    answerKind: 'point',
    correctPoint: vp,
    pointTolerance: 26,
    explanation:
      'Two lines already fix the point; the third is your check. When a drawing "feels off" but every edge looks plausible on its own, ' +
      'this is usually why - the edges converge to two or three nearby points instead of one, and the eye reads the object as gently bent.',
    reveal:
      ys.map((y) => seg({ x: startX, y }, vp, GOOD, 1.2, '4 4')).join('') + dot(vp, GOOD, 6)
  };
};

/**
 * The perspective midpoint. The centre of a receding plane is *not* the
 * visual midpoint of its edge - it is where the diagonals cross. This is
 * the single most useful construction in practical perspective, and the
 * drill makes the gap between the two answers visible.
 */
const perspective_midpoint: Generator = () => {
  const vp: P = { x: rand(150, 210), y: 100 };
  const nearX = rand(35, 55);
  const nearTop: P = { x: nearX, y: rand(30, 45) };
  const nearBot: P = { x: nearX, y: rand(160, 178) };
  const t = rand(0.45, 0.62);
  const farTop = lerp(nearTop, vp, t);
  const farBot = lerp(nearBot, vp, t);
  const centre = meet(nearTop, farBot, nearBot, farTop)!;
  // The scene-midpoint of the top edge sits above the diagonal crossing.
  const answer = meet(farTop, nearTop, centre, { x: centre.x, y: centre.y - 50 })!;
  const visual = lerp(nearTop, farTop, 0.5);
  return {
    prompt:
      'This wall recedes to the right. Tap the point on its **top edge** that lies halfway along the wall *in the scene* - the point that would be the midpoint if you walked up to it.',
    figure: {
      view: [0, 0, 260, 220],
      svg:
        poly([nearTop, farTop, farBot, nearBot], INK, 2.2, 'rgb(var(--jc-slate-500) / 0.10)') +
        seg({ x: 10, y: 100 }, { x: 250, y: 100 }, GHOST, 1, '5 5')
    },
    answerKind: 'point',
    correctPoint: answer,
    pointTolerance: 13,
    explanation:
      'Cross the wall\'s diagonals to locate its projected centre, then draw a vertical through that centre to the **top edge**. ' +
      `The edge point is about ${Math.abs(answer.x - visual.x).toFixed(0)} diagram units toward the far end from the flat midpoint. ` +
      'This works for the rectangular wall shown, whose verticals stay parallel. Use it for window divisions and fence bays; ' +
      'a curved face does not satisfy the same rectangular-plane assumption.',
    reveal:
      seg(nearTop, farBot, AUX, 1.3, '4 4') +
      seg(nearBot, farTop, AUX, 1.3, '4 4') +
      seg(centre, answer, GOOD, 1.6) +
      dot(answer, GOOD, 6) +
      dot(visual, 'rgb(var(--jc-rose-400))', 4.5) +
      label({ x: visual.x - 42, y: visual.y - 10 }, 'flat midpoint', 'rgb(var(--jc-rose-400))', 11)
  };
};

/** Which of two segments is longer? Calibration against optical illusions. */
const compare_lengths: Generator = () => {
  const baseLen = rand(70, 110);
  const diff = pick([0, 0.04, 0.08, 0.14]) * baseLen;
  const longerIsA = Math.random() < 0.5;
  const lenA = baseLen + (longerIsA ? diff : 0);
  const lenB = baseLen + (longerIsA ? 0 : diff);
  const style = pick(['muller', 'vertical', 'plain']);

  const aStart: P = { x: 40, y: 70 };
  const bStart: P = { x: 40, y: 150 };
  let svg = '';
  if (style === 'vertical') {
    // The vertical-horizontal illusion: uprights read as longer.
    svg =
      seg(aStart, { x: aStart.x + lenA, y: aStart.y }, INK, 2.4) +
      seg({ x: 190, y: 190 }, { x: 190, y: 190 - lenB }, INK, 2.4) +
      label({ x: aStart.x - 16, y: aStart.y + 5 }, 'A') +
      label({ x: 196, y: 190 - lenB / 2 }, 'B');
  } else {
    // Fin direction alone decides which way the wedge opens, and that is
    // what the illusion turns on: A gets >--< and B gets <-->.
    const arrow = (p: P, dir: number) =>
      seg(p, { x: p.x + dir * 9, y: p.y - 9 }, INK, 2) + seg(p, { x: p.x + dir * 9, y: p.y + 9 }, INK, 2);
    const aEnd = { x: aStart.x + lenA, y: aStart.y };
    const bEnd = { x: bStart.x + lenB, y: bStart.y };
    svg =
      seg(aStart, aEnd, INK, 2.4) +
      seg(bStart, bEnd, INK, 2.4) +
      label({ x: aStart.x - 16, y: aStart.y + 5 }, 'A') +
      label({ x: bStart.x - 16, y: bStart.y + 5 }, 'B');
    if (style === 'muller') {
      svg +=
        arrow(aStart, 1) + arrow(aEnd, -1) + arrow(bStart, -1) + arrow(bEnd, 1);
    }
  }

  const same = diff === 0;
  return {
    prompt: 'Which segment is longer, A or B?',
    figure: { view: [0, 0, 300, 220], svg },
    answerKind: 'choice',
    choices: ['A', 'B', 'They are the same'],
    correctIndex: same ? 2 : longerIsA ? 0 : 1,
    explanation: same
      ? 'They are **exactly the same length**. ' +
        (style === 'muller'
          ? 'The arrowheads are the Müller-Lyer illusion doing its work: outward fins make a line read shorter, inward fins longer.'
          : style === 'vertical'
            ? 'Orientation can influence apparent length. Check the endpoints rather than assuming the upright is longer.'
            : 'No trick here; your eye was simply uncertain.') +
        ' Measurements help check whether context influenced your estimate.'
      : `**${longerIsA ? 'A' : 'B'}** is longer, by about ${Math.round((diff / baseLen) * 100)}%. ` +
        'Compare endpoints and use the feedback to learn which differences you can reliably see.',
  };
};

/** Is this box drawn with consistent convergence? */
const box_consistency: Generator = () => {
  const broken = Math.random() < 0.5;
  const vpL: P = { x: -260, y: 105 };
  const vpR: P = { x: 520, y: 105 };
  const frontTop: P = { x: 130, y: 62 };
  const frontBot: P = { x: 130, y: 168 };
  const towards = (from: P, vp: P, t: number) => lerp(from, vp, t);
  const tL = 0.17;
  const tR = 0.16;
  const leftTop = towards(frontTop, vpL, tL);
  const leftBot = towards(frontBot, vpL, tL);
  // The broken variant sends the right face's top edge to a different point.
  const rightTop = towards(frontTop, broken ? { x: 520, y: 175 } : vpR, tR);
  const rightBot = towards(frontBot, vpR, tR);
  const svg =
    poly([frontTop, { x: frontTop.x, y: frontBot.y }, frontBot, frontTop], INK, 0) +
    seg(frontTop, frontBot, INK, 2.4) +
    seg(frontTop, leftTop, INK, 2.2) +
    seg(frontBot, leftBot, INK, 2.2) +
    seg(leftTop, leftBot, INK, 2.2) +
    seg(frontTop, rightTop, INK, 2.2) +
    seg(frontBot, rightBot, INK, 2.2) +
    seg(rightTop, rightBot, INK, 2.2);
  return {
    prompt: 'This upright box uses a level view: vertical edges stay vertical. Is its perspective consistent?',
    figure: { view: [0, 0, 300, 230], svg },
    answerKind: 'choice',
    choices: ['Consistent', 'The right-hand face is wrong', 'The left-hand face is wrong'],
    correctIndex: broken ? 1 : 0,
    explanation: broken
      ? 'The right-hand face is wrong for this level view: its far upright tilts, while the other uprights stay vertical. ' +
        'Its top and bottom also meet away from the horizon fixed by the left face. Extend both pairs and compare their meeting heights; ' +
        'two straight edges alone always have at most one intersection.'
      : 'Consistent: each face sends its top and bottom edges to a single vanishing point on the horizon, and both faces share that horizon.'
  };
};

/** Tap the centre of a drawn circle - harder than it sounds under rotation. */
const circle_centre: Generator = () => {
  const c: P = { x: rand(90, 170), y: rand(80, 140) };
  const r = rand(48, 76);
  return {
    prompt: 'Tap the centre of this circle.',
    figure: {
      view: [0, 0, 260, 220],
      svg: `<circle cx="${f(c.x)}" cy="${f(c.y)}" r="${f(r)}" stroke="${INK}" stroke-width="2.4" fill="none" />`
    },
    answerKind: 'point',
    correctPoint: c,
    pointTolerance: 9,
    explanation:
      'Your eye finds a circle\'s centre well, because it can average the whole rim at once. ' +
      'Hold on to that feeling: it is the same judgement that places the pupil in an iris and the hub in a wheel, ' +
      'and it collapses the moment the circle turns into an ellipse - which is why the next drill exists.',
    reveal: dot(c, GOOD, 6) + `<circle cx="${f(c.x)}" cy="${f(c.y)}" r="${f(r)}" stroke="${GOOD}" stroke-width="1" fill="none" stroke-dasharray="3 4" />`
  };
};

/**
 * Orthographic right-cylinder exercise. Its projected circular ends have
 * minor axes parallel to the projected cylinder axis. General perspective
 * does not preserve this alignment.
 */
const cylinder_axis: Generator = () => {
  const tilt = rand(-40, 40);
  const degree = pick([20, 30, 40, 50]);
  const major = 56;
  const minor = major * Math.sin(rad(degree));
  const top: P = { x: 130, y: 80 };
  const len = 74;
  const axisDir = { x: Math.sin(rad(tilt)), y: Math.cos(rad(tilt)) };
  const bottom: P = { x: top.x + axisDir.x * len, y: top.y + axisDir.y * len };
  // The major axis of a correctly drawn ellipse is square to the axis,
  // which on screen (y down) means an angle of -tilt.
  const rot = -tilt;
  const wrongRot = rot + pick([25, -25, 40, -40]);
  const showWrong = Math.random() < 0.5;
  const usedRot = showWrong ? wrongRot : rot;
  // The walls are offset along the ellipses' own major direction, so the
  // silhouette meets each ellipse at its widest point either way.
  const perp = { x: Math.cos(rad(usedRot)), y: Math.sin(rad(usedRot)) };
  const svg =
    ellipse(top, major, minor, usedRot, INK, 2.2) +
    ellipse(bottom, major, minor, usedRot, INK, 2.2) +
    seg(
      { x: top.x - perp.x * major, y: top.y - perp.y * major },
      { x: bottom.x - perp.x * major, y: bottom.y - perp.y * major },
      INK,
      2.2
    ) +
    seg(
      { x: top.x + perp.x * major, y: top.y + perp.y * major },
      { x: bottom.x + perp.x * major, y: bottom.y + perp.y * major },
      INK,
      2.2
    );
  return {
    prompt: 'This is an **orthographic right cylinder** (parallel viewing rays). Are its circular ends aligned with its axis?',
    figure: { view: [0, 0, 260, 230], svg },
    answerKind: 'choice',
    choices: ['It reads as solid', 'The ellipses are tilted wrongly for this axis'],
    correctIndex: showWrong ? 1 : 0,
    explanation: showWrong
      ? '**Misaligned for this orthographic model.** Each ellipse\'s minor axis must follow the projected cylinder axis. ' +
        'Here they are skewed, and the eye reads the ends as sliced at an angle rather than cut square.'
      : '**Aligned for this orthographic model.** The minor axes follow the cylinder axis, and the parallel walls touch the rims. ' +
        'Use this as a simplified drawing check. In general perspective, project the enclosing squares or check the observed tangencies; ' +
        'the projected cylinder axis need not be an ellipse\'s minor axis.',
    reveal: seg(top, bottom, ACCENT, 1.6, '5 4')
  };
};

/** How many head-heights tall is this figure? */
const head_count: Generator = () => {
  const heads = pick([6, 6.5, 7, 7.5, 8, 8.5]);
  const headH = 22;
  const total = headH * heads;
  const topY = 24;
  const cx = 130;
  const hw = headH * 0.36;
  // A deliberately plain silhouette: this drill is about proportion only.
  const shoulders = topY + headH * 1.3;
  const hip = topY + total * 0.52;
  const svg =
    `<ellipse cx="${f(cx)}" cy="${f(topY + headH / 2)}" rx="${f(hw)}" ry="${f(headH / 2)}" fill="${GHOST}" />` +
    poly(
      [
        { x: cx - headH * 0.95, y: shoulders },
        { x: cx + headH * 0.95, y: shoulders },
        { x: cx + headH * 0.62, y: hip },
        { x: cx - headH * 0.62, y: hip }
      ],
      'none',
      0,
      GHOST
    ) +
    poly(
      [
        { x: cx - headH * 0.6, y: hip },
        { x: cx - headH * 0.12, y: hip },
        { x: cx - headH * 0.2, y: topY + total },
        { x: cx - headH * 0.62, y: topY + total }
      ],
      'none',
      0,
      GHOST
    ) +
    poly(
      [
        { x: cx + headH * 0.12, y: hip },
        { x: cx + headH * 0.6, y: hip },
        { x: cx + headH * 0.62, y: topY + total },
        { x: cx + headH * 0.2, y: topY + total }
      ],
      'none',
      0,
      GHOST
    );
  return {
    prompt: 'How many head-heights tall is this figure? (Half-heads allowed.)',
    figure: { view: [0, 0, 260, 250], svg },
    answerKind: 'numeric',
    correctNumber: heads,
    suffix: ' heads',
    tolerance: 0.55,
    explanation:
      `**${heads} heads.** Real adults average roughly 7 to 7.5; classical figure canons stretch to 8, and heroic or fashion figures to 8.5 or 9. ` +
      'Measuring in heads is just similar triangles with a convenient unit - the unit travels with the subject, so it survives any viewing distance.',
    reveal: Array.from({ length: Math.ceil(heads) }, (_, i) =>
      seg({ x: 40, y: topY + i * headH }, { x: 220, y: topY + i * headH }, AUX, 0.9, '3 4')
    ).join('')
  };
};

/** What fraction of the long bar is the short one? */
const proportion_ratio: Generator = () => {
  const frac = pick([0.25, 0.33, 0.4, 0.5, 0.6, 0.67, 0.75, 0.8]);
  const longLen = rand(140, 200);
  const shortLen = longLen * frac;
  const y1 = 80;
  const y2 = 140;
  return {
    prompt: 'The short bar is what fraction of the long bar? Answer as a percentage.',
    figure: {
      view: [0, 0, 260, 220],
      svg:
        seg({ x: 30, y: y1 }, { x: 30 + longLen, y: y1 }, INK, 6) +
        seg({ x: 30, y: y2 }, { x: 30 + shortLen, y: y2 }, ACCENT, 6)
    },
    answerKind: 'numeric',
    correctNumber: Math.round(frac * 100),
    suffix: '%',
    tolerance: 9,
    explanation:
      `**${Math.round(frac * 100)}%.** Ratio judgement is more reliable than length judgement - which is why sight-size measuring compares ` +
      'everything against one chosen unit in the subject instead of trying to judge distances outright.'
  };
};

// -- Registry ------------------------------------------------------------

const GENERATORS: Record<string, Generator> = {
  angle_estimate,
  angle_to_horizontal,
  ellipse_degree,
  divide_segment,
  vanishing_point,
  perspective_midpoint,
  compare_lengths,
  box_consistency,
  circle_centre,
  cylinder_axis,
  head_count,
  proportion_ratio
};

export const GEOMETRY_DRILL_GENERATORS = Object.keys(GENERATORS);

export function generateGeometryPrompt(generator: string, options: Options = {}): GeomDrillPrompt {
  const fn = GENERATORS[generator];
  if (!fn) {
    return {
      prompt: `Unknown geometry drill generator \`${generator}\`.`,
      answerKind: 'choice',
      choices: ['OK'],
      correctIndex: 0,
      explanation: `Available: ${GEOMETRY_DRILL_GENERATORS.join(', ')}`
    };
  }
  return fn(options);
}
