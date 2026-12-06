/**
 * Self-check for the geometry kernel and the perturbation grader.
 *
 * Runs classical straightedge-and-compass constructions through the same
 * grader the drafting table uses, and - just as importantly - runs several
 * *fakes* through it to confirm they are rejected. A grader that accepts
 * everything is worse than none, so the cheat cases below are the real test.
 *
 * Run directly with Node 23+ (type stripping):
 *   node tools/geometry-selfcheck.ts
 */

import { type GeomObj, type Step, evaluate, dist, isPoint, isLine } from '../src/lib/geometry/kernel.ts';
import { holds } from '../src/lib/geometry/predicates.ts';
import { type ConstructionTask, grade } from '../src/lib/geometry/grader.ts';
import { parseGeomFence, renderDiagram } from '../src/lib/geometry/diagram.ts';

let failures = 0;
let checks = 0;

function check(name: string, cond: boolean, detail = ''): void {
  checks += 1;
  if (cond) {
    console.log(`  ok   ${name}`);
  } else {
    failures += 1;
    console.log(`  FAIL ${name}${detail ? ' :: ' + detail : ''}`);
  }
}

function section(title: string): void {
  console.log(`\n${title}`);
}

// -- Shared setups -------------------------------------------------------

const segmentAB: Step[] = [
  { kind: 'free', id: 'A', x: 20, y: 40, label: 'A' },
  { kind: 'free', id: 'B', x: 80, y: 40, label: 'B' },
  { kind: 'line', id: 'AB', a: 'A', b: 'B', span: 'segment' }
];

const angleAVB: Step[] = [
  { kind: 'free', id: 'V', x: 30, y: 25, label: 'V' },
  { kind: 'free', id: 'A', x: 90, y: 35, label: 'A' },
  { kind: 'free', id: 'B', x: 55, y: 80, label: 'B' },
  { kind: 'line', id: 'VA', a: 'V', b: 'A', span: 'ray' },
  { kind: 'line', id: 'VB', a: 'V', b: 'B', span: 'ray' }
];

// -- Kernel sanity -------------------------------------------------------

section('Kernel');

{
  const ev = evaluate({
    steps: [
      { kind: 'free', id: 'A', x: 0, y: 0 },
      { kind: 'free', id: 'B', x: 10, y: 0 },
      { kind: 'circle', id: 'c1', center: 'A', through: 'B' },
      { kind: 'circle', id: 'c2', center: 'B', through: 'A' },
      { kind: 'intersect', id: 'C', of: ['c1', 'c2'], branch: 0 },
      { kind: 'intersect', id: 'D', of: ['c1', 'c2'], branch: 1 }
    ]
  });
  const C = ev.objects.get('C');
  const D = ev.objects.get('D');
  check('circle-circle meet produces two distinct points', isPoint(C) && isPoint(D) && dist(C, D) > 1);
  check(
    'I.1 vertex is equidistant from both ends',
    isPoint(C) && Math.abs(dist(C, { x: 0, y: 0 }) - 10) < 1e-9 && Math.abs(dist(C, { x: 10, y: 0 }) - 10) < 1e-9
  );
  check('branch 0 is the left solution (continuous ordering)', isPoint(C) && C.y > 0);
}

{
  // Branch stability: nudge a defining point and confirm branch 0 does not
  // jump to the other solution. This is the property the grader rests on.
  const steps: Step[] = [
    { kind: 'free', id: 'A', x: 0, y: 0 },
    { kind: 'free', id: 'B', x: 10, y: 0 },
    { kind: 'circle', id: 'c1', center: 'A', through: 'B' },
    { kind: 'circle', id: 'c2', center: 'B', through: 'A' },
    { kind: 'intersect', id: 'C', of: ['c1', 'c2'], branch: 0 }
  ];
  let stable = true;
  for (let i = 0; i < 200; i++) {
    const over = new Map([
      ['A', { x: Math.random() * 4 - 2, y: Math.random() * 4 - 2 }],
      ['B', { x: 10 + Math.random() * 4 - 2, y: Math.random() * 4 - 2 }]
    ]);
    const C = evaluate({ steps }, over).objects.get('C');
    if (!isPoint(C) || C.y <= 0) stable = false;
  }
  check('branch selection is stable under jitter', stable);
}

{
  const ev = evaluate({
    steps: [
      { kind: 'free', id: 'A', x: 0, y: 0 },
      { kind: 'free', id: 'B', x: 10, y: 0 },
      { kind: 'circle', id: 'c1', center: 'A', through: 'B' },
      { kind: 'free', id: 'P', x: 100, y: 100 },
      { kind: 'circle', id: 'far', center: 'P', through: 'A' },
      { kind: 'free', id: 'Q', x: 400, y: 400 },
      { kind: 'circle', id: 'tiny', center: 'Q', through: 'P' },
      { kind: 'intersect', id: 'X', of: ['c1', 'tiny'] }
    ]
  });
  check('non-meeting circles degrade instead of throwing', ev.degenerate.includes('X'));
}

// -- Classical constructions, graded ------------------------------------

section('Constructions that should pass');

const equilateral: ConstructionTask = {
  id: 'selfcheck-i1',
  title: 'I.1',
  prompt: 'Build an equilateral triangle on AB.',
  setup: segmentAB,
  par: 3,
  goal: {
    find: 'point',
    where: [
      { is: 'equalLength', args: ['$', 'A', 'A', 'B'] },
      { is: 'equalLength', args: ['$', 'B', 'A', 'B'] }
    ]
  },
  solution: [
    { kind: 'circle', id: 's1', center: 'A', through: 'B' },
    { kind: 'circle', id: 's2', center: 'B', through: 'A' },
    { kind: 'intersect', id: 'C', of: ['s1', 's2'], branch: 0 }
  ]
};
check('I.1 equilateral triangle passes', grade(equilateral, equilateral.solution!).passed);

const bisectSegment: ConstructionTask = {
  id: 'selfcheck-i10',
  title: 'I.10',
  prompt: 'Bisect AB.',
  setup: segmentAB,
  par: 3,
  goal: { find: 'point', where: [{ is: 'midpoint', args: ['$', 'A', 'B'] }] },
  solution: [
    { kind: 'circle', id: 's1', center: 'A', through: 'B' },
    { kind: 'circle', id: 's2', center: 'B', through: 'A' },
    { kind: 'intersect', id: 'P', of: ['s1', 's2'], branch: 0 },
    { kind: 'intersect', id: 'Q', of: ['s1', 's2'], branch: 1 },
    { kind: 'line', id: 'PQ', a: 'P', b: 'Q' },
    { kind: 'intersect', id: 'M', of: ['PQ', 'AB'] }
  ]
};
check('I.10 bisect a segment passes', grade(bisectSegment, bisectSegment.solution!).passed);

const bisectAngle: ConstructionTask = {
  id: 'selfcheck-i9',
  title: 'I.9',
  prompt: 'Bisect angle AVB.',
  setup: angleAVB,
  par: 4,
  goal: { find: 'line', where: [{ is: 'bisectsAngle', args: ['$', 'A', 'V', 'B'] }] },
  solution: [
    { kind: 'circle', id: 's1', center: 'V', through: 'B' },
    { kind: 'intersect', id: 'P', of: ['s1', 'VA'], branch: 1 },
    { kind: 'intersect', id: 'Q', of: ['s1', 'VB'], branch: 1 },
    { kind: 'circle', id: 's2', center: 'P', through: 'Q' },
    { kind: 'circle', id: 's3', center: 'Q', through: 'P' },
    { kind: 'intersect', id: 'R', of: ['s2', 's3'], branch: 0 },
    { kind: 'line', id: 'bis', a: 'V', b: 'R' }
  ]
};
{
  const r = grade(bisectAngle, bisectAngle.solution!);
  check('I.9 bisect an angle passes', r.passed, r.message);
}

const perpFromPoint: ConstructionTask = {
  id: 'selfcheck-i12',
  title: 'I.12',
  prompt: 'Drop a perpendicular from P to line l.',
  setup: [
    { kind: 'free', id: 'A', x: 15, y: 30, label: 'A' },
    { kind: 'free', id: 'B', x: 90, y: 30, label: 'B' },
    { kind: 'line', id: 'l', a: 'A', b: 'B' },
    { kind: 'free', id: 'P', x: 55, y: 75, label: 'P' }
  ],
  par: 4,
  goal: {
    find: 'line',
    where: [
      { is: 'perpendicular', args: ['$', 'l'] },
      { is: 'through', args: ['$', 'P'] }
    ]
  },
  solution: [
    { kind: 'free', id: 'K', x: 30, y: 10, chosen: true },
    { kind: 'circle', id: 's1', center: 'P', through: 'K' },
    { kind: 'intersect', id: 'G', of: ['l', 's1'], branch: 0 },
    { kind: 'intersect', id: 'H', of: ['l', 's1'], branch: 1 },
    { kind: 'circle', id: 's2', center: 'G', through: 'H' },
    { kind: 'circle', id: 's3', center: 'H', through: 'G' },
    { kind: 'intersect', id: 'R', of: ['s2', 's3'], branch: 1 },
    { kind: 'line', id: 'perp', a: 'P', b: 'R' }
  ]
};
{
  const r = grade(perpFromPoint, perpFromPoint.solution!);
  check('I.12 perpendicular from a point passes', r.passed, r.message);
}

const parallelThrough: ConstructionTask = {
  id: 'selfcheck-i31',
  title: 'I.31',
  prompt: 'Through P, draw a line parallel to l.',
  setup: [
    { kind: 'free', id: 'A', x: 15, y: 25, label: 'A' },
    { kind: 'free', id: 'B', x: 95, y: 25, label: 'B' },
    { kind: 'line', id: 'l', a: 'A', b: 'B' },
    { kind: 'free', id: 'P', x: 50, y: 70, label: 'P' }
  ],
  par: 5,
  goal: {
    find: 'line',
    where: [
      { is: 'parallel', args: ['$', 'l'] },
      { is: 'through', args: ['$', 'P'] }
    ]
  },
  // Parallelogram method: copy PA around to get a fourth vertex.
  solution: [
    { kind: 'line', id: 'PA', a: 'P', b: 'A' },
    { kind: 'circle', id: 's1', center: 'A', through: 'P' },
    { kind: 'intersect', id: 'Q', of: ['s1', 'l'], branch: 1 },
    { kind: 'compass', id: 's2', center: 'P', from: 'A', to: 'Q' },
    { kind: 'compass', id: 's3', center: 'Q', from: 'A', to: 'P' },
    { kind: 'intersect', id: 'R', of: ['s2', 's3'], branch: 0 },
    { kind: 'line', id: 'par', a: 'P', b: 'R' }
  ]
};
{
  const r = grade(parallelThrough, parallelThrough.solution!);
  check('I.31 parallel through a point passes', r.passed, r.message);
}

const hexagon: ConstructionTask = {
  id: 'selfcheck-hex',
  title: 'Hexagon',
  prompt: 'Inscribe a regular hexagon in the circle.',
  setup: [
    { kind: 'free', id: 'O', x: 50, y: 50, label: 'O' },
    { kind: 'free', id: 'P1', x: 80, y: 50, label: 'P' },
    { kind: 'circle', id: 'k', center: 'O', through: 'P1' }
  ],
  par: 5,
  goal: {
    find: 'point',
    count: 6,
    where: [{ is: 'regular', args: ['$1', '$2', '$3', '$4', '$5', '$6'] }]
  },
  // The radius steps round the circumference exactly six times.
  solution: [
    { kind: 'circle', id: 'a1', center: 'P1', through: 'O' },
    { kind: 'intersect', id: 'P2', of: ['a1', 'k'], branch: 0 },
    { kind: 'circle', id: 'a2', center: 'P2', through: 'O' },
    { kind: 'intersect', id: 'P3', of: ['a2', 'k'], branch: 0 },
    { kind: 'circle', id: 'a3', center: 'P3', through: 'O' },
    { kind: 'intersect', id: 'P4', of: ['a3', 'k'], branch: 0 },
    { kind: 'circle', id: 'a4', center: 'P4', through: 'O' },
    { kind: 'intersect', id: 'P5', of: ['a4', 'k'], branch: 0 },
    { kind: 'circle', id: 'a5', center: 'P5', through: 'O' },
    { kind: 'intersect', id: 'P6', of: ['a5', 'k'], branch: 0 }
  ],
  solutionMarks: ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']
};
{
  const r = grade(hexagon, hexagon.solution!, hexagon.solutionMarks);
  check('regular hexagon in a circle passes', r.passed, r.message);
}

// -- The cheat cases: these MUST fail -----------------------------------

section('Fakes that must be rejected');

{
  // The learner drops a free point exactly on the midpoint. It looks
  // perfect. It is not a construction.
  const eyeballed: Step[] = [{ kind: 'free', id: 'M', x: 50, y: 40 }];
  const r = grade(bisectSegment, eyeballed);
  check('eyeballed midpoint is rejected', !r.passed, r.message);
  check('  ... and is reported as unstable, not as wrong', r.reason === 'unstable', String(r.reason));
}

{
  // A subtler fake: a line through the eyeballed point, at roughly the
  // right angle. Still not a construction.
  const fake: Step[] = [
    { kind: 'free', id: 'M', x: 50, y: 40 },
    { kind: 'free', id: 'T', x: 50, y: 90 },
    { kind: 'line', id: 'fakeperp', a: 'M', b: 'T' }
  ];
  const perpTask: ConstructionTask = {
    ...bisectSegment,
    id: 'selfcheck-fakeperp',
    goal: {
      find: 'line',
      where: [
        { is: 'perpendicular', args: ['$', 'AB'] },
        { is: 'through', args: ['$', 'A'] }
      ]
    }
  };
  const r = grade(perpTask, fake);
  check('hand-placed perpendicular is rejected', !r.passed, r.message);
}

{
  // A real construction using a forbidden tool must be refused on those
  // grounds, with a message that says so.
  const restricted: ConstructionTask = { ...equilateral, id: 'selfcheck-tools', tools: ['line', 'intersect'] };
  const r = grade(restricted, equilateral.solution!);
  check('forbidden tool is refused', !r.passed && r.reason === 'illegal-tool', r.message);
}

{
  // An empty submission should say what is missing, not crash.
  const r = grade(equilateral, []);
  check('empty submission reports no witness', !r.passed && r.reason === 'no-witness', r.message);
}

{
  // A construction that solves a *different* problem must not pass by luck.
  const r = grade(bisectSegment, equilateral.solution!);
  check('I.1 does not accidentally satisfy I.10', !r.passed, r.message);
}

// Everything below is an attack on the *identifiers* rather than on the
// geometry: `steps` and `marks` both arrive from the client, and each of
// these passed the grader before the namespace checks were added.

{
  // Mark the same given three times. Three coincident points have three
  // equal sides, so an unguarded `equilateral` is true and stays true
  // under every jitter - a pass with zero steps.
  const triangle: ConstructionTask = {
    ...hexagon,
    id: 'selfcheck-tri-marks',
    goal: { find: 'point', count: 3, where: [{ is: 'equilateral', args: ['$1', '$2', '$3'] }] }
  };
  const r = grade(triangle, [], ['P1', 'P1', 'P1']);
  check('the same object marked repeatedly is rejected', !r.passed, r.message);
}

{
  // Every mark a given: nothing was constructed at all.
  const r = grade(hexagon, [], ['P1', 'O', 'P1', 'O', 'P1', 'O']);
  check('marking only givens is rejected', !r.passed, r.message);
}

{
  // Shadowing. `evaluate` is last-write-wins, so a learner step named `A`
  // redefines the given `A`. Collapse A, B and the answer onto one point
  // and midpoint(M, A, B) is true in every replay.
  const shadow: Step[] = [
    { kind: 'free', id: 'z1', x: 20, y: 80, chosen: true },
    { kind: 'free', id: 'z2', x: 70, y: 20, chosen: true },
    { kind: 'free', id: 'z3', x: 90, y: 85, chosen: true },
    { kind: 'line', id: 'L1', a: 'z1', b: 'z2' },
    { kind: 'line', id: 'L2', a: 'z1', b: 'z3' },
    { kind: 'intersect', id: 'A', of: ['L1', 'L2'], branch: 0 },
    { kind: 'intersect', id: 'B', of: ['L1', 'L2'], branch: 0 },
    { kind: 'intersect', id: 'M', of: ['L1', 'L2'], branch: 0 }
  ];
  const r = grade(bisectSegment, shadow, ['M']);
  check('a step that shadows a given is rejected', !r.passed, r.message);
  check('  ... and says so rather than failing on geometry', r.reason === 'malformed', String(r.reason));
}

{
  // Two steps with one name. Harmless on its own, but it makes every id
  // in the graph ambiguous, so it is refused outright.
  const dup: Step[] = [
    { kind: 'circle', id: 'c', center: 'A', through: 'B' },
    { kind: 'circle', id: 'c', center: 'B', through: 'A' }
  ];
  const r = grade(equilateral, dup);
  check('duplicate step ids are rejected', !r.passed && r.reason === 'malformed', r.message);
}

{
  // The external bisector is perpendicular to the true one. It is a real
  // construction, at par, and it is the wrong answer.
  const external: ConstructionTask = {
    id: 'selfcheck-bisect-angle',
    title: 'Bisect an angle',
    prompt: 'Bisect the angle at V.',
    setup: [
      { kind: 'free', id: 'V', x: 30, y: 30, label: 'V' },
      { kind: 'free', id: 'A', x: 85, y: 55, label: 'A' },
      { kind: 'free', id: 'B', x: 45, y: 85, label: 'B' },
      { kind: 'line', id: 'armA', a: 'V', b: 'A', span: 'ray' },
      { kind: 'line', id: 'armB', a: 'V', b: 'B', span: 'ray' }
    ],
    goal: { find: 'line', where: [{ is: 'bisectsAngle', args: ['$', 'A', 'V', 'B'] }] }
  };
  const good: Step[] = [
    { kind: 'circle', id: 'c', center: 'V', through: 'A' },
    { kind: 'intersect', id: 'X', of: ['armB', 'c'], branch: 1 },
    { kind: 'circle', id: 'cA', center: 'A', through: 'X' },
    { kind: 'circle', id: 'cX', center: 'X', through: 'A' },
    { kind: 'intersect', id: 'K', of: ['cA', 'cX'], branch: 0 },
    { kind: 'line', id: 'bis', a: 'V', b: 'K' }
  ];
  check('the true internal bisector passes', grade(external, good, ['bis']).passed, '');

  // Same construction, but the line taken square to the bisector at V.
  const wrong: Step[] = [
    ...good,
    { kind: 'circle', id: 'e1', center: 'V', through: 'K' },
    { kind: 'intersect', id: 'K2', of: ['e1', 'bis'], branch: 0 },
    { kind: 'circle', id: 'e2', center: 'K', through: 'K2' },
    { kind: 'circle', id: 'e3', center: 'K2', through: 'K' },
    { kind: 'intersect', id: 'E1', of: ['e2', 'e3'], branch: 0 },
    { kind: 'intersect', id: 'E2', of: ['e2', 'e3'], branch: 1 },
    { kind: 'line', id: 'ext', a: 'E1', b: 'E2' }
  ];
  const r = grade(external, wrong, ['ext']);
  check('the external bisector is rejected', !r.passed, r.message);
}

// -- Predicates that carry a task on their own ---------------------------

section('equalRatio');

{
  // |ab| / |cd| = |ef| / |gh|, scale-free and with no number named. It is
  // what states "these two uprights are the same height in the scene"
  // without knowing either height.
  const objects = new Map<string, GeomObj>([
    ['a', { kind: 'point', x: 0, y: 0 }],
    ['b', { kind: 'point', x: 0, y: 3 }],
    ['c', { kind: 'point', x: 0, y: 0 }],
    ['d', { kind: 'point', x: 0, y: 12 }],
    ['e', { kind: 'point', x: 50, y: 0 }],
    ['f', { kind: 'point', x: 50, y: 1 }],
    ['g', { kind: 'point', x: 50, y: 0 }],
    ['h', { kind: 'point', x: 50, y: 4 }],
    ['off', { kind: 'point', x: 50, y: 5 }],
    ['same', { kind: 'point', x: 0, y: 0 }]
  ]);
  const args = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
  check(
    '3:12 equals 1:4',
    holds({ is: 'equalRatio', args }, { objects }) === true,
    String(holds({ is: 'equalRatio', args }, { objects }))
  );
  const bad = ['a', 'b', 'c', 'd', 'e', 'off', 'g', 'h'];
  check(
    '3:12 does not equal 5:4',
    holds({ is: 'equalRatio', args: bad }, { objects }) === false,
    String(holds({ is: 'equalRatio', args: bad }, { objects }))
  );
  const zero = ['a', 'b', 'c', 'same', 'e', 'f', 'g', 'h'];
  check(
    'a zero denominator is unjudgeable, not false',
    holds({ is: 'equalRatio', args: zero }, { objects }) === null,
    String(holds({ is: 'equalRatio', args: zero }, { objects }))
  );
  check(
    'a short argument list is refused rather than thrown',
    holds({ is: 'equalRatio', args: ['a', 'b'] }, { objects }) === null,
    'threw or returned a verdict'
  );
}

// -- Step economy --------------------------------------------------------

section('Step economy');

{
  const r = grade(equilateral, equilateral.solution!);
  check('intersections are free; two circles cost two steps', r.steps === 2, `steps=${r.steps}`);
}

// -- Diagram fence -------------------------------------------------------

section('Diagram fence');

{
  const spec = parseGeomFence(`
size 400 260
point A 20 40
point B 80 40
circle c1 A B
circle c2 B A
meet C c1 c2 0
seg A B
seg A C
seg B C
tick A B
tick A C
tick B C
angle A C B
caption Elements I.1.
`);
  check('fence parses', !('error' in spec), 'error' in spec ? spec.error : '');
  if (!('error' in spec)) {
    const svg = renderDiagram(spec);
    check('fence renders an svg', svg.includes('<svg') && svg.includes('</svg>'));
    check('fence renders the caption', svg.includes('Elements I.1.'));
    check('fence uses theme tokens, never literal hex', !/#[0-9a-fA-F]{3,6}/.test(svg), svg.slice(0, 200));
    check('three circles/arcs and the triangle are drawn', (svg.match(/<circle/g) ?? []).length >= 5);
  }
}

{
  const bad = parseGeomFence('point A 1 2\nwiggle B 3 4');
  check('unknown directive is an error', 'error' in bad && /wiggle/.test(bad.error));
}

{
  const bad = parseGeomFence('');
  check('empty fence is an error', 'error' in bad);
}

// -- Summary -------------------------------------------------------------

console.log(`\n${checks - failures}/${checks} checks passed`);
if (failures > 0) {
  console.log(`${failures} FAILED`);
  process.exit(1);
}
