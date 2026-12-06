/**
 * Content checker for the geometry tracks.
 *
 * The house rule is that no factual claim ships unverified, and in a
 * geometry course the claims are the figures and the constructions. So this
 * tool runs the *real* kernel over the *real* course content:
 *
 *   - every ```geom fence in every Markdown file, quiz, deck and game.yaml
 *     is parsed and rendered, and any step that degenerates is reported (a
 *     silently missing circle is the geometry equivalent of a typo that
 *     changes the answer);
 *   - every construction task's reference solution is run through the same
 *     perturbation grader the learner faces, so no task can ship whose own
 *     stated solution does not solve it;
 *   - every task's `par` is checked against what its solution actually
 *     costs, so the step target is never a guess.
 *
 * Run: node tools/geometry-course-check.ts [trackSlug ...]
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import yaml from 'js-yaml';

import { evaluate, isPoint, stepCost, type Step } from '../src/lib/geometry/kernel.ts';
import { parseGeomFence, renderDiagram } from '../src/lib/geometry/diagram.ts';
import { grade, type ConstructionTask } from '../src/lib/geometry/grader.ts';
import { GEOMETRY_DRILL_GENERATORS, generateGeometryPrompt } from '../src/lib/geometry/drills.ts';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const coursesDir = path.join(root, 'courses');

const only = process.argv.slice(2);
const problems: string[] = [];
let filesScanned = 0;
let fencesChecked = 0;
let tasksChecked = 0;
const assetsChecked = new Set<string>();

function fail(where: string, message: string): void {
  problems.push(`${where}: ${message}`);
}

function rel(p: string): string {
  return path.relative(root, p).replace(/\\/g, '/');
}

// -- Fence checking ------------------------------------------------------

const FENCE_RE = /```geom\r?\n([\s\S]*?)```/g;

function checkFenceSource(source: string, where: string): void {
  fencesChecked += 1;
  const spec = parseGeomFence(source);
  if ('error' in spec) {
    fail(where, `geom fence does not parse: ${spec.error}${spec.line ? ` (fence line ${spec.line})` : ''}`);
    return;
  }

  // A fence that parses can still be geometrically empty: two circles that
  // miss each other produce no intersection, and the figure quietly loses
  // the very point the paragraph is talking about.
  const ev = evaluate({ steps: spec.steps });
  if (ev.degenerate.length > 0) {
    const visible = ev.degenerate.filter((id) => !spec.drawn.get(id)?.hidden);
    if (visible.length > 0) {
      fail(where, `geom fence has steps that build nothing here: ${visible.join(', ')}`);
      return;
    }
  }

  // Styling directives (accent / error / hide / label / ...) that name an
  // object the fence never defines are silent no-ops at render time, so a
  // typo would quietly drop the emphasis the paragraph is relying on.
  const stepIds = new Set(spec.steps.map((s) => s.id));
  for (const id of spec.drawn.keys()) {
    if (!stepIds.has(id)) {
      fail(where, `geom fence styles unknown object "${id}"`);
    }
  }

  // Decorations must reference objects that exist, or the mark silently
  // vanishes from the figure.
  for (const dec of spec.decorations) {
    if (dec.kind === 'note') continue;
    for (const arg of dec.args) {
      if (arg === undefined) {
        fail(where, `geom fence has a "${dec.kind}" with a missing argument`);
        continue;
      }
      if (!ev.objects.has(arg)) {
        fail(where, `geom fence "${dec.kind}" references unknown object "${arg}"`);
      }
    }
  }

  try {
    const svg = renderDiagram(spec);
    if (!svg.includes('<svg')) fail(where, 'geom fence rendered nothing');
    // Literal colours would break the paper theme, which is the bug class
    // the whole token system exists to prevent.
    if (/#[0-9a-fA-F]{3,8}\b/.test(svg)) fail(where, 'geom fence rendered a literal colour instead of a theme token');
  } catch (err) {
    fail(where, `geom fence render threw: ${err instanceof Error ? err.message : String(err)}`);
  }
}

function checkFencesIn(text: string, where: string): void {
  // Figures are instructional content too. A valid construction cannot make
  // up for a missing worked-example plate in the preceding lesson.
  for (const match of text.matchAll(/!\[[^\]]*\]\((\/courses\/[^\s)]+)\)/g)) {
    const url = match[1];
    const asset = path.resolve(root, 'static', `.${url}`);
    const assetRoot = path.resolve(root, 'static', 'courses') + path.sep;
    if (!asset.startsWith(assetRoot) || !fs.existsSync(asset)) {
      fail(where, `missing or invalid bundled figure: ${url}`);
    } else {
      assetsChecked.add(url);
    }
  }
  FENCE_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = FENCE_RE.exec(text)) !== null) {
    checkFenceSource(m[1], where);
  }
}

// -- Construction checking ----------------------------------------------

/**
 * The drafting table's visible world rectangle. These mirror
 * `src/lib/components/DraftingTable.svelte`: `VIEW = 120` world units
 * across, a default `height` of 460 px, and `width = round(height * 1.35)`,
 * so the world height is 460 / (621 / 120), about 88.9 units (y points up).
 * Keep them in step if that component's sizing changes.
 */
const CANVAS_VIEW = 120;
const CANVAS_HEIGHT_PX = 460;
const CANVAS_W = CANVAS_VIEW;
const CANVAS_H = CANVAS_HEIGHT_PX / (Math.round(CANVAS_HEIGHT_PX * 1.35) / CANVAS_VIEW);
/** Clear space kept between a point and the canvas edge, in world units. */
const CANVAS_MARGIN = 3;

function checkOnCanvas(task: ConstructionTask, where: string): void {
  const setup = task.setup as Step[];
  const solution = task.solution as Step[];
  const ev = evaluate({ steps: [...setup, ...solution] });
  const outside: string[] = [];
  const consider = (s: Step, fromSolution: boolean) => {
    if (!fromSolution && !('label' in s && s.label)) return;
    const o = ev.objects.get(s.id);
    if (!isPoint(o)) return;
    if (
      o.x < CANVAS_MARGIN ||
      o.x > CANVAS_W - CANVAS_MARGIN ||
      o.y < CANVAS_MARGIN ||
      o.y > CANVAS_H - CANVAS_MARGIN
    ) {
      outside.push(`${s.id} (${o.x.toFixed(1)}, ${o.y.toFixed(1)})`);
    }
  };
  for (const s of setup) consider(s, false);
  for (const s of solution) consider(s, true);
  if (outside.length > 0) {
    fail(
      where,
      `points off the ${CANVAS_W} x ${CANVAS_H.toFixed(1)} canvas (margin ${CANVAS_MARGIN}): ${outside.join(', ')}`
    );
  }
}

function checkConstructionFile(filePath: string): void {
  let doc: { tasks?: unknown[] } | null = null;
  try {
    doc = yaml.load(fs.readFileSync(filePath, 'utf-8')) as { tasks?: unknown[] };
  } catch (err) {
    fail(rel(filePath), `invalid YAML (${err instanceof Error ? err.message : String(err)})`);
    return;
  }
  const tasks = (doc?.tasks ?? []) as ConstructionTask[];

  for (const task of tasks) {
    tasksChecked += 1;
    const where = `${rel(filePath)}:${task.id}`;

    if (!task.solution) {
      fail(where, 'no reference solution to verify');
      continue;
    }

    // 1. The givens must themselves be constructible as authored.
    const setupEval = evaluate({ steps: task.setup as Step[] });
    if (setupEval.degenerate.length > 0) {
      fail(where, `the task's own givens degenerate: ${setupEval.degenerate.join(', ')}`);
      continue;
    }

    // 2. The reference solution must pass the learner's grader, perturbation
    //    and all. This is the check that matters.
    // Across several salts, not just the default one. The server hands each
    // attempt a fresh perturbation set, so a reference solution that only
    // survives salt 0 would fail intermittently for learners - which is the
    // worst possible failure mode and exactly what this check exists to stop.
    const SALTS = [0, 1, 7, 1009, 65537, 2147483647];
    let result = grade(task, task.solution as Step[], task.solutionMarks ?? [], SALTS[0]);
    for (const salt of SALTS.slice(1)) {
      if (!result.passed) break;
      result = grade(task, task.solution as Step[], task.solutionMarks ?? [], salt);
    }
    if (!result.passed) {
      fail(where, `reference solution fails its own grader: ${result.message}`);
      continue;
    }

    // 3. Par must match what the reference solution actually spends,
    //    otherwise "at par" praise is meaningless.
    const setupIds = new Set((task.setup as Step[]).map((s) => s.id));
    const actual = stepCost(task.solution as Step[], setupIds);
    if (task.par === undefined) {
      fail(where, `no par set; the reference solution costs ${actual} steps`);
    } else if (task.par !== actual) {
      fail(where, `par is ${task.par} but the reference solution costs ${actual} steps`);
    }

    // 3b. The drafting table has no pan or zoom, so a construction whose
    //     crossings land off the canvas cannot be drawn at all: the learner
    //     never sees the point the next step needs. Every point the reference
    //     solution creates must sit inside the canvas with a margin, and so
    //     must every labelled given. Unlabelled setup points are exempt on
    //     purpose - placing scaffolding off the canvas is how a task keeps
    //     helper construction (a parallel, a midpoint) from being drawn.
    checkOnCanvas(task, where);

    // 4. Tool restrictions must admit the reference solution (the grader
    //    already enforces this, but the message is clearer here).
    if (task.tools && task.tools.length === 0) {
      fail(where, 'tools list is empty, so nothing can be drawn');
    }

    // 5. A prompt with no hints is fine; a hint array with blanks is not.
    (task.hints ?? []).forEach((h, i) => {
      if (typeof h !== 'string' || h.trim() === '') fail(where, `hint ${i + 1} is empty`);
    });

    // 6. Anything the prompt/proof draws must itself be a valid figure.
    checkFencesIn(task.prompt ?? '', `${where} (prompt)`);
    if (task.proof) checkFencesIn(task.proof, `${where} (proof)`);
    for (const h of task.hints ?? []) checkFencesIn(h, `${where} (hint)`);
  }
}

// -- YAML text harvesting ------------------------------------------------

/** Pull every string out of a YAML document so fences anywhere get checked. */
function harvestStrings(node: unknown, out: string[]): void {
  if (typeof node === 'string') {
    out.push(node);
  } else if (Array.isArray(node)) {
    for (const item of node) harvestStrings(item, out);
  } else if (node && typeof node === 'object') {
    for (const value of Object.values(node)) harvestStrings(value, out);
  }
}

function checkYamlFences(filePath: string): void {
  let doc: unknown;
  try {
    doc = yaml.load(fs.readFileSync(filePath, 'utf-8'));
  } catch {
    return; // structural validity is the pack validator's job
  }
  const strings: string[] = [];
  harvestStrings(doc, strings);
  for (const s of strings) {
    checkFencesIn(s, rel(filePath));
  }
}

/**
 * A geometry game scenario's figure is a bare fence body rather than a
 * fenced block, so it needs checking directly.
 */
function checkGameFigures(filePath: string): void {
  let doc: { variant?: string; scenarios?: { id?: string; setup?: { geom?: string }; learn?: { show?: { geom?: string } }[] }[] } | null = null;
  try {
    doc = yaml.load(fs.readFileSync(filePath, 'utf-8')) as typeof doc;
  } catch {
    return;
  }
  if (doc?.variant !== 'geometry') return;
  for (const scenario of doc.scenarios ?? []) {
    const base = `${rel(filePath)}:${scenario.id ?? '?'}`;
    if (typeof scenario.setup?.geom !== 'string') {
      fail(base, 'geometry scenario has no setup.geom figure');
      continue;
    }
    checkFenceSource(scenario.setup.geom, base);
    // Each learn step's overlay is appended to the figure, so check the
    // combination the learner will actually see.
    (scenario.learn ?? []).forEach((step, i) => {
      const extra = step?.show?.geom;
      if (typeof extra !== 'string' || extra.trim() === '') return;
      checkFenceSource(`${scenario.setup!.geom}\n${extra}`, `${base} (learn step ${i + 1})`);
    });
  }
}

/** Geometry drill items must name a generator that exists and produces work. */
function checkDrillGenerators(filePath: string): void {
  let doc: { items?: { id?: string; kind?: string; generator?: string; options?: Record<string, unknown> }[] } | null = null;
  try {
    doc = yaml.load(fs.readFileSync(filePath, 'utf-8')) as typeof doc;
  } catch {
    return;
  }
  for (const item of doc?.items ?? []) {
    if (item.kind !== 'geometry') continue;
    const where = `${rel(filePath)}:${item.id ?? '?'}`;
    if (!item.generator || !GEOMETRY_DRILL_GENERATORS.includes(item.generator)) {
      fail(where, `unknown geometry generator "${item.generator ?? ''}"`);
      continue;
    }
    // Generators randomize, so sample several times: a bug that only shows
    // on one branch of a pick() would otherwise slip through.
    for (let i = 0; i < 40; i++) {
      const p = generateGeometryPrompt(item.generator, item.options ?? {});
      if (!p.prompt || !p.explanation) {
        fail(where, 'generator produced an empty prompt or explanation');
        break;
      }
      if (p.answerKind === 'numeric' && !Number.isFinite(p.correctNumber)) {
        fail(where, 'numeric generator produced a non-finite answer');
        break;
      }
      if (p.answerKind === 'choice' && (!p.choices?.length || p.correctIndex === undefined || !p.choices[p.correctIndex])) {
        fail(where, 'choice generator produced no valid correct option');
        break;
      }
      if (p.answerKind === 'point' && (!p.correctPoint || !Number.isFinite(p.correctPoint.x))) {
        fail(where, 'point generator produced no valid target point');
        break;
      }
      if (p.figure && !p.figure.svg.trim()) {
        fail(where, 'generator produced an empty figure');
        break;
      }
    }
  }
}

// -- Walk ----------------------------------------------------------------

function walk(dir: string): void {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full);
      continue;
    }
    if (entry.name.endsWith('.md')) {
      filesScanned += 1;
      checkFencesIn(fs.readFileSync(full, 'utf-8'), rel(full));
    } else if (entry.name === 'construction.yaml') {
      filesScanned += 1;
      checkConstructionFile(full);
    } else if (entry.name === 'game.yaml') {
      filesScanned += 1;
      checkGameFigures(full);
      checkYamlFences(full);
    } else if (entry.name === 'drill.yaml') {
      filesScanned += 1;
      checkDrillGenerators(full);
      checkYamlFences(full);
    } else if (entry.name.endsWith('.yaml')) {
      filesScanned += 1;
      checkYamlFences(full);
    }
  }
}

const tracks = fs
  .readdirSync(coursesDir, { withFileTypes: true })
  .filter((e) => e.isDirectory())
  .map((e) => e.name)
  .filter((name) => (only.length > 0 ? only.includes(name) : name.startsWith('geometry')));

if (tracks.length === 0) {
  console.log('No geometry tracks found. Nothing to check.');
  process.exit(0);
}

for (const track of tracks) {
  walk(path.join(coursesDir, track));
}

if (problems.length > 0) {
  console.log(`${problems.length} problem(s) found:\n`);
  for (const p of problems) console.log(`  - ${p}`);
  process.exit(1);
}

console.log(
  `All geometry content checks passed (${filesScanned} files, ${tracks.length} track(s), ` +
    `${fencesChecked} inline figures, ${assetsChecked.size} bundled figures, ${tasksChecked} constructions).`
);
