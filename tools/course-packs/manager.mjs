#!/usr/bin/env node
// @ts-nocheck

import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import yaml from 'js-yaml';

const cwd = process.cwd();
const manifestPath = process.env.COURSE_PACKS_MANIFEST ?? path.join(cwd, 'data', 'course-packs.yaml');
const repoDir = process.env.COURSE_PACKS_DIR ?? path.join(cwd, 'data', 'course-packs', 'repos');

const MODULE_TYPES = new Set(['coding', 'reading', 'quiz', 'test', 'drill', 'flashcards', 'game', 'construction']);
const LANGUAGES = new Set(['python', 'cpp']);
const DIFFICULTIES = new Set(['beginner', 'intermediate', 'advanced']);
const QUESTION_TYPES = new Set(['multiple_choice', 'true_false', 'parametric']);
const STARTER_FILES = { python: 'python.py', cpp: 'cpp.cpp' };
const MODULE_ARTIFACTS = new Set([
  'problem.md',
  'theory.md',
  'tips.md',
  'quiz.yaml',
  'drill.yaml',
  'cards.yaml',
  'game.yaml',
  'construction.yaml',
  'requirements.txt',
  'starter'
]);

function safeId(id) {
  return id.trim().toLowerCase().replace(/[^a-z0-9._-]+/g, '__');
}

function usage(exitCode = 0) {
  console.log(`Course pack manager

Usage:
  npm run course:list
  npm run course:add -- <git-url-or-local-path> [--id owner/name] [--ref main]
  npm run course:update
  npm run course:validate

Environment:
  COURSE_PACKS_MANIFEST  Manifest path. Default: data/course-packs.yaml
  COURSE_PACKS_DIR       Git checkout directory. Default: data/course-packs/repos
`);
  process.exit(exitCode);
}

function parseArgs(argv) {
  const [command, ...rest] = argv;
  const opts = { _: [] };
  for (let i = 0; i < rest.length; i += 1) {
    const token = rest[i];
    if (!token.startsWith('--')) {
      opts._.push(token);
      continue;
    }
    const key = token.slice(2);
    const next = rest[i + 1];
    if (!next || next.startsWith('--')) {
      opts[key] = true;
    } else {
      opts[key] = next;
      i += 1;
    }
  }
  return { command, opts };
}

function readYaml(filePath, fallback) {
  if (!fs.existsSync(filePath)) return fallback;
  return yaml.load(fs.readFileSync(filePath, 'utf-8')) ?? fallback;
}

function writeManifest(manifest) {
  fs.mkdirSync(path.dirname(manifestPath), { recursive: true });
  fs.writeFileSync(
    manifestPath,
    `${yaml.dump(manifest, { lineWidth: 100, noRefs: true })}`,
    'utf-8'
  );
}

function readManifest() {
  const manifest = readYaml(manifestPath, { packs: [] });
  if (!Array.isArray(manifest.packs)) manifest.packs = [];
  return manifest;
}

function run(cmd, args, options = {}) {
  const result = spawnSync(cmd, args, {
    cwd,
    stdio: options.capture ? ['ignore', 'pipe', 'pipe'] : 'inherit',
    encoding: 'utf-8',
    windowsHide: true
  });
  if (result.status !== 0 && !options.allowFailure) {
    const detail = options.capture ? result.stderr || result.stdout : '';
    throw new Error(`${cmd} ${args.join(' ')} failed${detail ? `\n${detail}` : ''}`);
  }
  return result.stdout?.trim() ?? '';
}

function cloneAndCheckout(repo, ref, destination) {
  run('git', ['clone', repo, destination]);
  if (ref) run('git', ['-C', destination, 'checkout', ref]);
}

function inferId(source) {
  const cleaned = source.replace(/\\/g, '/').replace(/\/$/, '').replace(/\.git$/, '');
  const parts = cleaned.split(/[/:]/).filter(Boolean);
  const repo = parts.at(-1) ?? 'course-pack';
  const owner = parts.at(-2);
  return owner ? `${owner}/${repo}` : repo;
}

function packPath(pack) {
  if (pack.path) return path.isAbsolute(pack.path) ? pack.path : path.resolve(cwd, pack.path);
  return path.join(repoDir, safeId(pack.id));
}

function courseRootForPack(pack) {
  const checkout = packPath(pack);
  if (pack.coursesDir) {
    return path.isAbsolute(pack.coursesDir) ? pack.coursesDir : path.join(checkout, pack.coursesDir);
  }
  const nested = path.join(checkout, 'courses');
  return fs.existsSync(nested) ? nested : checkout;
}

function findTrackDirs(courseRoot) {
  if (!fs.existsSync(courseRoot)) return [];
  if (fs.existsSync(path.join(courseRoot, 'course.yaml'))) return [courseRoot];
  return fs
    .readdirSync(courseRoot, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => path.join(courseRoot, entry.name))
    .filter((dir) => fs.existsSync(path.join(dir, 'course.yaml')));
}

function displayPath(filePath) {
  const relative = path.relative(cwd, filePath);
  return (relative || path.basename(filePath)).replace(/\\/g, '/');
}

function diagnostic(filePath, field, message) {
  return `${displayPath(filePath)}${field ? `:${field}` : ''}: ${message}`;
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function readValidationYaml(filePath, issues) {
  try {
    return yaml.load(fs.readFileSync(filePath, 'utf-8')) ?? null;
  } catch (err) {
    const line = err?.mark?.line === undefined ? '' : String(err.mark.line + 1);
    issues.push(diagnostic(filePath, line, `invalid YAML (${err.reason ?? err.message ?? err})`));
    return null;
  }
}

function requireString(value, filePath, field, issues) {
  if (typeof value !== 'string' || value.trim() === '') {
    issues.push(diagnostic(filePath, field, 'expected a non-empty string'));
    return false;
  }
  return true;
}

function optionalNumber(value, filePath, field, issues, options = {}) {
  if (value === undefined) return true;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    issues.push(diagnostic(filePath, field, 'expected a finite number'));
    return false;
  }
  if (options.integer && !Number.isInteger(value)) {
    issues.push(diagnostic(filePath, field, 'expected an integer'));
    return false;
  }
  if (options.min !== undefined && value < options.min) {
    issues.push(diagnostic(filePath, field, `expected a value >= ${options.min}`));
    return false;
  }
  if (options.max !== undefined && value > options.max) {
    issues.push(diagnostic(filePath, field, `expected a value <= ${options.max}`));
    return false;
  }
  return true;
}

function optionalStringArray(value, filePath, field, issues, options = {}) {
  if (value === undefined) return true;
  if (!Array.isArray(value) || (options.nonEmpty && value.length === 0)) {
    issues.push(diagnostic(filePath, field, `expected ${options.nonEmpty ? 'a non-empty' : 'an'} array of strings`));
    return false;
  }
  value.forEach((item, index) => {
    if (typeof item !== 'string' || item.trim() === '') {
      issues.push(diagnostic(filePath, `${field}[${index}]`, 'expected a non-empty string'));
    }
  });
  return value.every((item) => typeof item === 'string' && item.trim() !== '');
}

function requireStringArray(value, filePath, field, issues, options = {}) {
  if (value === undefined) {
    issues.push(diagnostic(filePath, field, `expected ${options.nonEmpty ? 'a non-empty' : 'an'} array of strings`));
    return false;
  }
  return optionalStringArray(value, filePath, field, issues, options);
}

function validateRuntime(runtime, filePath, issues) {
  if (runtime === undefined) return;
  if (!isObject(runtime)) {
    issues.push(diagnostic(filePath, 'runtime', 'expected an object'));
    return;
  }
  if (runtime.recommendedMode !== undefined &&
      !['baremetal', 'docker', 'docker-gpu'].includes(runtime.recommendedMode)) {
    issues.push(diagnostic(filePath, 'runtime.recommendedMode', 'expected one of: baremetal, docker, docker-gpu'));
  }
  if (runtime.resources === undefined) return;
  if (!isObject(runtime.resources)) {
    issues.push(diagnostic(filePath, 'runtime.resources', 'expected an object'));
    return;
  }
  optionalNumber(runtime.resources.memoryMb, filePath, 'runtime.resources.memoryMb', issues, { min: 0 });
  optionalNumber(runtime.resources.cpus, filePath, 'runtime.resources.cpus', issues, { min: 0 });
  optionalNumber(runtime.resources.timeoutMs, filePath, 'runtime.resources.timeoutMs', issues, { min: 1 });
  const gpu = runtime.resources.gpu;
  if (gpu !== undefined && gpu !== 'all' && gpu !== 'none') {
    if (!isObject(gpu)) {
      issues.push(diagnostic(filePath, 'runtime.resources.gpu', 'expected "all", "none", or { device: number }'));
    } else {
      optionalNumber(gpu.device, filePath, 'runtime.resources.gpu.device', issues, { min: 0, integer: true });
      if (gpu.device === undefined) {
        issues.push(diagnostic(filePath, 'runtime.resources.gpu.device', 'is required'));
      }
    }
  }
}

// ── Rendered-math audit ───────────────────────────────────────────────────
//
// The markdown pipeline treats single `$...$` as inline math, so prose with
// two currency amounts in one paragraph ("The pot is $13 and he bets $8")
// silently renders as mangled italics. This audit simulates remark-math's
// pairing over every markdown-rendered surface and warns on spans that read
// as accidental currency. Authors escape literal dollars as `\$` (in YAML
// double-quoted strings: `\\$`).
//
// Heuristic, so findings are warnings, not errors. GFM table rows are skipped
// because cells are parsed individually — a single `$` per cell is safe.

function mathParagraphs(text) {
  const noFences = String(text).replace(/```[\s\S]*?```|~~~[\s\S]*?~~~/g, '');
  return noFences
    .split(/\n\s*\n/)
    .map((par) => par.split('\n').filter((line) => !/^\s*\|/.test(line)).join('\n'))
    .filter((par) => par.includes('$'));
}

function accidentalMathSpans(par) {
  const positions = [];
  for (let i = 0; i < par.length; i++) {
    if (par[i] !== '$') continue;
    if (i > 0 && (par[i - 1] === '\\' || par[i - 1] === '$')) continue;
    if (par[i + 1] === '$') continue;
    positions.push(i);
  }
  const spans = [];
  let open = -1;
  for (const i of positions) {
    if (open === -1) {
      // An opener must be followed by a non-space character…
      if (par[i + 1] && !/\s/.test(par[i + 1])) open = i;
    } else {
      // …but the next dollar closes the span unconditionally (observed
      // remark-math behavior: "$13 and Vera bet $8" pairs at the second $).
      spans.push(par.slice(open + 1, i).trim());
      open = -1;
    }
  }
  // Accidental = starts with a digit and contains prose — a space followed by
  // a word of 3+ letters — with none of LaTeX's machinery. Intended math like
  // `$q$`, `$bx + cy$`, `$6LSd$`, and `$12 - 3 = 9$` all pass.
  return spans.filter(
    (s) => /^\d/.test(s) && /\s[A-Za-z]{3,}\b/.test(s) && !/[\\{}^_]/.test(s)
  );
}

function auditRenderedMath(label, text, warnings) {
  if (typeof text !== 'string' || !text.includes('$')) return;
  for (const par of mathParagraphs(text)) {
    for (const span of accidentalMathSpans(par)) {
      warnings.push(
        `${label}: "$${span.slice(0, 60).replace(/\n/g, ' ')}$" renders as math — escape currency as \\$ (in double-quoted YAML: \\\\$)`
      );
    }
  }
}

function auditModuleMath(moduleDir, type, warnings) {
  for (const name of ['problem.md', 'theory.md', 'tips.md', 'solution.md']) {
    const p = path.join(moduleDir, name);
    if (fs.existsSync(p)) auditRenderedMath(displayPath(p), fs.readFileSync(p, 'utf8'), warnings);
  }
  const yamlAudits = [];
  const tpl = (t) => String(t ?? '').replace(/\{\{[^}]*\}\}/g, '7');
  if (type === 'quiz' || type === 'test') {
    const quiz = safeAuditYaml(path.join(moduleDir, 'quiz.yaml'));
    (quiz?.questions ?? []).forEach((q, i) => {
      yamlAudits.push([`quiz.yaml q[${i}].stem`, tpl(q.stem)]);
      (q.options ?? []).forEach((o, j) => yamlAudits.push([`quiz.yaml q[${i}].options[${j}]`, String(o)]));
      yamlAudits.push([`quiz.yaml q[${i}].explanation`, tpl(q.explanation)]);
      yamlAudits.push([`quiz.yaml q[${i}].stem_template`, tpl(q.stem_template)]);
      yamlAudits.push([`quiz.yaml q[${i}].explanation_template`, tpl(q.explanation_template)]);
    });
  } else if (type === 'drill') {
    const drill = safeAuditYaml(path.join(moduleDir, 'drill.yaml'));
    (drill?.items ?? []).forEach((it, i) => {
      yamlAudits.push([`drill.yaml item[${i}].prompt_template`, tpl(it.prompt_template)]);
      yamlAudits.push([`drill.yaml item[${i}].explanation_template`, tpl(it.explanation_template)]);
    });
  } else if (type === 'flashcards') {
    const deck = safeAuditYaml(path.join(moduleDir, 'cards.yaml'));
    (deck?.cards ?? []).forEach((c, i) => {
      yamlAudits.push([`cards.yaml card[${i}].front`, c.front]);
      yamlAudits.push([`cards.yaml card[${i}].back`, c.back]);
      yamlAudits.push([`cards.yaml card[${i}].hint`, c.hint]);
    });
  } else if (type === 'construction') {
    const con = safeAuditYaml(path.join(moduleDir, 'construction.yaml'));
    (con?.tasks ?? []).forEach((task, i) => {
      const id = task?.id ?? `task[${i}]`;
      yamlAudits.push([`construction.yaml ${id}.prompt`, task?.prompt]);
      yamlAudits.push([`construction.yaml ${id}.proof`, task?.proof]);
      (task?.hints ?? []).forEach((h, j) =>
        yamlAudits.push([`construction.yaml ${id}.hints[${j}]`, h])
      );
      (task?.goal?.where ?? []).forEach((w, j) =>
        yamlAudits.push([`construction.yaml ${id}.goal.where[${j}].as`, w?.as])
      );
    });
  } else if (type === 'game') {
    const game = safeAuditYaml(path.join(moduleDir, 'game.yaml'));
    (game?.scenarios ?? []).forEach((s) => {
      (s.learn ?? []).forEach((st, i) => {
        yamlAudits.push([`game.yaml ${s.id}.learn[${i}].say`, st.say]);
        yamlAudits.push([`game.yaml ${s.id}.learn[${i}].check.prompt`, st.check?.prompt]);
        yamlAudits.push([`game.yaml ${s.id}.learn[${i}].check.hint`, st.check?.hint]);
      });
      yamlAudits.push([`game.yaml ${s.id}.decision.prompt`, s.decision?.prompt]);
      (s.decision?.options ?? []).forEach((o, i) => yamlAudits.push([`game.yaml ${s.id}.options[${i}].why`, o.why]));
      yamlAudits.push([`game.yaml ${s.id}.note`, s.note]);
    });
  }
  const dirLabel = displayPath(moduleDir);
  for (const [field, text] of yamlAudits) auditRenderedMath(`${dirLabel}/${field}`, text, warnings);
}

function safeAuditYaml(filePath) {
  try {
    return yaml.load(fs.readFileSync(filePath, 'utf8'));
  } catch {
    return null; // parse errors are reported by the structural validators
  }
}

function validateMetadata(meta, filePath, kind, issues) {
  requireString(meta.title, filePath, 'title', issues);
  requireString(meta.slug, filePath, 'slug', issues);
  if (kind === 'course' || meta.description !== undefined) {
    requireString(meta.description, filePath, 'description', issues);
  }
  optionalStringArray(meta.tags, filePath, 'tags', issues);
  optionalNumber(meta.order, filePath, 'order', issues);
  if (meta.difficulty !== undefined &&
      (typeof meta.difficulty !== 'string' || !DIFFICULTIES.has(meta.difficulty))) {
    issues.push(diagnostic(filePath, 'difficulty', `expected one of: ${[...DIFFICULTIES].join(', ')}`));
  }
  if (kind === 'module') {
    optionalNumber(meta.estimatedMinutes, filePath, 'estimatedMinutes', issues, { min: 1 });
    validateRuntime(meta.runtime, filePath, issues);
    validateViz(meta, filePath, issues);
  }
}

// Keep in sync with `VizRenderer` in src/lib/types/course.ts and the
// renderer dispatch in src/lib/components/rl/RlVizPanel.svelte.
const VIZ_RENDERERS = new Set(['curves', 'bandit', 'gridworld', 'cartpole', 'lm-samples']);

function validateViz(meta, filePath, issues) {
  if (meta.viz === undefined) return;
  if (!isObject(meta.viz)) {
    issues.push(diagnostic(filePath, 'viz', 'expected an object'));
    return;
  }
  if ((meta.type ?? 'coding') !== 'coding') {
    issues.push(diagnostic(filePath, 'viz', 'only coding modules support a viz block'));
  }
  if (!VIZ_RENDERERS.has(meta.viz.renderer)) {
    issues.push(
      diagnostic(filePath, 'viz.renderer', `unknown renderer "${meta.viz.renderer}" (expected one of: ${[...VIZ_RENDERERS].join(', ')})`)
    );
  }
}

function validateParamRanges(params, filePath, field, issues) {
  if (!isObject(params) || Object.keys(params).length === 0) {
    issues.push(diagnostic(filePath, field, 'expected a non-empty map of numeric ranges'));
    return;
  }
  for (const [name, range] of Object.entries(params)) {
    const rangeField = `${field}.${name}`;
    if (!isObject(range)) {
      issues.push(diagnostic(filePath, rangeField, 'expected { min, max, step }'));
      continue;
    }
    const minOk = optionalNumber(range.min, filePath, `${rangeField}.min`, issues) && range.min !== undefined;
    const maxOk = optionalNumber(range.max, filePath, `${rangeField}.max`, issues) && range.max !== undefined;
    const stepOk = optionalNumber(range.step, filePath, `${rangeField}.step`, issues) && range.step !== undefined;
    if (range.min === undefined) issues.push(diagnostic(filePath, `${rangeField}.min`, 'is required'));
    if (range.max === undefined) issues.push(diagnostic(filePath, `${rangeField}.max`, 'is required'));
    if (range.step === undefined) issues.push(diagnostic(filePath, `${rangeField}.step`, 'is required'));
    if (minOk && maxOk && range.min > range.max) {
      issues.push(diagnostic(filePath, rangeField, `min (${range.min}) must be <= max (${range.max})`));
    }
    if (stepOk && range.step <= 0) {
      issues.push(diagnostic(filePath, `${rangeField}.step`, 'must be greater than 0'));
    }
  }
}

function validateQuiz(filePath, issues) {
  const quiz = readValidationYaml(filePath, issues);
  if (!isObject(quiz)) {
    if (quiz !== null) issues.push(diagnostic(filePath, '', 'expected a YAML object'));
    return;
  }
  if (!Array.isArray(quiz.questions) || quiz.questions.length === 0) {
    issues.push(diagnostic(filePath, 'questions', 'expected a non-empty array'));
    return;
  }

  const ids = new Set();
  quiz.questions.forEach((question, index) => {
    const base = `questions[${index}]`;
    if (!isObject(question)) {
      issues.push(diagnostic(filePath, base, 'expected a question object'));
      return;
    }
    if (requireString(question.id, filePath, `${base}.id`, issues)) {
      if (ids.has(question.id)) issues.push(diagnostic(filePath, `${base}.id`, `duplicate question id "${question.id}"`));
      ids.add(question.id);
    }
    if (typeof question.type !== 'string' || !QUESTION_TYPES.has(question.type)) {
      issues.push(diagnostic(filePath, `${base}.type`, `expected one of: ${[...QUESTION_TYPES].join(', ')}`));
      return;
    }

    if (question.type === 'multiple_choice') {
      requireString(question.stem, filePath, `${base}.stem`, issues);
      const optionsOk = requireStringArray(question.options, filePath, `${base}.options`, issues, { nonEmpty: true });
      if (optionsOk && question.options.length < 2) {
        issues.push(diagnostic(filePath, `${base}.options`, 'expected at least 2 options'));
      }
      if (!Number.isInteger(question.correct)) {
        issues.push(diagnostic(filePath, `${base}.correct`, 'expected a zero-based integer option index'));
      } else if (Array.isArray(question.options) &&
          (question.correct < 0 || question.correct >= question.options.length)) {
        issues.push(diagnostic(filePath, `${base}.correct`, `index ${question.correct} is outside options[0..${question.options.length - 1}]`));
      }
      requireString(question.explanation, filePath, `${base}.explanation`, issues);
    } else if (question.type === 'true_false') {
      requireString(question.stem, filePath, `${base}.stem`, issues);
      if (typeof question.correct !== 'boolean') {
        issues.push(diagnostic(filePath, `${base}.correct`, 'expected true or false'));
      }
      requireString(question.explanation, filePath, `${base}.explanation`, issues);
    } else {
      requireString(question.stem_template, filePath, `${base}.stem_template`, issues);
      validateParamRanges(question.params, filePath, `${base}.params`, issues);
      requireString(question.correct_formula, filePath, `${base}.correct_formula`, issues);
      requireStringArray(question.distractor_formulas, filePath, `${base}.distractor_formulas`, issues, { nonEmpty: true });
      requireString(question.explanation_template, filePath, `${base}.explanation_template`, issues);
    }
  });
}

function validateDrill(filePath, issues) {
  const drill = readValidationYaml(filePath, issues);
  if (!isObject(drill)) {
    if (drill !== null) issues.push(diagnostic(filePath, '', 'expected a YAML object'));
    return;
  }
  if (drill.title !== undefined) requireString(drill.title, filePath, 'title', issues);
  if (drill.instructions !== undefined) requireString(drill.instructions, filePath, 'instructions', issues);
  optionalNumber(drill.roundSeconds, filePath, 'roundSeconds', issues, { min: 1 });
  optionalNumber(drill.targetAccuracy, filePath, 'targetAccuracy', issues, { min: 0, max: 1 });
  optionalNumber(drill.itemsPerRound, filePath, 'itemsPerRound', issues, { min: 1, integer: true });
  if (!Array.isArray(drill.items) || drill.items.length === 0) {
    issues.push(diagnostic(filePath, 'items', 'expected a non-empty array'));
    return;
  }

  const ids = new Set();
  drill.items.forEach((item, index) => {
    const base = `items[${index}]`;
    if (!isObject(item)) {
      issues.push(diagnostic(filePath, base, 'expected a drill item object'));
      return;
    }
    if (requireString(item.id, filePath, `${base}.id`, issues)) {
      if (ids.has(item.id)) issues.push(diagnostic(filePath, `${base}.id`, `duplicate drill item id "${item.id}"`));
      ids.add(item.id);
    }
    optionalNumber(item.weight, filePath, `${base}.weight`, issues, { min: 0 });

    if (item.kind === 'geometry') {
      // Eye-calibration item: the generator produces the figure, the answer
      // form, and the answer, all from the same geometry.
      if (
        requireString(item.generator, filePath, `${base}.generator`, issues) &&
        !GEOMETRY_DRILL_GENERATORS.has(item.generator)
      ) {
        issues.push(
          diagnostic(
            filePath,
            `${base}.generator`,
            `unknown geometry generator "${item.generator}" (expected one of: ${[...GEOMETRY_DRILL_GENERATORS].join(', ')})`
          )
        );
      }
      return;
    }

    if (item.kind === 'chess') {
      // Board-vision item: the generator produces prompt, board, and answer.
      if (
        requireString(item.generator, filePath, `${base}.generator`, issues) &&
        !CHESS_DRILL_GENERATORS.has(item.generator)
      ) {
        issues.push(
          diagnostic(filePath, `${base}.generator`, `unknown chess generator "${item.generator}" (expected one of: ${[...CHESS_DRILL_GENERATORS].join(', ')})`)
        );
      }
      if (item.options !== undefined && !isObject(item.options)) {
        issues.push(diagnostic(filePath, `${base}.options`, 'expected an object'));
      }
      return;
    }
    if (item.kind !== undefined && item.kind !== 'numeric') {
      issues.push(diagnostic(filePath, `${base}.kind`, 'expected "numeric" or "chess"'));
    }

    requireString(item.prompt_template, filePath, `${base}.prompt_template`, issues);
    validateParamRanges(item.params, filePath, `${base}.params`, issues);
    requireString(item.correct_formula, filePath, `${base}.correct_formula`, issues);
    optionalNumber(item.tolerance, filePath, `${base}.tolerance`, issues, { min: 0 });
    if (item.answer_suffix !== undefined) requireString(item.answer_suffix, filePath, `${base}.answer_suffix`, issues);
    if (item.explanation_template !== undefined) {
      requireString(item.explanation_template, filePath, `${base}.explanation_template`, issues);
    }
  });
}

// Keep in sync with CHESS_DRILL_GENERATORS in src/lib/chess/drills.ts.
const CHESS_DRILL_GENERATORS = new Set([
  'square_color',
  'find_square',
  'name_square',
  'line_vision',
  'knight_reach',
  'knight_path',
  'notation_pick',
  'blindfold_square',
  'count_attackers',
  'is_defended',
  'material_count',
  'square_of_pawn'
]);

const GEOMETRY_DRILL_GENERATORS = new Set([
  'angle_estimate',
  'angle_to_horizontal',
  'ellipse_degree',
  'divide_segment',
  'vanishing_point',
  'perspective_midpoint',
  'compare_lengths',
  'box_consistency',
  'circle_centre',
  'cylinder_axis',
  'head_count',
  'proportion_ratio'
]);

const SQUARE_RE = /^[a-h][1-8]$/;
const ARROW_RE = /^[a-h][1-8]\s*-\s*[a-h][1-8]$/;

/** Structural FEN sanity: 8 ranks of 8, legal piece letters, one king each. */
function validateFenString(fen, filePath, field, issues) {
  if (!requireString(fen, filePath, field, issues)) return;
  const parts = fen.trim().split(/\s+/);
  const ranks = parts[0].split('/');
  if (ranks.length !== 8) {
    issues.push(diagnostic(filePath, field, 'FEN must have 8 ranks separated by "/"'));
    return;
  }
  let whiteKings = 0;
  let blackKings = 0;
  for (const rank of ranks) {
    let files = 0;
    for (const ch of rank) {
      if (ch >= '1' && ch <= '8') files += Number(ch);
      else if ('pnbrqkPNBRQK'.includes(ch)) {
        files += 1;
        if (ch === 'K') whiteKings += 1;
        if (ch === 'k') blackKings += 1;
      } else {
        issues.push(diagnostic(filePath, field, `invalid FEN character "${ch}"`));
        return;
      }
    }
    if (files !== 8) {
      issues.push(diagnostic(filePath, field, `FEN rank "${rank}" does not span 8 files`));
      return;
    }
  }
  if (whiteKings !== 1 || blackKings !== 1) {
    issues.push(diagnostic(filePath, field, `FEN must have exactly one king per side (found ${whiteKings} white, ${blackKings} black)`));
  }
  if (parts[1] !== undefined && parts[1] !== 'w' && parts[1] !== 'b') {
    issues.push(diagnostic(filePath, field, `FEN side-to-move must be "w" or "b"`));
  }
}

function validateSquareList(value, filePath, field, issues) {
  if (value === undefined) return;
  if (!Array.isArray(value) || !value.every((s) => typeof s === 'string' && SQUARE_RE.test(s))) {
    issues.push(diagnostic(filePath, field, 'expected an array of squares like "e4"'));
  }
}

function validateArrowList(value, filePath, field, issues) {
  if (value === undefined) return;
  if (!Array.isArray(value) || !value.every((s) => typeof s === 'string' && ARROW_RE.test(s))) {
    issues.push(diagnostic(filePath, field, 'expected an array of arrows like "e2-e4"'));
  }
}

function validateCards(filePath, issues) {
  const deck = readValidationYaml(filePath, issues);
  if (!isObject(deck)) {
    // Unlike the optional files, cards.yaml is required for this module type,
    // so an empty or non-object file is an error rather than an absence.
    issues.push(diagnostic(filePath, '', 'expected a YAML object with a cards list'));
    return;
  }
  if (deck.title !== undefined) requireString(deck.title, filePath, 'title', issues);
  if (deck.instructions !== undefined) requireString(deck.instructions, filePath, 'instructions', issues);
  optionalNumber(deck.newPerSession, filePath, 'newPerSession', issues, { min: 1, integer: true });
  optionalNumber(deck.maxPerSession, filePath, 'maxPerSession', issues, { min: 1, integer: true });
  if (!Array.isArray(deck.cards) || deck.cards.length === 0) {
    issues.push(diagnostic(filePath, 'cards', 'expected a non-empty array'));
    return;
  }
  if (
    typeof deck.newPerSession === 'number' &&
    typeof deck.maxPerSession === 'number' &&
    deck.maxPerSession < deck.newPerSession
  ) {
    issues.push(
      diagnostic(filePath, 'maxPerSession', 'must be at least newPerSession, or new cards are silently dropped')
    );
  }

  const ids = new Set();
  deck.cards.forEach((card, index) => {
    const base = `cards[${index}]`;
    if (!isObject(card)) {
      issues.push(diagnostic(filePath, base, 'expected a flashcard object'));
      return;
    }
    if (requireString(card.id, filePath, `${base}.id`, issues)) {
      if (ids.has(card.id)) {
        issues.push(diagnostic(filePath, `${base}.id`, `duplicate card id "${card.id}"`));
      }
      ids.add(card.id);
    }
    requireString(card.front, filePath, `${base}.front`, issues);
    requireString(card.back, filePath, `${base}.back`, issues);
    if (card.hint !== undefined) requireString(card.hint, filePath, `${base}.hint`, issues);
    if (card.source !== undefined) requireString(card.source, filePath, `${base}.source`, issues);
    if (card.tags !== undefined) requireStringArray(card.tags, filePath, `${base}.tags`, issues);
  });
}

const GEOM_TOOLS = new Set(['line', 'circle', 'compass', 'intersect', 'point']);
const GOAL_KINDS = new Set(['point', 'line', 'circle', 'none']);
const STEP_KINDS = new Set(['free', 'line', 'circle', 'compass', 'intersect']);
const PREDICATES = new Set([
  'midpoint',
  'equalLength',
  'ratio',
  'perpendicular',
  'parallel',
  'collinear',
  'concurrent',
  'onLine',
  'onCircle',
  'onSegment',
  'equalAngle',
  'angle',
  'bisectsAngle',
  'equilateral',
  'regular',
  'tangent',
  'distinct',
  'sameSide',
  'centerOf',
  'through',
  'crossRatio',
  'equalRatio'
]);

/**
 * Structural validation of construction.yaml. This checks shape only -
 * whether each task's own reference solution actually *solves* it is decided
 * by `node tools/geometry-course-check.ts`, which runs the real grader.
 */
function validateConstruction(filePath, issues) {
  const cx = readValidationYaml(filePath, issues);
  if (!isObject(cx)) {
    issues.push(diagnostic(filePath, '', 'expected a YAML object with a tasks list'));
    return;
  }
  if (cx.title !== undefined) requireString(cx.title, filePath, 'title', issues);
  if (cx.instructions !== undefined) requireString(cx.instructions, filePath, 'instructions', issues);
  optionalNumber(cx.newPerSession, filePath, 'newPerSession', issues, { min: 1, integer: true });
  optionalNumber(cx.maxPerSession, filePath, 'maxPerSession', issues, { min: 1, integer: true });

  if (!Array.isArray(cx.tasks) || cx.tasks.length === 0) {
    issues.push(diagnostic(filePath, 'tasks', 'expected a non-empty array'));
    return;
  }

  const validateSteps = (steps, base, knownIds) => {
    if (!Array.isArray(steps)) {
      issues.push(diagnostic(filePath, base, 'expected an array of construction steps'));
      return;
    }
    steps.forEach((step, i) => {
      const sb = `${base}[${i}]`;
      if (!isObject(step)) {
        issues.push(diagnostic(filePath, sb, 'expected a step object'));
        return;
      }
      if (!STEP_KINDS.has(step.kind)) {
        issues.push(diagnostic(filePath, `${sb}.kind`, `expected one of: ${[...STEP_KINDS].join(', ')}`));
        return;
      }
      if (!requireString(step.id, filePath, `${sb}.id`, issues)) return;
      if (knownIds.has(step.id)) {
        issues.push(diagnostic(filePath, `${sb}.id`, `duplicate step id "${step.id}"`));
      }
      // Every reference must already exist: a construction graph is built in
      // order, and a forward reference is always an authoring mistake.
      const refs =
        step.kind === 'free'
          ? []
          : step.kind === 'line'
            ? [step.a, step.b]
            : step.kind === 'circle'
              ? [step.center, step.through]
              : step.kind === 'compass'
                ? [step.center, step.from, step.to]
                : Array.isArray(step.of)
                  ? step.of
                  : [];
      if (step.kind === 'intersect' && (!Array.isArray(step.of) || step.of.length !== 2)) {
        issues.push(diagnostic(filePath, `${sb}.of`, 'expected exactly two object ids'));
      }
      if (step.kind === 'free') {
        optionalNumber(step.x, filePath, `${sb}.x`, issues);
        optionalNumber(step.y, filePath, `${sb}.y`, issues);
        if (typeof step.x !== 'number' || typeof step.y !== 'number') {
          issues.push(diagnostic(filePath, sb, 'a free point needs numeric x and y'));
        }
      }
      for (const ref of refs) {
        if (typeof ref !== 'string' || !knownIds.has(ref)) {
          issues.push(diagnostic(filePath, sb, `references unknown step "${ref}"`));
        }
      }
      knownIds.add(step.id);
    });
  };

  const ids = new Set();
  cx.tasks.forEach((task, index) => {
    const base = `tasks[${index}]`;
    if (!isObject(task)) {
      issues.push(diagnostic(filePath, base, 'expected a task object'));
      return;
    }
    if (requireString(task.id, filePath, `${base}.id`, issues)) {
      if (ids.has(task.id)) issues.push(diagnostic(filePath, `${base}.id`, `duplicate task id "${task.id}"`));
      ids.add(task.id);
    }
    requireString(task.title, filePath, `${base}.title`, issues);
    requireString(task.prompt, filePath, `${base}.prompt`, issues);
    if (task.source !== undefined) requireString(task.source, filePath, `${base}.source`, issues);
    if (task.proof !== undefined) requireString(task.proof, filePath, `${base}.proof`, issues);
    optionalStringArray(task.hints, filePath, `${base}.hints`, issues);
    optionalNumber(task.par, filePath, `${base}.par`, issues, { min: 1, integer: true });
    optionalNumber(task.jitter, filePath, `${base}.jitter`, issues, { min: 0.005, max: 0.3 });
    optionalNumber(task.samples, filePath, `${base}.samples`, issues, { min: 4, max: 200, integer: true });

    if (task.tools !== undefined) {
      if (!Array.isArray(task.tools) || !task.tools.every((t) => GEOM_TOOLS.has(t))) {
        issues.push(diagnostic(filePath, `${base}.tools`, `expected a subset of: ${[...GEOM_TOOLS].join(', ')}`));
      }
    }

    const setupIds = new Set();
    validateSteps(task.setup, `${base}.setup`, setupIds);

    if (!isObject(task.goal)) {
      issues.push(diagnostic(filePath, `${base}.goal`, 'expected a goal object'));
      return;
    }
    if (!GOAL_KINDS.has(task.goal.find)) {
      issues.push(diagnostic(filePath, `${base}.goal.find`, `expected one of: ${[...GOAL_KINDS].join(', ')}`));
    }
    optionalNumber(task.goal.count, filePath, `${base}.goal.count`, issues, { min: 1, max: 12, integer: true });

    const checkPredicates = (list, field) => {
      if (list === undefined) return;
      if (!Array.isArray(list)) {
        issues.push(diagnostic(filePath, field, 'expected an array of predicates'));
        return;
      }
      list.forEach((p, i) => {
        const pb = `${field}[${i}]`;
        if (!isObject(p)) {
          issues.push(diagnostic(filePath, pb, 'expected a predicate object'));
          return;
        }
        if (!PREDICATES.has(p.is)) {
          issues.push(diagnostic(filePath, `${pb}.is`, `unknown predicate "${p.is}"`));
        }
        if (!Array.isArray(p.args) || !p.args.every((a) => typeof a === 'string')) {
          issues.push(diagnostic(filePath, `${pb}.args`, 'expected an array of ids (or "$" placeholders)'));
          return;
        }
        // Arguments must name a given, a solution step, or a witness slot.
        for (const arg of p.args) {
          if (/^\$\d*$/.test(arg)) continue;
          if (setupIds.has(arg)) continue;
          issues.push(
            diagnostic(filePath, pb, `argument "${arg}" is neither a given nor a "$" witness placeholder`)
          );
        }
      });
    };
    if (!Array.isArray(task.goal.where) || task.goal.where.length === 0) {
      issues.push(diagnostic(filePath, `${base}.goal.where`, 'expected a non-empty array of predicates'));
    } else {
      checkPredicates(task.goal.where, `${base}.goal.where`);
    }
    checkPredicates(task.goal.requires, `${base}.goal.requires`);

    if (task.solution !== undefined) {
      validateSteps(task.solution, `${base}.solution`, new Set(setupIds));
    } else {
      issues.push(
        diagnostic(filePath, `${base}.solution`, 'every task needs a reference solution so the checker can verify it')
      );
    }
    if (task.solutionMarks !== undefined) {
      optionalStringArray(task.solutionMarks, filePath, `${base}.solutionMarks`, issues);
    } else if ((task.goal.count ?? 1) > 1) {
      issues.push(
        diagnostic(filePath, `${base}.solutionMarks`, `goal.count is ${task.goal.count}, so the solution must mark its answer objects`)
      );
    }
  });
}

const GAME_STREETS = new Set(['preflop', 'flop', 'turn', 'river']);
const GAME_VERDICTS = new Set(['best', 'ok', 'bad']);
const CARD_CODE = /^(?:[2-9TJQKA])(?:[hdcs])$/;

function validateGame(filePath, issues) {
  const game = readValidationYaml(filePath, issues);
  if (!isObject(game)) {
    issues.push(diagnostic(filePath, '', 'expected a YAML object with a scenarios list'));
    return;
  }
  if (game.title !== undefined) requireString(game.title, filePath, 'title', issues);
  if (game.instructions !== undefined) requireString(game.instructions, filePath, 'instructions', issues);
  if (
    game.variant !== undefined &&
    game.variant !== 'poker' &&
    game.variant !== 'chess' &&
    game.variant !== 'geometry'
  ) {
    issues.push(diagnostic(filePath, 'variant', 'expected "poker", "chess", or "geometry"'));
  }
  const isChess = game.variant === 'chess';
  const isGeometry = game.variant === 'geometry';
  optionalNumber(game.newPerSession, filePath, 'newPerSession', issues, { min: 1, integer: true });
  optionalNumber(game.maxPerSession, filePath, 'maxPerSession', issues, { min: 1, integer: true });

  if (game.freePlay !== undefined) {
    if (!isObject(game.freePlay)) {
      issues.push(diagnostic(filePath, 'freePlay', 'expected an object'));
    } else if (isChess) {
      if (game.freePlay.positions !== undefined) {
        if (!Array.isArray(game.freePlay.positions)) {
          issues.push(diagnostic(filePath, 'freePlay.positions', 'expected an array'));
        } else {
          game.freePlay.positions.forEach((entry, index) => {
            const base = `freePlay.positions[${index}]`;
            if (!isObject(entry)) {
              issues.push(diagnostic(filePath, base, 'expected a position object'));
              return;
            }
            requireString(entry.name, filePath, `${base}.name`, issues);
            if (entry.fen !== undefined) validateFenString(entry.fen, filePath, `${base}.fen`, issues);
            if (entry.side !== undefined && entry.side !== 'white' && entry.side !== 'black') {
              issues.push(diagnostic(filePath, `${base}.side`, 'expected "white" or "black"'));
            }
            if (entry.description !== undefined) requireString(entry.description, filePath, `${base}.description`, issues);
          });
        }
      }
    } else if (isGeometry) {
      issues.push(
        diagnostic(filePath, 'freePlay', 'geometry practice tables have no free-play mode')
      );
    } else {
      optionalNumber(game.freePlay.startingStack, filePath, 'freePlay.startingStack', issues, { min: 1 });
      if (game.freePlay.blinds !== undefined) {
        const b = game.freePlay.blinds;
        if (!Array.isArray(b) || b.length !== 2 || !b.every((n) => typeof n === 'number' && n > 0) || b[0] > b[1]) {
          issues.push(diagnostic(filePath, 'freePlay.blinds', 'expected [smallBlind, bigBlind] with sb <= bb'));
        }
      }
    }
  }

  const patternIds = new Set();
  if (game.patterns !== undefined) {
    if (!Array.isArray(game.patterns)) {
      issues.push(diagnostic(filePath, 'patterns', 'expected an array'));
    } else {
      game.patterns.forEach((pattern, index) => {
        const base = `patterns[${index}]`;
        if (!isObject(pattern)) {
          issues.push(diagnostic(filePath, base, 'expected a pattern object'));
          return;
        }
        if (requireString(pattern.id, filePath, `${base}.id`, issues)) {
          if (patternIds.has(pattern.id)) issues.push(diagnostic(filePath, `${base}.id`, `duplicate pattern id "${pattern.id}"`));
          patternIds.add(pattern.id);
        }
        requireString(pattern.name, filePath, `${base}.name`, issues);
        if (pattern.cue !== undefined) requireString(pattern.cue, filePath, `${base}.cue`, issues);
      });
    }
  }

  if (!Array.isArray(game.scenarios) || game.scenarios.length === 0) {
    // A free-play-only module legitimately has no authored scenarios.
    if (!isObject(game.freePlay)) {
      issues.push(diagnostic(filePath, 'scenarios', 'expected a non-empty array (or a freePlay config)'));
    }
    return;
  }

  const scenarioIds = new Set();
  game.scenarios.forEach((scenario, index) => {
    const base = `scenarios[${index}]`;
    if (!isObject(scenario)) {
      issues.push(diagnostic(filePath, base, 'expected a scenario object'));
      return;
    }
    if (requireString(scenario.id, filePath, `${base}.id`, issues)) {
      if (scenarioIds.has(scenario.id)) issues.push(diagnostic(filePath, `${base}.id`, `duplicate scenario id "${scenario.id}"`));
      scenarioIds.add(scenario.id);
    }
    if (requireString(scenario.pattern, filePath, `${base}.pattern`, issues)) {
      if (patternIds.size > 0 && !patternIds.has(scenario.pattern)) {
        issues.push(diagnostic(filePath, `${base}.pattern`, `unknown pattern "${scenario.pattern}"`));
      }
    }

    const setup = scenario.setup;
    if (!isObject(setup)) {
      issues.push(diagnostic(filePath, `${base}.setup`, 'expected a setup object'));
    } else if (isGeometry) {
      // The figure is a ```geom fence body; parsing it properly is the job of
      // tools/geometry-course-check.ts, which shares the real parser.
      requireString(setup.geom, filePath, `${base}.setup.geom`, issues);
      if (setup.history !== undefined) requireStringArray(setup.history, filePath, `${base}.setup.history`, issues);
    } else if (isChess) {
      validateFenString(setup.fen, filePath, `${base}.setup.fen`, issues);
      if (setup.orientation !== undefined && setup.orientation !== 'white' && setup.orientation !== 'black') {
        issues.push(diagnostic(filePath, `${base}.setup.orientation`, 'expected "white" or "black"'));
      }
      validateSquareList(setup.squares, filePath, `${base}.setup.squares`, issues);
      validateArrowList(setup.arrows, filePath, `${base}.setup.arrows`, issues);
      if (setup.lastMove !== undefined && (typeof setup.lastMove !== 'string' || !ARROW_RE.test(setup.lastMove))) {
        issues.push(diagnostic(filePath, `${base}.setup.lastMove`, 'expected "from-to" like "e2-e4"'));
      }
      if (setup.history !== undefined) requireStringArray(setup.history, filePath, `${base}.setup.history`, issues);
    } else {
      if (typeof setup.street !== 'string' || !GAME_STREETS.has(setup.street)) {
        issues.push(diagnostic(filePath, `${base}.setup.street`, `expected one of: ${[...GAME_STREETS].join(', ')}`));
      }
      if (!Array.isArray(setup.heroCards) || setup.heroCards.length !== 2 || !setup.heroCards.every((c) => typeof c === 'string' && CARD_CODE.test(c))) {
        issues.push(diagnostic(filePath, `${base}.setup.heroCards`, 'expected exactly 2 card codes like "Ah", "Td"'));
      }
      if (setup.board !== undefined && (!Array.isArray(setup.board) || !setup.board.every((c) => typeof c === 'string' && CARD_CODE.test(c)) || setup.board.length > 5)) {
        issues.push(diagnostic(filePath, `${base}.setup.board`, 'expected up to 5 card codes like "Kh"'));
      }
      if (typeof setup.pot !== 'number' || setup.pot <= 0) {
        issues.push(diagnostic(filePath, `${base}.setup.pot`, 'expected a positive number'));
      }
      optionalNumber(setup.toCall, filePath, `${base}.setup.toCall`, issues, { min: 0 });
      optionalNumber(setup.villainBet, filePath, `${base}.setup.villainBet`, issues, { min: 0 });
      if (setup.history !== undefined) requireStringArray(setup.history, filePath, `${base}.setup.history`, issues);
    }

    if (scenario.learn !== undefined) {
      if (!Array.isArray(scenario.learn)) {
        issues.push(diagnostic(filePath, `${base}.learn`, 'expected an array of steps'));
      } else {
        scenario.learn.forEach((step, stepIndex) => {
          const stepBase = `${base}.learn[${stepIndex}]`;
          if (!isObject(step)) {
            issues.push(diagnostic(filePath, stepBase, 'expected a step object'));
            return;
          }
          requireString(step.say, filePath, `${stepBase}.say`, issues);
          if (step.look !== undefined && !['hero', 'board', 'pot', 'villain', 'none'].includes(step.look)) {
            issues.push(diagnostic(filePath, `${stepBase}.look`, 'expected hero, board, pot, villain, or none'));
          }
          if (step.show !== undefined) {
            if (!isObject(step.show)) {
              issues.push(diagnostic(filePath, `${stepBase}.show`, 'expected { squares?, arrows?, geom? }'));
            } else {
              for (const key of Object.keys(step.show)) {
                if (!['squares', 'arrows', 'geom'].includes(key)) {
                  issues.push(
                    diagnostic(filePath, `${stepBase}.show.${key}`, 'unknown key; expected squares, arrows or geom')
                  );
                }
              }
              validateSquareList(step.show.squares, filePath, `${stepBase}.show.squares`, issues);
              validateArrowList(step.show.arrows, filePath, `${stepBase}.show.arrows`, issues);
              if (step.show.geom !== undefined) {
                if (!isGeometry) {
                  issues.push(diagnostic(filePath, `${stepBase}.show.geom`, 'only valid with variant: geometry'));
                } else {
                  requireString(step.show.geom, filePath, `${stepBase}.show.geom`, issues);
                }
              }
              if (isGeometry && (step.show.squares !== undefined || step.show.arrows !== undefined)) {
                issues.push(
                  diagnostic(filePath, `${stepBase}.show`, 'geometry scenarios highlight with geom, not squares/arrows')
                );
              }
            }
          }
          if (step.check !== undefined) {
            if (!isObject(step.check)) {
              issues.push(diagnostic(filePath, `${stepBase}.check`, 'expected a check object'));
            } else {
              requireString(step.check.prompt, filePath, `${stepBase}.check.prompt`, issues);
              if (typeof step.check.answer !== 'number' && typeof step.check.answer !== 'string') {
                issues.push(diagnostic(filePath, `${stepBase}.check.answer`, 'expected a number or a string'));
              }
              optionalNumber(step.check.tolerance, filePath, `${stepBase}.check.tolerance`, issues, { min: 0 });
            }
          }
        });
      }
    }

    const decision = scenario.decision;
    if (!isObject(decision)) {
      issues.push(diagnostic(filePath, `${base}.decision`, 'expected a decision object'));
      return;
    }
    requireString(decision.prompt, filePath, `${base}.decision.prompt`, issues);
    if (!Array.isArray(decision.options) || decision.options.length < 2) {
      issues.push(diagnostic(filePath, `${base}.decision.options`, 'expected at least 2 options'));
      return;
    }
    let bestCount = 0;
    decision.options.forEach((option, optIndex) => {
      const optBase = `${base}.decision.options[${optIndex}]`;
      if (!isObject(option)) {
        issues.push(diagnostic(filePath, optBase, 'expected an option object'));
        return;
      }
      requireString(option.action, filePath, `${optBase}.action`, issues);
      requireString(option.why, filePath, `${optBase}.why`, issues);
      if (typeof option.verdict !== 'string' || !GAME_VERDICTS.has(option.verdict)) {
        issues.push(diagnostic(filePath, `${optBase}.verdict`, `expected one of: ${[...GAME_VERDICTS].join(', ')}`));
      } else if (option.verdict === 'best') {
        bestCount += 1;
      }
    });
    if (bestCount !== 1) {
      issues.push(diagnostic(filePath, `${base}.decision.options`, `expected exactly one option with verdict "best" (found ${bestCount})`));
    }
    if (scenario.note !== undefined) requireString(scenario.note, filePath, `${base}.note`, issues);
  });
}

function isLikelyModuleDir(entry, directory) {
  if (/^\d+(?:\.\d+)?[-_]/.test(entry.name)) return true;
  return fs.readdirSync(directory).some((name) => MODULE_ARTIFACTS.has(name));
}

function validateTrack(trackDir) {
  const issues = [];
  const warnings = [];
  const coursePath = path.join(trackDir, 'course.yaml');
  const course = readValidationYaml(coursePath, issues);
  if (!isObject(course)) {
    if (course !== null) issues.push(diagnostic(coursePath, '', 'expected a YAML object'));
    return { issues, warnings, slug: null };
  }
  validateMetadata(course, coursePath, 'course', issues);

  const childDirs = fs.readdirSync(trackDir, { withFileTypes: true }).filter((entry) => entry.isDirectory());
  const moduleDirs = [];
  for (const entry of childDirs) {
    const directory = path.join(trackDir, entry.name);
    if (fs.existsSync(path.join(directory, 'module.yaml'))) moduleDirs.push(directory);
    else if (isLikelyModuleDir(entry, directory)) {
      issues.push(diagnostic(path.join(directory, 'module.yaml'), '', 'missing module.yaml in likely module directory'));
    }
  }
  moduleDirs.sort();

  if (moduleDirs.length === 0) warnings.push(`${displayPath(trackDir)}: no module directories found`);
  const moduleSlugs = new Set();

  for (const moduleDir of moduleDirs) {
    const modulePath = path.join(moduleDir, 'module.yaml');
    const mod = readValidationYaml(modulePath, issues);
    if (!isObject(mod)) {
      if (mod !== null) issues.push(diagnostic(modulePath, '', 'expected a YAML object'));
      continue;
    }
    validateMetadata(mod, modulePath, 'module', issues);
    const type = mod.type ?? 'coding';
    if (mod.slug) {
      if (moduleSlugs.has(mod.slug)) issues.push(diagnostic(modulePath, 'slug', `duplicate module slug "${mod.slug}"`));
      moduleSlugs.add(mod.slug);
    }
    if (typeof type !== 'string' || !MODULE_TYPES.has(type)) {
      issues.push(diagnostic(modulePath, 'type', `expected one of: ${[...MODULE_TYPES].join(', ')}`));
    }
    const declaredLanguagesOk = optionalStringArray(mod.languages, modulePath, 'languages', issues, { nonEmpty: true });
    const languages = declaredLanguagesOk && mod.languages ? mod.languages : ['python'];
    for (const lang of languages) {
      if (!LANGUAGES.has(lang)) issues.push(diagnostic(modulePath, 'languages', `unsupported language "${lang}"`));
    }
    const defaultLanguageOk = mod.defaultLanguage === undefined ||
      (typeof mod.defaultLanguage === 'string' && LANGUAGES.has(mod.defaultLanguage));
    if (!defaultLanguageOk) {
      issues.push(diagnostic(modulePath, 'defaultLanguage', `expected one of: ${[...LANGUAGES].join(', ')}`));
    }
    if (!fs.existsSync(path.join(moduleDir, 'problem.md'))) {
      issues.push(diagnostic(path.join(moduleDir, 'problem.md'), '', 'missing required file'));
    }

    if (type === 'coding') {
      for (const lang of languages.filter((value) => LANGUAGES.has(value))) {
        const starterPath = path.join(moduleDir, 'starter', STARTER_FILES[lang]);
        if (!fs.existsSync(starterPath)) {
          issues.push(diagnostic(starterPath, '', `missing starter file for declared language "${lang}"`));
        }
      }
      if (mod.defaultLanguage !== undefined && defaultLanguageOk && !languages.includes(mod.defaultLanguage)) {
        issues.push(diagnostic(modulePath, 'defaultLanguage', 'must also appear in languages'));
      }
      if (fs.existsSync(path.join(moduleDir, 'requirements.txt'))) {
        warnings.push(`${displayPath(path.join(moduleDir, 'requirements.txt'))}: will install code dependencies when run`);
      }
    } else {
      if (mod.languages || mod.defaultLanguage) {
        warnings.push(`${displayPath(modulePath)}: non-coding module should omit languages/defaultLanguage`);
      }
      if (fs.existsSync(path.join(moduleDir, 'starter'))) {
        warnings.push(`${displayPath(path.join(moduleDir, 'starter'))}: non-coding module starter directory is ignored`);
      }
    }

    if (type === 'quiz' || type === 'test') {
      const quizPath = path.join(moduleDir, 'quiz.yaml');
      if (!fs.existsSync(quizPath)) issues.push(diagnostic(quizPath, '', `missing required file for ${type} module`));
      else validateQuiz(quizPath, issues);
    }
    if (type === 'drill') {
      const drillPath = path.join(moduleDir, 'drill.yaml');
      if (!fs.existsSync(drillPath)) issues.push(diagnostic(drillPath, '', 'missing required file for drill module'));
      else validateDrill(drillPath, issues);
    }
    if (type === 'flashcards') {
      const cardsPath = path.join(moduleDir, 'cards.yaml');
      if (!fs.existsSync(cardsPath)) issues.push(diagnostic(cardsPath, '', 'missing required file for flashcards module'));
      else validateCards(cardsPath, issues);
    }
    if (type === 'game') {
      const gamePath = path.join(moduleDir, 'game.yaml');
      if (!fs.existsSync(gamePath)) issues.push(diagnostic(gamePath, '', 'missing required file for game module'));
      else validateGame(gamePath, issues);
    }
    if (type === 'construction') {
      const cxPath = path.join(moduleDir, 'construction.yaml');
      if (!fs.existsSync(cxPath)) {
        issues.push(diagnostic(cxPath, '', 'missing required file for construction module'));
      } else {
        validateConstruction(cxPath, issues);
      }
    }

    auditModuleMath(moduleDir, type, warnings);
  }

  return { issues, warnings, slug: course.slug ?? null };
}

function validateRoots(roots) {
  const allIssues = [];
  const allWarnings = [];
  const seenTrackSlugs = new Map();

  for (const root of roots) {
    const trackDirs = findTrackDirs(root);
    if (trackDirs.length === 0) {
      allIssues.push(`${root}: no tracks found. Expected course.yaml or child folders with course.yaml`);
      continue;
    }
    for (const trackDir of trackDirs) {
      const result = validateTrack(trackDir);
      allIssues.push(...result.issues);
      allWarnings.push(...result.warnings);
      if (result.slug) {
        if (seenTrackSlugs.has(result.slug)) {
          allIssues.push(`duplicate track slug "${result.slug}" in ${trackDir} and ${seenTrackSlugs.get(result.slug)}`);
        } else {
          seenTrackSlugs.set(result.slug, trackDir);
        }
      }
    }
  }

  return { issues: allIssues, warnings: allWarnings, trackCount: seenTrackSlugs.size };
}

function commandList() {
  const manifest = readManifest();
  console.log(`Manifest: ${manifestPath}`);
  if (manifest.packs.length === 0) {
    console.log('No course packs installed yet.');
    return;
  }
  for (const pack of manifest.packs) {
    const status = pack.enabled === false ? 'disabled' : 'enabled';
    const installed = fs.existsSync(packPath(pack)) ? 'installed' : 'missing';
    console.log(`- ${pack.id} (${status}, ${installed})`);
    if (pack.repo) console.log(`  repo: ${pack.repo}`);
    if (pack.ref) console.log(`  ref: ${pack.ref}`);
    console.log(`  path: ${packPath(pack)}`);
  }
}

function commandAdd(opts) {
  const source = opts._[0];
  if (!source) usage(1);
  const id = opts.id || inferId(source);
  const ref = opts.ref;
  const manifest = readManifest();
  if (manifest.packs.some((pack) => pack.id === id)) {
    throw new Error(`Pack "${id}" already exists in ${manifestPath}`);
  }

  let entry;
  if (fs.existsSync(source)) {
    entry = { id, path: path.resolve(source), enabled: opts.disabled ? false : true };
    if (opts.ref) entry.ref = opts.ref;
  } else {
    const destination = path.join(repoDir, safeId(id));
    if (fs.existsSync(destination)) throw new Error(`Destination already exists: ${destination}`);
    fs.mkdirSync(path.dirname(destination), { recursive: true });
    cloneAndCheckout(source, ref, destination);
    entry = { id, repo: source, enabled: opts.disabled ? false : true };
    if (ref) entry.ref = ref;
  }

  manifest.packs.push(entry);
  writeManifest(manifest);
  console.log(`Added course pack "${id}".`);
  commandValidate();
}

function commandUpdate() {
  const manifest = readManifest();
  for (const pack of manifest.packs) {
    if (pack.enabled === false) continue;
    if (!pack.repo) {
      console.log(`Skipping ${pack.id}: local path pack`);
      continue;
    }
    const checkout = packPath(pack);
    if (!fs.existsSync(checkout)) {
      fs.mkdirSync(path.dirname(checkout), { recursive: true });
      cloneAndCheckout(pack.repo, pack.ref, checkout);
      continue;
    }
    console.log(`Updating ${pack.id}`);
    run('git', ['-C', checkout, 'fetch', '--all', '--tags']);
    if (pack.ref) run('git', ['-C', checkout, 'checkout', pack.ref]);
    const branch = run('git', ['-C', checkout, 'symbolic-ref', '--short', '-q', 'HEAD'], {
      capture: true,
      allowFailure: true
    });
    if (branch) {
      run('git', ['-C', checkout, 'pull', '--ff-only']);
    } else {
      console.log(`Skipping pull for ${pack.id}: checked out at detached ref ${pack.ref}`);
    }
  }
  commandValidate();
}

function commandValidate() {
  const manifest = readManifest();
  const roots = (process.env.COURSES_DIR
    ? process.env.COURSES_DIR.split(path.delimiter).map((root) => root.trim()).filter(Boolean)
    : [path.join(cwd, 'courses')]);
  for (const pack of manifest.packs) {
    if (pack.enabled === false) continue;
    roots.push(courseRootForPack(pack));
  }
  const { issues, warnings, trackCount } = validateRoots(roots);
  for (const warning of warnings) console.warn(`warning: ${warning}`);
  if (issues.length > 0) {
    for (const issue of issues) console.error(`error: ${issue}`);
    throw new Error(`Validation failed with ${issues.length} error(s).`);
  }
  console.log(`Validated ${trackCount} track(s) across ${roots.length} course root(s).`);
}

const { command, opts } = parseArgs(process.argv.slice(2));

try {
  if (!command || command === 'help' || command === '--help') usage(0);
  if (command === 'list') commandList();
  else if (command === 'add') commandAdd(opts);
  else if (command === 'update') commandUpdate();
  else if (command === 'validate') commandValidate();
  else usage(1);
} catch (err) {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
}
