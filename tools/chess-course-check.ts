/**
 * Deep content checks for the chess courses, beyond the structural validator:
 *
 *  - every FEN in a chess game.yaml parses strictly (kings, side to move);
 *  - every decision option whose action is chess notation is a LEGAL move in
 *    the scenario position, and its check (+) / mate (#) suffix is truthful;
 *  - highlighted squares / arrows are on-board;
 *  - every ```chess fence in Markdown and YAML content has a valid FEN and
 *    valid squares/arrows options.
 *
 * Run: node tools/chess-course-check.ts
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import yaml from 'js-yaml';

import {
  parseFen,
  parseSan,
  applyMove,
  inCheck,
  legalMoves,
  toSan
} from '../src/lib/chess/engine.ts';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const coursesDir = path.join(root, 'courses');

let problems = 0;
const report = (file: string, message: string) => {
  problems += 1;
  console.error(`ERROR ${path.relative(root, file)}: ${message}`);
};

// Looks like chess notation (SAN or castling), as opposed to a plan label
// like "Trade queens and simplify".
const SAN_LIKE = /^(O-O(-O)?|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](=[QRBN])?)[+#]?$/;
const SQUARE_RE = /^[a-h][1-8]$/;
const ARROW_RE = /^[a-h][1-8]\s*-\s*[a-h][1-8]$/;

function checkFence(file: string, body: string, where: string) {
  let fen = '';
  const listVals = (value: string) => value.split(',').map((s) => s.trim()).filter(Boolean);
  for (const rawLine of body.split('\n')) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const match = /^([A-Za-z]+):\s*(.*)$/.exec(line);
    if (!match) {
      if (!fen) fen = line;
      continue;
    }
    const key = match[1].toLowerCase();
    const value = match[2].trim();
    if (key === 'fen') fen = value;
    else if (key === 'squares') {
      for (const square of listVals(value)) {
        if (!SQUARE_RE.test(square)) report(file, `${where}: bad square "${square}"`);
      }
    } else if (key === 'arrows' || key === 'lastmove') {
      for (const arrow of key === 'arrows' ? listVals(value) : [value]) {
        if (!ARROW_RE.test(arrow)) report(file, `${where}: bad arrow "${arrow}"`);
      }
    } else if (!['orientation', 'coords', 'caption', 'size'].includes(key)) {
      report(file, `${where}: unknown chess-fence key "${key}"`);
    }
  }
  if (!fen) {
    report(file, `${where}: chess fence has no FEN`);
    return;
  }
  if (!parseFen(fen, { requireKings: false })) {
    report(file, `${where}: invalid FEN "${fen}"`);
  }
}

function checkFencesInText(file: string, text: string) {
  const fenceRe = /```chess\r?\n([\s\S]*?)```/g;
  let match: RegExpExecArray | null;
  let index = 0;
  while ((match = fenceRe.exec(text)) !== null) {
    index += 1;
    checkFence(file, match[1], `chess fence #${index}`);
  }
}

interface RawScenario {
  id?: string;
  setup?: { fen?: string; squares?: string[]; arrows?: string[]; lastMove?: string };
  learn?: Array<{ say?: string; show?: { squares?: string[]; arrows?: string[] }; check?: { answer?: unknown } }>;
  decision?: { options?: Array<{ action?: string; verdict?: string; why?: string }> };
  note?: string;
}

function checkGameYaml(file: string) {
  const raw = yaml.load(fs.readFileSync(file, 'utf-8')) as {
    variant?: string;
    scenarios?: RawScenario[];
    freePlay?: { positions?: Array<{ name?: string; fen?: string }> };
  } | null;
  if (!raw || raw.variant !== 'chess') return;

  for (const position of raw.freePlay?.positions ?? []) {
    if (position.fen && !parseFen(position.fen)) {
      report(file, `freePlay position "${position.name}": invalid FEN "${position.fen}"`);
    }
  }

  for (const scenario of raw.scenarios ?? []) {
    const id = scenario.id ?? '(missing id)';
    const fen = scenario.setup?.fen;
    if (!fen) {
      report(file, `${id}: setup.fen missing`);
      continue;
    }
    const pos = parseFen(fen);
    if (!pos) {
      report(file, `${id}: invalid FEN "${fen}"`);
      continue;
    }
    // A playable decision point should not already be a finished game, and
    // the side NOT to move must not be in check (illegal position).
    const enemy = pos.turn === 'w' ? 'b' : 'w';
    if (inCheck(pos, enemy)) {
      report(file, `${id}: side not to move is in check — illegal position`);
    }
    if (legalMoves(pos).length === 0) {
      report(file, `${id}: position has no legal moves (already mate/stalemate)`);
    }

    for (const option of scenario.decision?.options ?? []) {
      const action = (option.action ?? '').trim();
      if (!SAN_LIKE.test(action)) continue; // plan-style label, nothing to verify
      const move = parseSan(pos, action);
      if (!move) {
        report(file, `${id}: option "${action}" is not a legal move in ${fen}`);
        continue;
      }
      const canonical = toSan(pos, move);
      if (canonical !== action) {
        report(file, `${id}: option "${action}" should be written "${canonical}" (checks/mates/disambiguation must match)`);
        continue;
      }
      const after = applyMove(pos, move);
      const givesCheck = inCheck(after, after.turn);
      const isMate = givesCheck && legalMoves(after).length === 0;
      if (action.endsWith('#') && !isMate) report(file, `${id}: "${action}" claims mate but is not mate`);
      if (action.endsWith('+') && (!givesCheck || isMate)) {
        report(file, `${id}: "${action}" claims check but ${givesCheck ? 'is actually mate' : 'gives no check'}`);
      }
    }

    for (const listName of ['squares', 'arrows'] as const) {
      const values = scenario.setup?.[listName] ?? [];
      for (const value of values) {
        const re = listName === 'squares' ? SQUARE_RE : ARROW_RE;
        if (!re.test(value)) report(file, `${id}: setup.${listName} entry "${value}" malformed`);
      }
    }
    for (const [stepIndex, step] of (scenario.learn ?? []).entries()) {
      for (const square of step.show?.squares ?? []) {
        if (!SQUARE_RE.test(square)) report(file, `${id}: learn[${stepIndex}].show square "${square}" malformed`);
      }
      for (const arrow of step.show?.arrows ?? []) {
        if (!ARROW_RE.test(arrow)) report(file, `${id}: learn[${stepIndex}].show arrow "${arrow}" malformed`);
      }
      if (step.say) checkFencesInText(file, step.say);
    }
    if (scenario.note) checkFencesInText(file, scenario.note);
    for (const option of scenario.decision?.options ?? []) {
      if (option.why) checkFencesInText(file, option.why);
    }
  }
}

function walk(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(full));
    else out.push(full);
  }
  return out;
}

const chessTracks = fs
  .readdirSync(coursesDir, { withFileTypes: true })
  .filter((e) => e.isDirectory() && e.name.startsWith('chess'))
  .map((e) => path.join(coursesDir, e.name));

if (chessTracks.length === 0) {
  console.log('No chess-* course directories found.');
  process.exit(0);
}

let filesChecked = 0;
for (const track of chessTracks) {
  for (const file of walk(track)) {
    filesChecked += 1;
    if (file.endsWith('game.yaml')) {
      checkGameYaml(file);
      continue;
    }
    if (file.endsWith('.md') || file.endsWith('.yaml')) {
      checkFencesInText(file, fs.readFileSync(file, 'utf-8'));
    }
  }
}

if (problems > 0) {
  console.error(`\n${problems} problem(s) across ${chessTracks.length} track(s).`);
  process.exit(1);
}
console.log(`All chess content checks passed (${filesChecked} files, ${chessTracks.length} track(s)).`);
