/**
 * POST /api/game/[trackSlug]/[problemSlug]/coach
 *
 * AI Coach mode for practice-game modules: the learner writes out their
 * reasoning for one scenario, and the tutor model grades that written line
 * against the authored ideal note. Returns a structured verdict as JSON.
 *
 * This reuses the tutor's OpenRouter client but not its agent loop — the
 * whole scenario (including the authored answer) is in the prompt, so there
 * is nothing for tools to fetch. The authored verdicts and ideal note are
 * intentionally included server-side only after the learner has committed to
 * an action and written a note; the endpoint never echoes the note text back
 * beyond the model's feedback.
 *
 * Requires OPENROUTER_API_KEY like the tutor; without it the client hides
 * Coach mode (it checks /api/tutor/config), and this route answers 503.
 */

import { json, error } from '@sveltejs/kit';
import type { RequestHandler } from './$types';
import { localCourseRepository } from '$lib/services/local/courseRepository.local';
import { isEnrolled } from '$lib/server/enrollments';
import { isTutorEnabled } from '$lib/server/tutor/config';
import { streamChatCompletion } from '$lib/server/tutor/openrouter';
import type { ChatMessage } from '$lib/server/tutor/openrouter';
import type {
  ChessGameSetup,
  GameCoachFeedback,
  GameScenario,
  GameSetup,
  GeometryGameSetup
} from '$lib/types/course';
import { parseFen } from '$lib/chess/engine';
import { describePosition } from '$lib/chess/diagram';

const NOTE_CHAR_LIMIT = 8000;

const POKER_SYSTEM_PROMPT = `You are a precise but encouraging poker coach. A student was shown a hand scenario and wrote out their decision-making process before (or while) choosing an action. Your job is to grade the WRITTEN REASONING against the ideal line, not just the final action: a right action for wrong reasons scores low, and a wrong action with mostly-sound reasoning scores better than a blind guess.

Evaluate:
1. Did they identify the relevant pattern and the decisive factors?
2. Are calculations correct (outs, equity, pot odds, EV, MDF, break-even %)? Small rounding is fine.
3. Do they use poker terminology correctly (equity, pot odds, implied odds, range, blockers, MDF, polarized, etc.)?
4. Did they consider what matters and skip what doesn't?

Respond with ONLY a JSON object, no markdown fences, in exactly this shape:
{"alignment": <integer 0-100>, "verdict": "<one sentence overall judgement>", "strengths": ["..."], "gaps": ["..."], "corrections": ["..."]}

"strengths": 1-3 things the student got right (empty array if none).
"gaps": 1-3 decisive considerations they missed or got wrong (empty array if none).
"corrections": specific calculation or terminology fixes, each as "they said X, but Y" (empty array if none).
Keep every string under 200 characters. Address the student as "you".`;

const CHESS_SYSTEM_PROMPT = `You are a precise but encouraging chess coach for a developing club-level player. A student was shown a position and wrote out their thinking before (or while) choosing a move or plan. Your job is to grade the WRITTEN REASONING against the ideal line, not just the final choice: the right move for wrong reasons scores low, and a wrong move backed by mostly-sound reasoning scores better than a blind guess.

Evaluate:
1. Did they identify the key features of the position (checks, captures, threats, loose pieces, the relevant pattern)?
2. Is the concrete calculation correct — do the named squares, pieces, and move sequences actually work on this board?
3. Do they use chess terminology correctly (fork, pin, skewer, discovered attack, opposition, etc.)?
4. Did they consider what matters and skip what doesn't?

Respond with ONLY a JSON object, no markdown fences, in exactly this shape:
{"alignment": <integer 0-100>, "verdict": "<one sentence overall judgement>", "strengths": ["..."], "gaps": ["..."], "corrections": ["..."]}

"strengths": 1-3 things the student got right (empty array if none).
"gaps": 1-3 decisive considerations they missed or got wrong (empty array if none).
"corrections": specific board-fact or terminology fixes, each as "you said X, but Y" (empty array if none).
Keep every string under 200 characters. Address the student as "you".`;

const GEOMETRY_SYSTEM_PROMPT = `You are a precise but encouraging drawing instructor with a strong grounding in geometry. A student was shown a drawing containing (or suspected of containing) one geometric fault, and wrote out their diagnosis before choosing an answer. Your job is to grade the WRITTEN REASONING against the ideal diagnosis, not just the final choice: naming the right fault for the wrong reason scores low, and a wrong call backed by sound geometric observation scores better than a guess.

Evaluate:
1. Did they identify the actual geometric relation at fault (convergence to a single vanishing point, the minor axis of an ellipse lying on the cylinder's axis, the horizon sitting at eye level, a shadow consistent with one light, proportional division of a receding plane)?
2. Is the reasoning geometrically correct, rather than a statement of taste? "It looks off" is not a diagnosis; "these two edges meet at two different points, so that face is not a rectangle in space" is.
3. Do they use the vocabulary correctly (vanishing point, horizon, station point, picture plane, major/minor axis, foreshortening, similar triangles)?
4. Did they say what would fix it?

Respond with ONLY a JSON object, no markdown fences, in exactly this shape:
{"alignment": <integer 0-100>, "verdict": "<one sentence overall judgement>", "strengths": ["..."], "gaps": ["..."], "corrections": ["..."]}

"strengths": 1-3 things the student got right (empty array if none).
"gaps": 1-3 decisive observations they missed or got wrong (empty array if none).
"corrections": specific geometric or terminology fixes, each as "you said X, but Y" (empty array if none).
Keep every string under 200 characters. Address the student as "you".`;

type AnySetup = GameSetup | ChessGameSetup | GeometryGameSetup;

function isChessSetup(setup: AnySetup): setup is ChessGameSetup {
  return typeof (setup as ChessGameSetup).fen === 'string';
}

function isGeometrySetup(setup: AnySetup): setup is GeometryGameSetup {
  return typeof (setup as GeometryGameSetup).geom === 'string';
}

function describeScenario(s: GameScenario): string {
  const lines: string[] = [];
  if (s.title) lines.push(`Scenario: ${s.title}`);

  if (isChessSetup(s.setup)) {
    const setup = s.setup;
    lines.push(`FEN: ${setup.fen}`);
    const pos = parseFen(setup.fen);
    if (pos) lines.push(describePosition(pos));
    if (setup.history?.length) lines.push(`Context:\n${setup.history.join('\n')}`);
  } else if (isGeometrySetup(s.setup)) {
    const setup = s.setup;
    // The figure's own source is the most faithful description available:
    // it names every point, line and circle the student can see, which is
    // exactly the vocabulary their written diagnosis should use.
    lines.push(`Figure (drawn from this source):\n${setup.geom}`);
    if (setup.history?.length) lines.push(`Context:\n${setup.history.join('\n')}`);
  } else {
    const setup = s.setup;
    lines.push(`Street: ${setup.street}`);
    if (setup.blinds) lines.push(`Blinds: ${setup.blinds}`);
    if (setup.heroPosition) lines.push(`Hero position: ${setup.heroPosition}`);
    lines.push(`Hero cards: ${setup.heroCards.join(' ')}`);
    if (setup.board?.length) lines.push(`Board: ${setup.board.join(' ')}`);
    lines.push(`Pot: $${setup.pot}`);
    if (setup.toCall) lines.push(`To call: $${setup.toCall}`);
    if (setup.heroStack) lines.push(`Hero stack: $${setup.heroStack}`);
    if (setup.villainStack) lines.push(`Villain stack: $${setup.villainStack}`);
    if (setup.history?.length) lines.push(`Action so far:\n${setup.history.join('\n')}`);
  }

  lines.push(`Decision prompt: ${s.decision.prompt}`);
  lines.push(
    `Available actions and their authored evaluation:\n` +
      s.decision.options
        .map((o) => `- ${o.action} [${o.verdict}]: ${o.why}`)
        .join('\n')
  );
  if (s.note) lines.push(`Ideal reasoning (the reference line):\n${s.note}`);
  return lines.join('\n');
}

function parseFeedback(text: string): GameCoachFeedback | null {
  // Models occasionally wrap the JSON in fences or prepend a sentence; pull
  // out the outermost object before parsing.
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start === -1 || end <= start) return null;
  try {
    const parsed = JSON.parse(text.slice(start, end + 1)) as Record<string, unknown>;
    const strs = (v: unknown): string[] =>
      Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string').slice(0, 5) : [];
    const alignment = typeof parsed.alignment === 'number' ? parsed.alignment : NaN;
    if (!Number.isFinite(alignment) || typeof parsed.verdict !== 'string') return null;
    return {
      alignment: Math.max(0, Math.min(100, Math.round(alignment))),
      verdict: parsed.verdict,
      strengths: strs(parsed.strengths),
      gaps: strs(parsed.gaps),
      corrections: strs(parsed.corrections)
    };
  } catch {
    return null;
  }
}

export const POST: RequestHandler = async ({ locals, params, request }) => {
  if (!(await isEnrolled(locals.user!.id, params.trackSlug))) {
    error(403, 'not enrolled in this track');
  }
  if (!isTutorEnabled()) {
    error(503, 'The AI coach needs the tutor to be configured (OPENROUTER_API_KEY).');
  }
  const problem = await localCourseRepository.getProblem(params.trackSlug, params.problemSlug);
  if (!problem || problem.type !== 'game') {
    error(404, 'practice game not found');
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'invalid JSON body' }, { status: 400 });
  }
  const o = (body ?? {}) as Record<string, unknown>;
  if (typeof o.scenarioId !== 'string' || typeof o.note !== 'string' || typeof o.action !== 'string') {
    return json({ error: 'expected { scenarioId, action, note }' }, { status: 400 });
  }
  const note = o.note.trim().slice(0, NOTE_CHAR_LIMIT);
  if (!note) return json({ error: 'write your reasoning first' }, { status: 400 });

  const scenario = (problem.game?.scenarios ?? []).find((s) => s.id === o.scenarioId);
  if (!scenario) {
    return json({ error: `unknown scenario "${o.scenarioId}"` }, { status: 400 });
  }

  const messages: ChatMessage[] = [
    {
      role: 'system',
      content:
        problem.game?.variant === 'geometry'
          ? GEOMETRY_SYSTEM_PROMPT
          : problem.game?.variant === 'chess'
            ? CHESS_SYSTEM_PROMPT
            : POKER_SYSTEM_PROMPT
    },
    {
      role: 'user',
      content: `${describeScenario(scenario)}\n\nStudent's chosen action: ${o.action}\n\nStudent's written reasoning:\n"""\n${note}\n"""`
    }
  ];

  // Abort upstream generation if the browser goes away.
  const abort = new AbortController();
  request.signal.addEventListener('abort', () => abort.abort(), { once: true });

  let text = '';
  try {
    for await (const event of streamChatCompletion(messages, { signal: abort.signal })) {
      if (event.kind === 'text') text += event.text;
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return json({ error: `The coach could not respond. ${message}` }, { status: 502 });
  }

  const feedback = parseFeedback(text);
  if (!feedback) {
    // Still useful: show the prose as-is rather than throwing the turn away.
    const fallback: GameCoachFeedback = {
      alignment: 0,
      verdict: '',
      strengths: [],
      gaps: [],
      corrections: [],
      raw: text.trim()
    };
    return json({ feedback: fallback });
  }
  return json({ feedback });
};
