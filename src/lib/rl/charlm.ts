/**
 * Character-level bigram policy sampling — CLIENT-SAFE mirror of the tiny
 * "language model as a policy" used by the RL-for-LLMs labs.
 *
 * The trained artifact is a logits table of shape (V+1, V) over a vocabulary
 * of V characters: row 0 is the beginning-of-sequence context, row i+1 the
 * context "previous character was vocab[i]". The Lab playground samples
 * fresh generations from it in the browser, so the learner can keep poking
 * the trained policy after the run finishes.
 *
 * Keep identical to the Python sampler in the course starters.
 */

import type { VizPolicy } from './protocol.js';

export interface BigramPolicy {
  vocab: string;
  /** (V+1) x V logits; row 0 = start-of-sequence context. */
  logits: number[][];
  /** Generation length used in training. */
  length: number;
}

export function parseBigramPolicy(policy: VizPolicy): BigramPolicy | null {
  if (policy.kind !== 'bigram') return null;
  const vocab = policy.vocab;
  const logits = policy.logits;
  if (typeof vocab !== 'string' || vocab.length === 0) return null;
  if (!Array.isArray(logits) || logits.length !== vocab.length + 1) return null;
  if (!logits.every((row) => Array.isArray(row) && row.length === vocab.length && row.every((v) => typeof v === 'number'))) {
    return null;
  }
  const length = typeof policy.length === 'number' && policy.length > 0 ? Math.min(policy.length, 200) : 12;
  return { vocab, logits: logits as number[][], length };
}

function softmaxSample(logits: number[], temperature: number, rand: () => number): number {
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp((z - max) / Math.max(temperature, 1e-6)));
  const total = exps.reduce((a, b) => a + b, 0);
  let r = rand() * total;
  for (let i = 0; i < exps.length; i++) {
    r -= exps[i];
    if (r <= 0) return i;
  }
  return exps.length - 1;
}

/** Sample one generation from the trained bigram policy. */
export function sampleBigram(
  policy: BigramPolicy,
  temperature = 1.0,
  rand: () => number = Math.random
): string {
  let prev = 0; // BOS row
  const out: string[] = [];
  for (let t = 0; t < policy.length; t++) {
    const idx = softmaxSample(policy.logits[prev], temperature, rand);
    out.push(policy.vocab[idx]);
    prev = idx + 1;
  }
  return out.join('');
}
