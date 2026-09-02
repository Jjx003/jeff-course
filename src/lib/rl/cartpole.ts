/**
 * CartPole dynamics — CLIENT-SAFE TypeScript mirror of the Python
 * environment embedded in the reinforcement-learning course starters.
 *
 * Same equations of motion and constants as the classic control task
 * (Barto, Sutton & Anderson 1983; the Gym formulation with Euler
 * integration). The Lab tab uses this to run the learner's trained policy
 * live in the browser — including a "nudge" control that perturbs the pole
 * so you can watch the policy recover.
 *
 * Keep identical to the Python `CartPole` class in the course starters.
 */

import type { VizRunMeta } from './protocol.js';

export interface CartPoleSpec {
  gravity: number;
  massCart: number;
  massPole: number;
  /** Half the pole's length. */
  length: number;
  forceMag: number;
  /** Integration timestep, seconds. */
  tau: number;
  xThreshold: number;
  /** Radians. */
  thetaThreshold: number;
  maxSteps: number;
}

export const CARTPOLE_DEFAULTS: CartPoleSpec = {
  gravity: 9.8,
  massCart: 1.0,
  massPole: 0.1,
  length: 0.5,
  forceMag: 10.0,
  tau: 0.02,
  xThreshold: 2.4,
  thetaThreshold: (12 * Math.PI) / 180,
  maxSteps: 500
};

export function parseCartPoleSpec(meta: VizRunMeta): CartPoleSpec {
  const num = (v: unknown, fallback: number) => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
  const d = CARTPOLE_DEFAULTS;
  return {
    gravity: num(meta.gravity, d.gravity),
    massCart: num(meta.massCart, d.massCart),
    massPole: num(meta.massPole, d.massPole),
    length: num(meta.length, d.length),
    forceMag: num(meta.forceMag, d.forceMag),
    tau: num(meta.tau, d.tau),
    xThreshold: num(meta.xThreshold, d.xThreshold),
    thetaThreshold: num(meta.thetaThreshold, d.thetaThreshold),
    maxSteps: num(meta.maxSteps, d.maxSteps)
  };
}

export interface CartPoleState {
  x: number;
  xDot: number;
  theta: number;
  thetaDot: number;
}

/** Fresh episode start: small uniform noise, like the classic env. */
export function resetCartPole(rand: () => number = Math.random): CartPoleState {
  const u = () => (rand() * 2 - 1) * 0.05;
  return { x: u(), xDot: u(), theta: u(), thetaDot: u() };
}

/** One Euler step. Action 0 pushes left, 1 pushes right. */
export function stepCartPole(spec: CartPoleSpec, s: CartPoleState, action: 0 | 1): CartPoleState {
  const force = action === 1 ? spec.forceMag : -spec.forceMag;
  const totalMass = spec.massCart + spec.massPole;
  const poleMassLength = spec.massPole * spec.length;
  const cosTheta = Math.cos(s.theta);
  const sinTheta = Math.sin(s.theta);

  const temp = (force + poleMassLength * s.thetaDot * s.thetaDot * sinTheta) / totalMass;
  const thetaAcc =
    (spec.gravity * sinTheta - cosTheta * temp) /
    (spec.length * (4.0 / 3.0 - (spec.massPole * cosTheta * cosTheta) / totalMass));
  const xAcc = temp - (poleMassLength * thetaAcc * cosTheta) / totalMass;

  return {
    x: s.x + spec.tau * s.xDot,
    xDot: s.xDot + spec.tau * xAcc,
    theta: s.theta + spec.tau * s.thetaDot,
    thetaDot: s.thetaDot + spec.tau * thetaAcc
  };
}

export function cartPoleDone(spec: CartPoleSpec, s: CartPoleState): boolean {
  return Math.abs(s.x) > spec.xThreshold || Math.abs(s.theta) > spec.thetaThreshold;
}

/**
 * Action from a linear-softmax policy: logits = W · [x, ẋ, θ, θ̇] with W of
 * shape (2, 4). Greedy (argmax) playback, which is what you want to watch.
 */
export function linearPolicyAction(w: number[][], s: CartPoleState): 0 | 1 {
  const obs = [s.x, s.xDot, s.theta, s.thetaDot];
  let z0 = 0;
  let z1 = 0;
  for (let i = 0; i < 4; i++) {
    z0 += (w[0]?.[i] ?? 0) * obs[i];
    z1 += (w[1]?.[i] ?? 0) * obs[i];
  }
  return z1 > z0 ? 1 : 0;
}
