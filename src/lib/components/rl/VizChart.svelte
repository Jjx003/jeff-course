<script lang="ts">
  /**
   * VizChart — one live learning-curve chart.
   *
   * Renders a named metric series as an SVG line, growing as telemetry
   * arrives. Noisy series (per-episode returns) automatically get a running-
   * mean overlay: the raw line fades back, the smoothed line carries the
   * story. Axis ranges rescale automatically.
   */
  import type { VizMetricPoint } from '$lib/rl/protocol.js';

  interface Props {
    title: string;
    points: VizMetricPoint[];
    color?: string;
  }

  let { title, points, color = '#60a5fa' }: Props = $props();

  const W = 320;
  const H = 150;
  const PAD = { l: 42, r: 10, t: 8, b: 22 };

  /** Cap the drawn points so the path stays cheap even for long runs. */
  let drawn = $derived.by<VizMetricPoint[]>(() => {
    if (points.length <= 600) return points;
    const stride = Math.ceil(points.length / 600);
    return points.filter((_, i) => i % stride === 0 || i === points.length - 1);
  });

  let xDomain = $derived.by<[number, number]>(() => {
    if (!drawn.length) return [0, 1];
    let min = drawn[0].x;
    let max = drawn[0].x;
    for (const p of drawn) {
      if (p.x < min) min = p.x;
      if (p.x > max) max = p.x;
    }
    return min === max ? [min - 1, max + 1] : [min, max];
  });

  let yDomain = $derived.by<[number, number]>(() => {
    if (!drawn.length) return [0, 1];
    let min = drawn[0].y;
    let max = drawn[0].y;
    for (const p of drawn) {
      if (p.y < min) min = p.y;
      if (p.y > max) max = p.y;
    }
    if (min === max) return [min - 1, max + 1];
    const pad = (max - min) * 0.08;
    return [min - pad, max + pad];
  });

  function sx(x: number): number {
    const [a, b] = xDomain;
    return PAD.l + ((x - a) / (b - a)) * (W - PAD.l - PAD.r);
  }
  function sy(y: number): number {
    const [a, b] = yDomain;
    return H - PAD.b - ((y - a) / (b - a)) * (H - PAD.t - PAD.b);
  }

  function pathFor(pts: VizMetricPoint[]): string {
    if (!pts.length) return '';
    return pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('');
  }

  /** Running mean; only bothers when the series is long enough to be noisy. */
  let smoothed = $derived.by<VizMetricPoint[]>(() => {
    if (drawn.length < 40) return [];
    const win = Math.max(5, Math.round(drawn.length / 25));
    const out: VizMetricPoint[] = [];
    let sum = 0;
    for (let i = 0; i < drawn.length; i++) {
      sum += drawn[i].y;
      if (i >= win) sum -= drawn[i - win].y;
      out.push({ x: drawn[i].x, y: sum / Math.min(i + 1, win) });
    }
    return out;
  });

  let rawPath = $derived(pathFor(drawn));
  let smoothPath = $derived(pathFor(smoothed));

  function fmtTick(v: number): string {
    const abs = Math.abs(v);
    if (abs >= 10000) return v.toExponential(0);
    if (abs >= 100 || Number.isInteger(v)) return v.toFixed(0);
    if (abs >= 1) return v.toFixed(1);
    return v.toFixed(2);
  }

  let yTicks = $derived.by(() => {
    const [a, b] = yDomain;
    return [a, (a + b) / 2, b].map((v) => ({ v, y: sy(v) }));
  });
  let xTicks = $derived.by(() => {
    const [a, b] = xDomain;
    return [a, (a + b) / 2, b].map((v) => ({ v, x: sx(v) }));
  });

  let latest = $derived(points.length ? points[points.length - 1] : null);
</script>

<div class="chart-card">
  <div class="chart-head">
    <span class="chart-title">{title}</span>
    {#if latest}
      <span class="chart-latest">{fmtTick(latest.y)}</span>
    {/if}
  </div>
  <svg viewBox="0 0 {W} {H}" class="chart-svg" role="img" aria-label="{title} learning curve">
    <!-- gridlines + y labels -->
    {#each yTicks as t (t.v)}
      <line x1={PAD.l} y1={t.y} x2={W - PAD.r} y2={t.y} class="gridline" />
      <text x={PAD.l - 5} y={t.y + 3} class="tick tick-y">{fmtTick(t.v)}</text>
    {/each}
    {#each xTicks as t (t.v)}
      <text x={t.x} y={H - 6} class="tick tick-x">{fmtTick(t.v)}</text>
    {/each}
    {#if drawn.length === 1}
      <circle cx={sx(drawn[0].x)} cy={sy(drawn[0].y)} r="2.5" fill={color} />
    {:else}
      <path d={rawPath} fill="none" stroke={color} stroke-width={smoothed.length ? 1 : 1.6} opacity={smoothed.length ? 0.3 : 1} />
      {#if smoothed.length}
        <path d={smoothPath} fill="none" stroke={color} stroke-width="1.8" />
      {/if}
    {/if}
  </svg>
</div>

<style>
  .chart-card {
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg2));
    padding: 0.5rem 0.625rem 0.25rem;
    min-width: 0;
  }
  .chart-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0 0.125rem 0.25rem;
  }
  .chart-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-400));
    text-transform: capitalize;
  }
  .chart-latest {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: rgb(var(--jc-slate-200));
  }
  .chart-svg {
    display: block;
    width: 100%;
    height: auto;
  }
  .gridline {
    stroke: rgb(var(--jc-slate-800));
    stroke-width: 0.5;
  }
  .tick {
    fill: rgb(var(--jc-slate-600));
    font-size: 8.5px;
    font-family: 'JetBrains Mono', monospace;
  }
  .tick-y { text-anchor: end; }
  .tick-x { text-anchor: middle; }
</style>
