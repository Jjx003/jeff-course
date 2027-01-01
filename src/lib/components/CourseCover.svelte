<script module lang="ts">
  // Motif geometry and palettes are constant, so they are computed once per
  // module load and shared by every cover on the page.
  type Palette = { c1: string; c2: string; c3: string };
  type Kind =
    | 'chess'
    | 'geometry'
    | 'poker'
    | 'neural'
    | 'chip'
    | 'database'
    | 'helix'
    | 'molecule'
    | 'lattice'
    | 'supply'
    | 'fallback';

  // slug → motif. Prefixes cover the family tracks (chess-*, geometry-*).
  function kindFor(s: string): Kind {
    if (s.startsWith('chess')) return 'chess';
    if (s.startsWith('geometry')) return 'geometry';
    if (s === 'poker-theory') return 'poker';
    if (s === 'database-implementation') return 'database';
    if (s === 'number-theory') return 'lattice';
    if (s === 'supply-chain-systems') return 'supply';
    if (s === 'gpu-cuda-fundamentals' || s === 'semiconductor-pipeline') return 'chip';
    if (s === 'protein-folding' || s === 'ml-structural-biology') return 'helix';
    if (s === 'biochem-warmup' || s === 'immunology') return 'molecule';
    if (
      s === 'tensors' ||
      s === 'reinforcement-learning' ||
      s === 'generalization' ||
      s === 'model-optimization-systems' ||
      s === 'ai-lab-interviews'
    )
      return 'neural';
    return 'fallback';
  }

  // Palettes are token *names*; the <svg> exposes them as --c1/--c2/--c3 so every
  // motif can read rgb(var(--c1) / a) without per-motif colour wiring.
  const PALETTES: Record<Kind, Palette> = {
    chess: { c1: 'amber-400', c2: 'orange-300', c3: 'slate-400' },
    geometry: { c1: 'sky-400', c2: 'indigo-300', c3: 'slate-400' },
    poker: { c1: 'emerald-400', c2: 'rose-400', c3: 'amber-300' },
    neural: { c1: 'violet-400', c2: 'sky-400', c3: 'indigo-300' },
    chip: { c1: 'teal-400', c2: 'emerald-300', c3: 'sky-400' },
    database: { c1: 'blue-400', c2: 'indigo-300', c3: 'sky-400' },
    helix: { c1: 'emerald-400', c2: 'teal-300', c3: 'sky-400' },
    molecule: { c1: 'violet-400', c2: 'teal-300', c3: 'indigo-300' },
    lattice: { c1: 'indigo-400', c2: 'amber-300', c3: 'sky-400' },
    supply: { c1: 'amber-400', c2: 'sky-400', c3: 'emerald-300' },
    fallback: { c1: 'blue-400', c2: 'violet-400', c3: 'sky-400' }
  };

  const range = (n: number): number[] => Array.from({ length: n }, (_, i) => i);

  // Layered graph used by the neural motif.
  const NEURAL = (() => {
    const layers = [
      { x: 70, ys: [70, 120, 170] },
      { x: 150, ys: [55, 100, 145, 190] },
      { x: 230, ys: [80, 130, 180] }
    ];
    const edges: { x1: number; y1: number; x2: number; y2: number }[] = [];
    for (let i = 0; i < layers.length - 1; i++) {
      for (const y1 of layers[i].ys) {
        for (const y2 of layers[i + 1].ys) {
          edges.push({ x1: layers[i].x, y1, x2: layers[i + 1].x, y2 });
        }
      }
    }
    return { layers, edges };
  })();

  // Ulam-ish dot field; a handful are circled like "primes".
  const LATTICE = (() => {
    const cols = 8;
    const rows = 6;
    const gap = 34;
    const x0 = 40;
    const y0 = 30;
    const dots: { x: number; y: number; prime: boolean }[] = [];
    const primes = new Set([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]);
    let n = 1;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        dots.push({ x: x0 + c * gap, y: y0 + r * gap, prime: primes.has(n) });
        n++;
      }
    }
    return dots;
  })();

  // Double-helix sample points.
  const HELIX = (() => {
    const pts = range(13).map((i) => {
      const t = i / 12;
      const y = 20 + t * 180;
      const phase = t * Math.PI * 3;
      return { y, x1: 150 + Math.sin(phase) * 58, x2: 150 - Math.sin(phase) * 58 };
    });
    return pts;
  })();

  const HEX = range(6).map((i) => {
    const a = (Math.PI / 3) * i - Math.PI / 2;
    return { x: 150 + Math.cos(a) * 52, y: 110 + Math.sin(a) * 52 };
  });
  const HEX_PATH = HEX.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ') + ' Z';
  const helixPath = (key: 'x1' | 'x2'): string =>
    'M' + HELIX.map((p) => `${p[key].toFixed(1)} ${p.y.toFixed(1)}`).join(' L');
  const HELIX_A = helixPath('x1');
  const HELIX_B = helixPath('x2');

  // Dark squares of the chess board.
  const CHESS = range(35)
    .map((i) => ({ r: Math.floor(i / 7), c: i % 7 }))
    .filter(({ r, c }) => (r + c) % 2 === 0)
    .map(({ r, c }) => ({ x: 20 + c * 38, y: 30 + r * 38 }));

  const SUPPLY = [
    { x: 54, y: 168 },
    { x: 112, y: 70 },
    { x: 178, y: 150 },
    { x: 244, y: 58 },
    { x: 210, y: 188 }
  ];
</script>

<script lang="ts">
  /**
   * CourseCover — decorative, handcrafted SVG artwork for a course.
   *
   * Takes a `slug` and picks a subject-specific motif and a palette drawn
   * entirely from theme tokens, fills its parent, and never emits colliding
   * gradient/pattern ids. `fit="cover"` (default) crops the motif to fill the box;
   * `fit="contain"` keeps the whole motif visible and lets the background bleed to
   * the edges, for boxes much wider than the 300x220 artwork.
   * Interaction is a single, slow parallax drift that is disabled under
   * prefers-reduced-motion.
   *
   * The artwork is purely decorative, so the <svg> is aria-hidden.
   */

  let { slug = '', fit = 'cover' }: { slug?: string; fit?: 'cover' | 'contain' } = $props();

  // Unique per instance and identical on server and client, so gradient / pattern
  // ids neither collide nor change during hydration.
  const uid = $props.id();

  const kind = $derived(kindFor(slug));
  const pal = $derived(PALETTES[kind]);
  const styleVars = $derived(
    `--c1: var(--jc-${pal.c1}); --c2: var(--jc-${pal.c2}); --c3: var(--jc-${pal.c3});`
  );
</script>

<svg
  class="course-cover"
  viewBox="0 0 300 220"
  preserveAspectRatio={fit === 'contain' ? 'xMidYMid meet' : 'xMidYMid slice'}
  style={styleVars}
  aria-hidden="true"
  focusable="false"
  role="presentation"
>
  <defs>
    <linearGradient id="{uid}-g" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="300" y2="220">
      <stop offset="0" stop-color="rgb(var(--c1) / 0.26)" />
      <stop offset="0.55" stop-color="rgb(var(--c2) / 0.12)" />
      <stop offset="1" stop-color="rgb(var(--c3) / 0.04)" />
    </linearGradient>
    <pattern id="{uid}-dots" width="16" height="16" patternUnits="userSpaceOnUse">
      <circle cx="1.2" cy="1.2" r="1.2" fill="rgb(var(--c3) / 0.16)" />
    </pattern>
    <radialGradient id="{uid}-glow" gradientUnits="userSpaceOnUse" cx="150" cy="88" r="180">
      <stop offset="0" stop-color="rgb(var(--c1) / 0.3)" />
      <stop offset="1" stop-color="rgb(var(--c1) / 0)" />
    </radialGradient>
  </defs>

  <!-- Base + engraving ground; oversized so it bleeds past the viewBox in contain mode -->
  <rect x="-1500" y="-800" width="3300" height="1820" fill="rgb(var(--jc-bg4))" />
  <rect x="-1500" y="-800" width="3300" height="1820" fill="url(#{uid}-dots)" />
  <rect x="-1500" y="-800" width="3300" height="1820" fill="url(#{uid}-g)" />
  <rect x="-1500" y="-800" width="3300" height="1820" fill="url(#{uid}-glow)" />

  <g
    class="cc-drift"
    fill="none"
    stroke-linecap="round"
    stroke-linejoin="round"
  >
    {#if kind === 'chess'}
      <!-- checker field + a knight's L -->
      {#each CHESS as sq}
        <rect x={sq.x} y={sq.y} width="38" height="38" fill="rgb(var(--c3) / 0.1)" stroke="none" />
      {/each}
      <rect x="20" y="30" width="266" height="190" stroke="rgb(var(--c3) / 0.4)" stroke-width="1.5" />
      <path
        d="M96 182 L96 96 L134 96 L134 58 L172 58"
        stroke="rgb(var(--c1))"
        stroke-width="3"
        stroke-dasharray="2 9"
      />
      <circle cx="96" cy="182" r="7" fill="rgb(var(--c1))" stroke="none" />
      <circle cx="172" cy="58" r="7" fill="rgb(var(--c2))" stroke="none" />
      <path d="M134 96 l8 -5 l0 10 Z" fill="rgb(var(--c1) / 0.8)" stroke="none" />
    {:else if kind === 'geometry'}
      <!-- compass arcs, inscribed triangle, straightedge -->
      <circle cx="150" cy="112" r="72" stroke="rgb(var(--c3) / 0.5)" stroke-width="1.4" />
      <path d="M150 40 A72 72 0 0 1 212 148" stroke="rgb(var(--c1))" stroke-width="2.4" />
      <path d="M86 150 L214 150 L150 42 Z" stroke="rgb(var(--c2) / 0.8)" stroke-width="1.6" />
      <path d="M48 196 L252 150" stroke="rgb(var(--c3) / 0.6)" stroke-width="1.4" />
      {#each range(8) as i}
        <line
          x1={56 + i * 25}
          y1={193 - i * 5.6}
          x2={56 + i * 25}
          y2={186 - i * 5.6}
          stroke="rgb(var(--c3) / 0.6)"
          stroke-width="1"
        />
      {/each}
      <circle cx="150" cy="42" r="4.5" fill="rgb(var(--c1))" stroke="none" />
      <circle cx="150" cy="112" r="3.5" fill="rgb(var(--c2))" stroke="none" />
    {:else if kind === 'poker'}
      <!-- fanned cards + four suits -->
      {#each [-16, 0, 16] as rot}
        <rect
          x="110"
          y="120"
          width="80"
          height="108"
          rx="9"
          transform="rotate({rot} 150 168)"
          fill="rgb(var(--jc-bg6) / 0.8)"
          stroke="rgb(var(--c3) / 0.5)"
          stroke-width="1.4"
        />
      {/each}
      <!-- spade -->
      <path
        d="M60 52 C48 64 40 72 40 82 a10 10 0 0 0 18 6 c-1 6 -4 9 -7 12 l18 0 c-3 -3 -6 -6 -7 -12 a10 10 0 0 0 18 -6 c0 -10 -8 -18 -20 -30 Z"
        fill="rgb(var(--c1) / 0.9)"
        stroke="none"
      />
      <!-- heart -->
      <path
        d="M236 50 a13 13 0 0 1 22 0 a13 13 0 0 1 22 0 c0 14 -22 28 -22 28 s-22 -14 -22 -28 Z"
        transform="translate(-16 2) scale(0.78) translate(58 8)"
        fill="rgb(var(--c2))"
        stroke="none"
      />
      <!-- diamond -->
      <path d="M248 150 l14 20 l-14 20 l-14 -20 Z" fill="rgb(var(--c2) / 0.85)" stroke="none" />
      <!-- club -->
      <g transform="translate(52 150)" fill="rgb(var(--c1) / 0.9)" stroke="none">
        <circle cx="0" cy="-8" r="8" />
        <circle cx="-9" cy="6" r="8" />
        <circle cx="9" cy="6" r="8" />
        <path d="M-3 8 h6 l3 18 h-12 Z" />
      </g>
    {:else if kind === 'neural'}
      {#each NEURAL.edges as e}
        <line
          x1={e.x1}
          y1={e.y1}
          x2={e.x2}
          y2={e.y2}
          stroke="rgb(var(--c3) / 0.3)"
          stroke-width="1"
        />
      {/each}
      {#each NEURAL.layers as layer, li}
        {#each layer.ys as y}
          <circle
            cx={layer.x}
            cy={y}
            r="8"
            fill="rgb(var(--jc-bg4))"
            stroke={li === 1 ? 'rgb(var(--c1))' : 'rgb(var(--c2))'}
            stroke-width="2"
          />
        {/each}
      {/each}
    {:else if kind === 'chip'}
      <!-- die with pins + routing traces -->
      <rect x="90" y="52" width="120" height="120" rx="8" stroke="rgb(var(--c1))" stroke-width="2" />
      <rect x="116" y="78" width="68" height="68" rx="4" fill="rgb(var(--c1) / 0.12)" stroke="rgb(var(--c2) / 0.7)" stroke-width="1.4" />
      {#each range(5) as i}
        <line x1={106 + i * 24} y1="40" x2={106 + i * 24} y2="52" stroke="rgb(var(--c3) / 0.7)" stroke-width="2" />
        <line x1={106 + i * 24} y1="172" x2={106 + i * 24} y2="184" stroke="rgb(var(--c3) / 0.7)" stroke-width="2" />
        <line x1="78" y1={66 + i * 24} x2="90" y2={66 + i * 24} stroke="rgb(var(--c3) / 0.7)" stroke-width="2" />
        <line x1="210" y1={66 + i * 24} x2="222" y2={66 + i * 24} stroke="rgb(var(--c3) / 0.7)" stroke-width="2" />
      {/each}
      <path d="M150 78 L150 60 M134 112 L104 112 M184 130 L206 130" stroke="rgb(var(--c2))" stroke-width="1.4" />
      <circle cx="150" cy="112" r="6" fill="rgb(var(--c1))" stroke="none" />
    {:else if kind === 'database'}
      {#each [140, 96, 52] as top, i}
        <g stroke="rgb(var(--c1))" stroke-width="2">
          <ellipse cx="150" cy={top} rx="70" ry="20" fill="rgb(var(--c1) / 0.12)" />
          <path d={`M80 ${top} L80 ${top + 36}`} />
          <path d={`M220 ${top} L220 ${top + 36}`} />
          <path
            d={`M80 ${top + 36} A70 20 0 0 0 220 ${top + 36}`}
            stroke="rgb(var(--c2) / 0.8)"
          />
        </g>
      {/each}
    {:else if kind === 'helix'}
      <path
        d={HELIX_A}
        stroke="rgb(var(--c1))"
        stroke-width="2.4"
      />
      <path
        d={HELIX_B}
        stroke="rgb(var(--c2))"
        stroke-width="2.4"
      />
      {#each HELIX as p, i}
        {#if i % 2 === 0}
          <line x1={p.x1} y1={p.y} x2={p.x2} y2={p.y} stroke="rgb(var(--c3) / 0.55)" stroke-width="1.3" />
          <circle cx={p.x1} cy={p.y} r="3.5" fill="rgb(var(--c1))" stroke="none" />
          <circle cx={p.x2} cy={p.y} r="3.5" fill="rgb(var(--c2))" stroke="none" />
        {/if}
      {/each}
    {:else if kind === 'molecule'}
      <path d={HEX_PATH} stroke="rgb(var(--c1))" stroke-width="2.2" />
      <path d={HEX_PATH} stroke="rgb(var(--c2) / 0.5)" stroke-width="1" transform="scale(0.76) translate(47 35)" />
      {#each HEX as p, i}
        <line
          x1={p.x}
          y1={p.y}
          x2={150 + (p.x - 150) * 1.5}
          y2={110 + (p.y - 110) * 1.5}
          stroke="rgb(var(--c3) / 0.55)"
          stroke-width="1.4"
        />
        <circle cx={150 + (p.x - 150) * 1.5} cy={110 + (p.y - 110) * 1.5} r="5.5" fill={i % 2 ? 'rgb(var(--c2))' : 'rgb(var(--c1))'} stroke="none" />
      {/each}
      <circle cx="150" cy="110" r="4" fill="rgb(var(--c3) / 0.8)" stroke="none" />
    {:else if kind === 'lattice'}
      <path
        d="M40 30 h238 M40 30 a150 150 0 0 1 238 200"
        stroke="rgb(var(--c2) / 0.35)"
        stroke-width="1.2"
      />
      {#each LATTICE as d}
        {#if d.prime}
          <circle cx={d.x} cy={d.y} r="6.5" stroke="rgb(var(--c1))" stroke-width="1.8" />
          <circle cx={d.x} cy={d.y} r="2" fill="rgb(var(--c1))" stroke="none" />
        {:else}
          <circle cx={d.x} cy={d.y} r="2" fill="rgb(var(--c3) / 0.5)" stroke="none" />
        {/if}
      {/each}
    {:else if kind === 'supply'}
      <path
        d="M54 168 C90 120 96 96 112 70 S160 120 178 150 S222 90 244 58"
        stroke="rgb(var(--c2))"
        stroke-width="2"
        stroke-dasharray="3 8"
      />
      <path d="M178 150 L210 188" stroke="rgb(var(--c3) / 0.6)" stroke-width="1.6" stroke-dasharray="3 8" />
      {#each SUPPLY as n, i}
        <circle cx={n.x} cy={n.y} r="9" fill="rgb(var(--jc-bg4))" stroke={i === 0 ? 'rgb(var(--c1))' : 'rgb(var(--c3))'} stroke-width="2" />
        <circle cx={n.x} cy={n.y} r="3" fill={i === 0 ? 'rgb(var(--c1))' : 'rgb(var(--c2))'} stroke="none" />
      {/each}
    {:else}
      <!-- fallback: orbits -->
      <circle cx="150" cy="112" r="30" stroke="rgb(var(--c3) / 0.5)" stroke-width="1.4" />
      <ellipse cx="150" cy="112" rx="86" ry="36" stroke="rgb(var(--c1))" stroke-width="1.8" transform="rotate(-20 150 112)" />
      <ellipse cx="150" cy="112" rx="86" ry="36" stroke="rgb(var(--c2) / 0.8)" stroke-width="1.6" transform="rotate(34 150 112)" />
      <circle cx="150" cy="112" r="10" fill="rgb(var(--c1))" stroke="none" />
      <circle cx="222" cy="90" r="5" fill="rgb(var(--c2))" stroke="none" />
      <circle cx="84" cy="138" r="4" fill="rgb(var(--c3))" stroke="none" />
    {/if}
  </g>
</svg>

<style>
  .course-cover {
    display: block;
    width: 100%;
    height: 100%;
  }
  @media (prefers-reduced-motion: no-preference) {
    .cc-drift {
      transition: transform 900ms cubic-bezier(0.22, 1, 0.36, 1);
    }
    .course-cover:hover .cc-drift {
      transform: translateY(-5px);
    }
  }
</style>
