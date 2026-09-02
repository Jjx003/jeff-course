<script lang="ts">
  /**
   * PlayingCard — one card face (or back) for the practice table.
   *
   * `code` is compact notation: rank + suit letter, e.g. "Ah", "Td", "9s".
   * Unknown codes render as a card back, which is also what `faceDown` forces.
   * `dealDelay` staggers the deal-in animation across a board.
   */

  interface Props {
    code?: string;
    size?: 'sm' | 'md' | 'lg';
    faceDown?: boolean;
    /** ms before the deal-in animation starts. */
    dealDelay?: number;
    /** Slight rotation in degrees, for fanned hole cards. */
    tilt?: number;
  }

  let { code = '', size = 'md', faceDown = false, dealDelay = 0, tilt = 0 }: Props = $props();

  const SUITS: Record<string, { symbol: string; color: 'red' | 'black' }> = {
    h: { symbol: '♥', color: 'red' },
    d: { symbol: '♦', color: 'red' },
    s: { symbol: '♠', color: 'black' },
    c: { symbol: '♣', color: 'black' }
  };

  let rank = $derived.by(() => {
    const r = code.slice(0, -1).toUpperCase();
    return r === 'T' ? '10' : r;
  });
  let suit = $derived(SUITS[code.slice(-1).toLowerCase()] ?? null);
  let isBack = $derived(faceDown || !suit || !rank);
</script>

<div
  class="pcard pcard-{size}"
  class:pcard-back={isBack}
  class:pcard-red={!isBack && suit?.color === 'red'}
  style="--deal-delay: {dealDelay}ms; --tilt: {tilt}deg"
  aria-label={isBack ? 'Face-down card' : `${rank} of ${suit?.symbol}`}
>
  {#if isBack}
    <div class="pcard-back-pattern" aria-hidden="true"></div>
  {:else}
    <div class="pcard-corner">
      <span class="pcard-rank">{rank}</span>
      <span class="pcard-suit-sm" aria-hidden="true">{suit?.symbol}</span>
    </div>
    <div class="pcard-pip" aria-hidden="true">{suit?.symbol}</div>
  {/if}
</div>

<style>
  .pcard {
    position: relative;
    flex-shrink: 0;
    border-radius: 9%/6.5%;
    background: linear-gradient(160deg, #ffffff 0%, #f0f2f7 78%, #dde3ee 100%);
    box-shadow:
      0 1px 2px rgba(0, 0, 0, 0.5),
      0 4px 10px rgba(0, 0, 0, 0.35),
      inset 0 0 0 1px rgba(255, 255, 255, 0.6);
    color: rgb(var(--jc-line2));
    overflow: hidden;
    transform: rotate(var(--tilt));
    animation: pcard-deal 420ms cubic-bezier(0.22, 1, 0.36, 1) both;
    animation-delay: var(--deal-delay);
    user-select: none;
  }

  @keyframes pcard-deal {
    from {
      opacity: 0;
      transform: translateY(-14px) rotate(var(--tilt)) scale(0.85);
    }
    to {
      opacity: 1;
      transform: translateY(0) rotate(var(--tilt)) scale(1);
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .pcard { animation: none; }
  }

  .pcard-sm { width: 34px; height: 48px; }
  .pcard-md { width: 46px; height: 65px; }
  .pcard-lg { width: 58px; height: 82px; }

  .pcard-red { color: #cf2438; }

  .pcard-corner {
    position: absolute;
    top: 5%;
    left: 9%;
    display: flex;
    flex-direction: column;
    align-items: center;
    line-height: 1;
  }

  .pcard-rank {
    font-weight: 800;
    letter-spacing: -0.03em;
    font-family: 'Georgia', 'Times New Roman', serif;
  }
  .pcard-sm .pcard-rank { font-size: 0.72rem; }
  .pcard-md .pcard-rank { font-size: 0.95rem; }
  .pcard-lg .pcard-rank { font-size: 1.2rem; }

  .pcard-suit-sm {
    margin-top: 1px;
  }
  .pcard-sm .pcard-suit-sm { font-size: 0.6rem; }
  .pcard-md .pcard-suit-sm { font-size: 0.75rem; }
  .pcard-lg .pcard-suit-sm { font-size: 0.9rem; }

  .pcard-pip {
    position: absolute;
    right: 7%;
    bottom: 2%;
    opacity: 0.9;
  }
  .pcard-sm .pcard-pip { font-size: 1.15rem; }
  .pcard-md .pcard-pip { font-size: 1.6rem; }
  .pcard-lg .pcard-pip { font-size: 2.1rem; }

  .pcard-back {
    background: linear-gradient(150deg, #3b4a94 0%, #2a3468 55%, #1d2549 100%);
    box-shadow:
      0 1px 2px rgba(0, 0, 0, 0.5),
      0 4px 10px rgba(0, 0, 0, 0.35),
      inset 0 0 0 1px rgba(255, 255, 255, 0.14);
  }

  .pcard-back-pattern {
    position: absolute;
    inset: 9%;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    background:
      repeating-linear-gradient(
        45deg,
        rgba(255, 255, 255, 0.1) 0 2px,
        transparent 2px 6px
      ),
      repeating-linear-gradient(
        -45deg,
        rgba(255, 255, 255, 0.07) 0 2px,
        transparent 2px 6px
      );
  }
</style>
