<script lang="ts">
  /**
   * PokerTable — the visual felt for practice-game scenarios.
   *
   * Pure presentation: renders one frozen decision point (seats, stacks,
   * board, pot, an outstanding bet) from a `GameSetup`. The parent drives the
   * `highlight` spotlight, which the guided Learn mode uses to point at the
   * part of the table the current coaching step is talking about.
   */

  import PlayingCard from './PlayingCard.svelte';
  import type { GameSetup } from '$lib/types/course.js';

  interface Props {
    setup: GameSetup;
    highlight?: 'hero' | 'board' | 'pot' | 'villain' | 'none';
    /** Bumped by the parent when a new scenario deals in, to replay animations. */
    dealKey?: string | number;
    /** Hero's outstanding bet this street (free play). */
    heroBet?: number;
    /** Villain's hole cards, revealed at showdown (free play). */
    villainCards?: string[] | null;
    /** Which seat has the dealer button. 'auto' keeps the scenario behavior
     *  (button shown when heroPosition is BTN). */
    dealerSeat?: 'hero' | 'villain' | 'auto';
    /** Show a thinking indicator on the villain seat (free play). */
    villainThinking?: boolean;
  }

  let {
    setup,
    highlight = 'none',
    dealKey = 0,
    heroBet = 0,
    villainCards = null,
    dealerSeat = 'auto',
    villainThinking = false
  }: Props = $props();

  let showHeroDealer = $derived(
    dealerSeat === 'hero' || (dealerSeat === 'auto' && setup.heroPosition === 'BTN')
  );
  let showVillainDealer = $derived(dealerSeat === 'villain');

  const STREET_LABEL: Record<GameSetup['street'], string> = {
    preflop: 'Pre-flop',
    flop: 'Flop',
    turn: 'Turn',
    river: 'River'
  };

  let board = $derived(setup.board ?? []);
  let villainName = $derived(setup.villainName ?? 'Villain');

  // Cash tables show dollars; tournament scenarios (blinds written without a
  // "$", e.g. "500/1,000") are in chips, so the felt drops the currency sign.
  let isChips = $derived(setup.blinds !== undefined && !setup.blinds.includes('$'));

  function money(n: number | undefined): string {
    if (n === undefined) return '';
    const num = Number.isInteger(n) ? n.toLocaleString('en-US') : n.toFixed(2);
    return isChips ? num : `$${num}`;
  }
</script>

{#key dealKey}
  <div class="table-wrap">
    <div class="table-felt">
      <div class="table-rail" aria-hidden="true"></div>
      <div class="table-inlay" aria-hidden="true">
        <span>{STREET_LABEL[setup.street]}{setup.blinds ? ` · Blinds ${setup.blinds}` : ''}</span>
      </div>

      <!-- Villain seat -->
      <div class="seat seat-villain" class:seat-spot={highlight === 'villain'}>
        <div class="seat-cards">
          {#if villainCards && villainCards.length === 2}
            <PlayingCard code={villainCards[0]} size="md" tilt={-5} />
            <PlayingCard code={villainCards[1]} size="md" tilt={5} dealDelay={60} />
          {:else}
            <PlayingCard size="sm" faceDown tilt={-5} />
            <PlayingCard size="sm" faceDown tilt={5} dealDelay={60} />
          {/if}
        </div>
        <div class="seat-plate">
          <span class="seat-avatar" aria-hidden="true">{villainName.slice(0, 1).toUpperCase()}</span>
          <span class="seat-info">
            <span class="seat-name">
              {villainName}
              {#if setup.villainPosition}<span class="seat-pos">{setup.villainPosition}</span>{/if}
            </span>
            {#if setup.villainStack !== undefined}
              <span class="seat-stack">{money(setup.villainStack)}</span>
            {/if}
          </span>
          {#if villainThinking}
            <span class="thinking" aria-label="Thinking">
              <span class="thinking-dot"></span><span class="thinking-dot"></span><span class="thinking-dot"></span>
            </span>
          {/if}
          {#if showVillainDealer}
            <span class="dealer-btn" title="Dealer button" aria-label="Dealer button">D</span>
          {/if}
        </div>
      </div>

      <!-- Villain's outstanding bet -->
      {#if setup.villainBet}
        <div class="bet bet-villain" class:seat-spot={highlight === 'villain'}>
          <span class="chip-stack" aria-hidden="true">
            <span class="chip chip-red"></span>
            <span class="chip chip-red chip-up1"></span>
            <span class="chip chip-blue chip-up2"></span>
          </span>
          <span class="bet-amount">{money(setup.villainBet)}</span>
        </div>
      {/if}

      <!-- Board -->
      <div class="board" class:seat-spot={highlight === 'board'}>
        {#if board.length === 0}
          <span class="board-empty">No community cards yet</span>
        {:else}
          {#each board as card, i}
            <PlayingCard code={card} size="md" dealDelay={i * 110} />
          {/each}
        {/if}
      </div>

      <!-- Pot -->
      <div class="pot" class:seat-spot={highlight === 'pot'}>
        <span class="chip-stack" aria-hidden="true">
          <span class="chip chip-gold"></span>
          <span class="chip chip-gold chip-up1"></span>
        </span>
        <span class="pot-label">Pot {money(setup.pot)}</span>
        {#if setup.toCall}
          <span class="pot-tocall">· {money(setup.toCall)} to call</span>
        {/if}
      </div>

      <!-- Hero's outstanding bet -->
      {#if heroBet}
        <div class="bet bet-hero">
          <span class="chip-stack" aria-hidden="true">
            <span class="chip chip-blue"></span>
            <span class="chip chip-blue chip-up1"></span>
            <span class="chip chip-red chip-up2"></span>
          </span>
          <span class="bet-amount bet-amount-hero">{money(heroBet)}</span>
        </div>
      {/if}

      <!-- Hero seat -->
      <div class="seat seat-hero" class:seat-spot={highlight === 'hero'}>
        <div class="seat-cards seat-cards-hero">
          {#each setup.heroCards as card, i}
            <PlayingCard code={card} size="lg" tilt={i === 0 ? -6 : 6} dealDelay={200 + i * 120} />
          {/each}
        </div>
        <div class="seat-plate seat-plate-hero">
          <span class="seat-avatar seat-avatar-hero" aria-hidden="true">Y</span>
          <span class="seat-info">
            <span class="seat-name">
              You
              {#if setup.heroPosition}<span class="seat-pos">{setup.heroPosition}</span>{/if}
            </span>
            {#if setup.heroStack !== undefined}
              <span class="seat-stack">{money(setup.heroStack)}</span>
            {/if}
          </span>
          {#if showHeroDealer}
            <span class="dealer-btn" title="Dealer button" aria-label="Dealer button">D</span>
          {/if}
        </div>
      </div>
    </div>
  </div>
{/key}

<style>
  .table-wrap {
    padding: 0.25rem 0.25rem 0.75rem;
  }

  .table-felt {
    position: relative;
    height: 440px;
    border-radius: 999px / 46%;
    background:
      radial-gradient(ellipse at 50% 30%, rgba(255, 255, 255, 0.1), transparent 55%),
      radial-gradient(ellipse at 50% 50%, #1d6b46 0%, #14523a 55%, #0d3d2c 100%);
    box-shadow:
      inset 0 0 40px rgba(0, 0, 0, 0.45),
      0 12px 32px rgba(0, 0, 0, 0.45);
    border: 10px solid #3a2a1c;
    outline: 1px solid rgba(255, 255, 255, 0.07);
  }

  .table-rail {
    position: absolute;
    inset: 0;
    border-radius: 999px / 46%;
    box-shadow:
      inset 0 0 0 2px rgba(212, 175, 55, 0.28),
      inset 0 0 22px rgba(0, 0, 0, 0.4);
    pointer-events: none;
  }

  .table-inlay {
    position: absolute;
    top: 30%;
    left: 50%;
    transform: translateX(-50%);
    color: rgba(255, 255, 255, 0.28);
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    white-space: nowrap;
    pointer-events: none;
  }

  /* ── Seats ── */
  .seat {
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.3rem;
    border-radius: 14px;
    padding: 0.3rem 0.45rem;
    transition: box-shadow 240ms ease, background 240ms ease;
  }

  .seat-villain { top: -14px; }
  .seat-hero { bottom: -18px; flex-direction: column-reverse; }

  .seat-cards {
    display: flex;
    gap: 0.18rem;
  }
  .seat-cards-hero { gap: 0.3rem; }

  .seat-plate {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(10, 14, 22, 0.92);
    border: 1px solid rgb(var(--jc-slate-700) / 0.75);
    border-radius: 999px;
    padding: 0.28rem 0.75rem 0.28rem 0.32rem;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.45);
  }

  .seat-avatar {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 999px;
    background: linear-gradient(160deg, #7c8db5, #4c5a7d);
    color: #f5f7fc;
    font-weight: 800;
    font-size: 0.85rem;
    flex-shrink: 0;
  }
  .seat-avatar-hero {
    background: linear-gradient(160deg, #f0b445, #c77f16);
    color: #241804;
  }

  .seat-info {
    display: flex;
    flex-direction: column;
    line-height: 1.15;
  }

  .seat-name {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    color: #e8edf6;
    font-size: 0.8rem;
    font-weight: 700;
    white-space: nowrap;
  }

  .seat-pos {
    color: #93a6c8;
    background: rgba(147, 166, 200, 0.14);
    border-radius: 4px;
    padding: 0.05rem 0.3rem;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.05em;
  }

  .seat-stack {
    color: #8fd6a8;
    font-size: 0.72rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }

  .dealer-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    background: linear-gradient(180deg, #ffffff, #d8dce6);
    color: rgb(var(--jc-line2));
    font-size: 0.68rem;
    font-weight: 800;
    box-shadow: 0 2px 5px rgba(0, 0, 0, 0.45);
    flex-shrink: 0;
  }

  /* ── Bets, board, pot ── */
  .bet {
    position: absolute;
    top: 104px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 0.4rem;
    border-radius: 999px;
    padding: 0.2rem 0.5rem;
    animation: bet-in 360ms cubic-bezier(0.22, 1, 0.36, 1) both 320ms;
  }

  @keyframes bet-in {
    from { opacity: 0; transform: translate(-50%, -8px); }
    to { opacity: 1; transform: translate(-50%, 0); }
  }

  .bet-hero {
    top: auto;
    bottom: 128px;
    animation-name: bet-in-up;
  }
  @keyframes bet-in-up {
    from { opacity: 0; transform: translate(-50%, 8px); }
    to { opacity: 1; transform: translate(-50%, 0); }
  }
  .bet-amount-hero {
    color: #d3e6ff;
    border-color: rgb(var(--jc-blue-400) / 0.4);
  }

  .thinking {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    margin-left: 0.1rem;
  }
  .thinking-dot {
    width: 5px;
    height: 5px;
    border-radius: 999px;
    background: rgb(var(--jc-blue-300));
    animation: think-pulse 900ms ease-in-out infinite;
  }
  .thinking-dot:nth-child(2) { animation-delay: 150ms; }
  .thinking-dot:nth-child(3) { animation-delay: 300ms; }
  @keyframes think-pulse {
    0%, 100% { opacity: 0.25; transform: translateY(0); }
    50% { opacity: 1; transform: translateY(-2px); }
  }

  .bet-amount {
    color: #ffd9de;
    background: rgba(10, 14, 22, 0.85);
    border: 1px solid rgba(239, 108, 122, 0.4);
    border-radius: 999px;
    padding: 0.12rem 0.55rem;
    font-size: 0.78rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
  }

  .chip-stack {
    position: relative;
    width: 22px;
    height: 18px;
    flex-shrink: 0;
  }

  .chip {
    position: absolute;
    left: 0;
    bottom: 0;
    width: 20px;
    height: 12px;
    border-radius: 999px;
    box-shadow: inset 0 -2px 0 rgba(0, 0, 0, 0.3), 0 1px 2px rgba(0, 0, 0, 0.4);
  }
  .chip-up1 { bottom: 4px; }
  .chip-up2 { bottom: 8px; }
  .chip-red { background: repeating-conic-gradient(#d0374b 0 30deg, #f2f3f7 30deg 60deg); }
  .chip-blue { background: repeating-conic-gradient(#3c62c9 0 30deg, #f2f3f7 30deg 60deg); }
  .chip-gold { background: repeating-conic-gradient(#d7a730 0 30deg, #f6ecd2 30deg 60deg); }

  .board {
    position: absolute;
    top: 44%;
    left: 50%;
    transform: translate(-50%, -50%);
    display: flex;
    gap: 0.4rem;
    border-radius: 12px;
    padding: 0.4rem 0.55rem;
    transition: box-shadow 240ms ease, background 240ms ease;
  }

  .board-empty {
    color: rgba(255, 255, 255, 0.35);
    font-size: 0.75rem;
    font-style: italic;
    padding: 1.2rem 0.5rem;
    white-space: nowrap;
  }

  .pot {
    position: absolute;
    top: 60%;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(8, 12, 19, 0.75);
    border: 1px solid rgba(215, 167, 48, 0.35);
    border-radius: 999px;
    padding: 0.28rem 0.8rem;
    transition: box-shadow 240ms ease;
  }

  .pot-label {
    color: #f3dfae;
    font-size: 0.82rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }

  .pot-tocall {
    color: #c8b98d;
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
  }

  /* ── Spotlight ── */
  .seat-spot {
    background: rgb(var(--jc-blue-400) / 0.1);
    box-shadow:
      0 0 0 2px rgb(var(--jc-blue-400) / 0.75),
      0 0 22px rgb(var(--jc-blue-400) / 0.45);
    border-radius: 14px;
  }

  @media (max-width: 640px) {
    .table-felt { height: 400px; }
  }
</style>
