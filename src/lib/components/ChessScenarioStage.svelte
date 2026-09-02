<script lang="ts">
  /**
   * ChessScenarioStage — the chess counterpart to PokerTable for practice
   * scenarios (game.yaml with `variant: chess`).
   *
   * Pure presentation of one frozen decision point: the position, whose move
   * it is, the material count, and any author/step annotations (highlighted
   * squares and arrows). The guided Learn mode drives `stepShow` so each
   * coaching step can point at the part of the board it's talking about.
   */
  import ChessBoard from '$lib/components/ChessBoard.svelte';
  import { parseFen, materialBalance } from '$lib/chess/engine.js';
  import type { ChessGameSetup } from '$lib/types/course.js';

  interface Props {
    setup: ChessGameSetup;
    /** Squares/arrows from the active learn step (override the setup's). */
    stepShow?: { squares?: string[]; arrows?: string[] } | null;
    /** Bumped by the parent when a new scenario appears. */
    dealKey?: string | number;
  }

  let { setup, stepShow = null, dealKey = 0 }: Props = $props();

  let pos = $derived(parseFen(setup.fen));
  let sideToMove = $derived(pos?.turn === 'b' ? 'Black' : 'White');
  let orientation = $derived(
    setup.orientation ?? (pos?.turn === 'b' ? 'black' : 'white')
  );
  let balance = $derived(pos ? materialBalance(pos) : 0);
  let balanceLabel = $derived(
    balance === 0 ? 'Material level' : balance > 0 ? `White +${balance}` : `Black +${-balance}`
  );

  let squares = $derived(stepShow?.squares ?? setup.squares ?? []);
  let arrows = $derived(stepShow?.arrows ?? setup.arrows ?? []);
  let lastMove = $derived.by(() => {
    if (!setup.lastMove) return null;
    const [from, to] = setup.lastMove.split('-').map((s) => s.trim());
    return from && to ? { from, to } : null;
  });
</script>

{#key dealKey}
  <div class="stage">
    <div class="stage-board">
      <ChessBoard
        fen={setup.fen}
        orientation={orientation === 'black' ? 'black' : 'white'}
        coords={true}
        interactive="none"
        highlights={squares}
        {arrows}
        {lastMove}
        size={540}
      />
    </div>
    <div class="stage-strip">
      <span class="turn-pill" class:turn-black={sideToMove === 'Black'}>
        <span class="turn-dot" aria-hidden="true"></span>
        {sideToMove} to move
      </span>
      <span class="material-pill" class:material-hot={balance !== 0}>{balanceLabel}</span>
      <span class="view-pill">Viewing from {orientation === 'black' ? "Black's" : "White's"} side</span>
    </div>
  </div>
{/key}

<style>
  .stage {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    margin-bottom: 1rem;
    animation: stage-in 300ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  @keyframes stage-in {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .stage-board {
    display: flex;
    justify-content: center;
  }
  .stage-strip {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
  }
  .turn-pill,
  .material-pill,
  .view-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.75rem;
    font-weight: 650;
    border-radius: 999px;
    padding: 0.25rem 0.7rem;
    border: 1px solid rgb(var(--jc-slate-700));
    background: rgb(var(--jc-panel));
    color: rgb(var(--jc-slate-300));
  }
  .turn-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: #f5f1e6;
    border: 1px solid rgb(var(--jc-slate-400));
  }
  .turn-black .turn-dot {
    background: rgb(var(--jc-slate-800));
  }
  .material-hot {
    border-color: rgb(var(--jc-yellow-500) / 0.4);
    color: rgb(var(--jc-amber-200));
  }
  .view-pill {
    color: rgb(var(--jc-slate-500));
  }
</style>
