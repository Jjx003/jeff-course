<script lang="ts">
  /**
   * ChessFreePlay — full games against the client-side bots, the chess
   * counterpart to FreePlayTable. Session-local: nothing is persisted.
   *
   * The learner picks an opponent tier, a side, and (when the module offers
   * them) a named starting position — endgame technique practice starts from
   * authored FENs. Tap-to-move via ChessBoard; the bot replies after a short
   * think so the UI stays responsive.
   */
  import ChessBoard from '$lib/components/ChessBoard.svelte';
  import {
    parseFen,
    toFen,
    applyMove,
    parseSan,
    toSan,
    gameStatus,
    positionKey,
    materialBalance,
    inCheck,
    START_FEN,
    type Position
  } from '$lib/chess/engine.js';
  import { BOT_PROFILES, pickBotMove, type BotLevel } from '$lib/chess/bots.js';
  import type { ChessFreePlayConfig, ChessFreePlayPosition } from '$lib/types/course.js';

  interface Props {
    config: ChessFreePlayConfig;
    onExit?: () => void;
  }

  let { config, onExit }: Props = $props();

  type Phase = 'setup' | 'playing' | 'over';

  const STANDARD: ChessFreePlayPosition = { name: 'Standard game', description: 'A full game from the starting position.' };
  let positionChoices = $derived([STANDARD, ...(config.positions ?? [])]);

  let phase = $state<Phase>('setup');
  let botLevel = $state<BotLevel>('pawn');
  let sideChoice = $state<'white' | 'black' | 'random'>('white');
  let positionIndex = $state(0);

  let playerSide = $state<'w' | 'b'>('w');
  let startFen = $state(START_FEN);
  let fen = $state(START_FEN);
  let moveLog = $state<string[]>([]);
  let keyCounts = $state<Record<string, number>>({});
  let botThinking = $state(false);
  let resultText = $state('');
  let lastMove = $state<{ from: string; to: string } | null>(null);
  /** Guards stale bot timeouts after resign/new-game. */
  let gameToken = 0;

  let pos = $derived(parseFen(fen));
  let playerTurn = $derived(phase === 'playing' && pos?.turn === playerSide && !botThinking);
  let balance = $derived(pos ? materialBalance(pos) : 0);
  let bot = $derived(BOT_PROFILES.find((b) => b.level === botLevel) ?? BOT_PROFILES[0]);

  let movePairs = $derived.by(() => {
    const startPos = parseFen(startFen);
    const blackStarts = startPos?.turn === 'b';
    const startNum = startPos?.fullmove ?? 1;
    const pairs: Array<{ num: number; white: string; black: string }> = [];
    let index = 0;
    if (blackStarts && moveLog.length > 0) {
      pairs.push({ num: startNum, white: '…', black: moveLog[0] });
      index = 1;
    }
    let num = blackStarts ? startNum + 1 : startNum;
    for (; index < moveLog.length; index += 2) {
      pairs.push({ num, white: moveLog[index], black: moveLog[index + 1] ?? '' });
      num += 1;
    }
    return pairs;
  });

  function beginGame() {
    const choice = positionChoices[positionIndex] ?? STANDARD;
    const fenToUse = choice.fen ?? START_FEN;
    if (!parseFen(fenToUse)) return;

    playerSide =
      choice.side === 'white' ? 'w'
      : choice.side === 'black' ? 'b'
      : sideChoice === 'random' ? (Math.random() < 0.5 ? 'w' : 'b')
      : sideChoice === 'black' ? 'b' : 'w';

    startFen = fenToUse;
    fen = fenToUse;
    moveLog = [];
    keyCounts = {};
    resultText = '';
    lastMove = null;
    botThinking = false;
    gameToken += 1;
    phase = 'playing';

    const start = parseFen(fenToUse)!;
    bumpKey(start);
    if (start.turn !== playerSide) scheduleBot();
  }

  function bumpKey(position: Position) {
    const key = positionKey(position);
    keyCounts = { ...keyCounts, [key]: (keyCounts[key] ?? 0) + 1 };
  }

  function endGame(text: string) {
    resultText = text;
    phase = 'over';
    botThinking = false;
  }

  function checkGameEnd(position: Position, moverWasPlayer: boolean): boolean {
    const status = gameStatus(position);
    if (status === 'checkmate') {
      endGame(moverWasPlayer ? `Checkmate — you win against ${bot.name}!` : `Checkmate — ${bot.name} wins this one.`);
      return true;
    }
    if (status === 'stalemate') {
      endGame('Stalemate — the side to move has no legal moves but is not in check. Draw.');
      return true;
    }
    if (status === 'insufficient') {
      endGame('Draw — neither side has enough material to checkmate.');
      return true;
    }
    if (status === 'fifty-move') {
      endGame('Draw by the fifty-move rule (50 moves without a pawn move or capture).');
      return true;
    }
    if ((keyCounts[positionKey(position)] ?? 0) >= 3) {
      endGame('Draw by threefold repetition.');
      return true;
    }
    return false;
  }

  function onPlayerMove(payload: { from: string; to: string; san: string }) {
    if (!playerTurn || !pos) return;
    const move = parseSan(pos, payload.san);
    if (!move) return;
    const next = applyMove(pos, move);
    fen = toFen(next);
    moveLog = [...moveLog, payload.san];
    lastMove = { from: payload.from, to: payload.to };
    bumpKey(next);
    if (checkGameEnd(next, true)) return;
    scheduleBot();
  }

  function scheduleBot() {
    botThinking = true;
    const token = gameToken;
    // Let the player's move paint before the search burns the main thread.
    setTimeout(() => {
      if (token !== gameToken || phase !== 'playing') return;
      const current = parseFen(fen);
      if (!current) return;
      const move = pickBotMove(current, botLevel);
      if (!move) {
        botThinking = false;
        checkGameEnd(current, false);
        return;
      }
      const san = toSan(current, move);
      const next = applyMove(current, move);
      fen = toFen(next);
      moveLog = [...moveLog, san];
      lastMove = {
        from: sanSquare(move.from),
        to: sanSquare(move.to)
      };
      botThinking = false;
      bumpKey(next);
      checkGameEnd(next, false);
    }, 350);
  }

  function sanSquare(index: number): string {
    return String.fromCharCode(97 + (index & 0x0f)) + String((index >> 4) + 1);
  }

  function resign() {
    if (phase !== 'playing') return;
    endGame(`You resigned. ${bot.name} takes the point — rematch?`);
  }

  function backToSetup() {
    gameToken += 1;
    phase = 'setup';
    botThinking = false;
  }

  let inCheckNow = $derived(pos && phase === 'playing' ? inCheck(pos) : false);
</script>

<div class="freeplay">
  <div class="freeplay-topbar">
    <span class="freeplay-title">♟ Free play</span>
    <button class="exit-link" onclick={() => onExit?.()}>← Back to the lobby</button>
  </div>

  {#if phase === 'setup'}
    <div class="setup-grid">
      <section class="setup-block">
        <h3 class="setup-heading">Opponent</h3>
        <div class="bot-list">
          {#each BOT_PROFILES as profile}
            <button
              class="bot-card"
              class:bot-card-active={botLevel === profile.level}
              onclick={() => (botLevel = profile.level)}
            >
              <span class="bot-icon" aria-hidden="true">{profile.icon}</span>
              <span class="bot-name">{profile.name}</span>
              <span class="bot-desc">{profile.description}</span>
            </button>
          {/each}
        </div>
      </section>

      <section class="setup-block">
        <h3 class="setup-heading">Your side</h3>
        <div class="side-row">
          {#each [['white', 'White'], ['black', 'Black'], ['random', 'Surprise me']] as [value, label]}
            <button
              class="side-btn"
              class:side-btn-active={sideChoice === value}
              onclick={() => (sideChoice = value as typeof sideChoice)}
            >
              {label}
            </button>
          {/each}
        </div>

        {#if positionChoices.length > 1}
          <h3 class="setup-heading">Starting position</h3>
          <div class="pos-list">
            {#each positionChoices as choice, i}
              <button
                class="pos-btn"
                class:pos-btn-active={positionIndex === i}
                onclick={() => (positionIndex = i)}
              >
                <span class="pos-name">{choice.name}</span>
                {#if choice.description}<span class="pos-desc">{choice.description}</span>{/if}
                {#if choice.side}<span class="pos-side">plays as {choice.side}</span>{/if}
              </button>
            {/each}
          </div>
        {/if}

        <button class="cta-primary start-btn" onclick={beginGame}>Start the game →</button>
      </section>
    </div>
  {:else}
    <div class="game-grid">
      <div class="game-board">
        <ChessBoard
          {fen}
          orientation={playerSide === 'b' ? 'black' : 'white'}
          coords={true}
          interactive={playerTurn ? 'move' : 'none'}
          {lastMove}
          size={540}
          onMove={onPlayerMove}
        />
        <div class="game-strip">
          {#if phase === 'over'}
            <span class="status-pill status-over">{resultText}</span>
          {:else if botThinking}
            <span class="status-pill"><span class="think-spinner" aria-hidden="true"></span> {bot.name} is thinking…</span>
          {:else if inCheckNow && pos?.turn === playerSide}
            <span class="status-pill status-check">Check — your king is attacked!</span>
          {:else}
            <span class="status-pill">Your move · playing {playerSide === 'w' ? 'White' : 'Black'} vs {bot.name}</span>
          {/if}
          <span class="status-pill status-quiet">
            {balance === 0 ? 'Material level' : balance > 0 ? `White +${balance}` : `Black +${-balance}`}
          </span>
        </div>
      </div>

      <aside class="game-side">
        <h3 class="setup-heading">Moves</h3>
        <div class="move-list">
          {#if movePairs.length === 0}
            <p class="move-empty">No moves yet.</p>
          {/if}
          {#each movePairs as pair}
            <div class="move-row">
              <span class="move-num">{pair.num}.</span>
              <span class="move-san">{pair.white}</span>
              <span class="move-san">{pair.black}</span>
            </div>
          {/each}
        </div>
        <div class="game-actions">
          {#if phase === 'playing'}
            <button class="cta-secondary" onclick={resign}>Resign</button>
          {:else}
            <button class="cta-primary" onclick={beginGame}>↻ Rematch</button>
          {/if}
          <button class="cta-secondary" onclick={backToSetup}>Change setup</button>
        </div>
      </aside>
    </div>
  {/if}
</div>

<style>
  .freeplay {
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }
  .freeplay-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .freeplay-title {
    color: rgb(var(--jc-slate-200));
    font-weight: 700;
    font-size: 1rem;
  }
  .exit-link {
    background: transparent;
    border: none;
    color: rgb(var(--jc-slate-500));
    font-size: 0.78rem;
    cursor: pointer;
    padding: 0.2rem 0.4rem;
    border-radius: 4px;
  }
  .exit-link:hover { color: rgb(var(--jc-slate-300)); background: rgb(var(--jc-slate-800)); }

  .setup-grid {
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 1.25rem;
  }
  @media (max-width: 720px) {
    .setup-grid { grid-template-columns: 1fr; }
  }
  .setup-heading {
    color: rgb(var(--jc-slate-200));
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 0 0.6rem;
  }
  .setup-block + .setup-block { margin-top: 0; }
  .bot-list {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  .bot-card {
    display: grid;
    grid-template-columns: auto auto 1fr;
    align-items: baseline;
    gap: 0.6rem;
    text-align: left;
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    cursor: pointer;
    transition: border-color 120ms ease;
  }
  .bot-card:hover { border-color: rgb(var(--jc-slate-600)); }
  .bot-card-active { border-color: rgb(var(--jc-yellow-500)); background: rgb(var(--jc-yellow-500) / 0.06); }
  .bot-icon { font-size: 1.2rem; }
  .bot-name { color: rgb(var(--jc-slate-100)); font-weight: 700; font-size: 0.9rem; white-space: nowrap; }
  .bot-desc { color: rgb(var(--jc-slate-400)); font-size: 0.78rem; line-height: 1.45; }

  .side-row { display: flex; gap: 0.5rem; margin-bottom: 1.25rem; flex-wrap: wrap; }
  .side-btn {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 8px;
    color: rgb(var(--jc-slate-200));
    padding: 0.5rem 0.9rem;
    font-size: 0.85rem;
    font-weight: 650;
    cursor: pointer;
  }
  .side-btn-active { border-color: rgb(var(--jc-yellow-500)); background: rgb(var(--jc-yellow-500) / 0.08); color: rgb(var(--jc-amber-200)); }

  .pos-list { display: flex; flex-direction: column; gap: 0.45rem; margin-bottom: 1.25rem; }
  .pos-btn {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    text-align: left;
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 8px;
    padding: 0.55rem 0.8rem;
    cursor: pointer;
  }
  .pos-btn:hover { border-color: rgb(var(--jc-slate-600)); }
  .pos-btn-active { border-color: rgb(var(--jc-yellow-500)); background: rgb(var(--jc-yellow-500) / 0.06); }
  .pos-name { color: rgb(var(--jc-slate-100)); font-weight: 650; font-size: 0.85rem; }
  .pos-desc { color: rgb(var(--jc-slate-400)); font-size: 0.75rem; }
  .pos-side { color: rgb(var(--jc-slate-500)); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; }
  .start-btn { align-self: flex-start; }

  .game-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 220px;
    gap: 1.25rem;
    align-items: start;
  }
  @media (max-width: 720px) {
    .game-grid { grid-template-columns: 1fr; }
  }
  .game-board { display: flex; flex-direction: column; gap: 0.6rem; }
  .game-strip { display: flex; justify-content: center; gap: 0.5rem; flex-wrap: wrap; }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    font-weight: 650;
    border-radius: 999px;
    padding: 0.3rem 0.8rem;
    border: 1px solid rgb(var(--jc-slate-700));
    background: rgb(var(--jc-panel));
    color: rgb(var(--jc-slate-300));
  }
  .status-check { border-color: rgb(var(--jc-red-500) / 0.5); color: rgb(var(--jc-red-300)); }
  .status-over { border-color: rgb(var(--jc-green-500) / 0.4); color: rgb(var(--jc-green-200)); }
  .status-quiet { color: rgb(var(--jc-slate-500)); }
  .think-spinner {
    width: 12px;
    height: 12px;
    border-radius: 999px;
    border: 2px solid rgb(var(--jc-slate-700));
    border-top-color: rgb(var(--jc-yellow-500));
    animation: spin 700ms linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .move-list {
    background: rgb(var(--jc-bg2));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    max-height: 340px;
    overflow-y: auto;
    margin-bottom: 0.75rem;
  }
  .move-empty { color: rgb(var(--jc-slate-500)); font-size: 0.8rem; margin: 0; }
  .move-row {
    display: grid;
    grid-template-columns: 2rem 1fr 1fr;
    gap: 0.4rem;
    font-size: 0.82rem;
    font-family: ui-monospace, 'JetBrains Mono', monospace;
    color: rgb(var(--jc-slate-200));
    line-height: 1.7;
  }
  .move-num { color: rgb(var(--jc-slate-500)); }
  .game-actions { display: flex; flex-direction: column; gap: 0.5rem; }

  .cta-primary {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    background: linear-gradient(180deg, #b98a2f, #96691c);
    color: #fff;
    border: 1px solid rgb(var(--jc-yellow-500) / 0.4);
    padding: 0.55rem 1rem;
    border-radius: 8px;
    font-weight: 650;
    font-size: 0.88rem;
    cursor: pointer;
  }
  .cta-primary:hover { filter: brightness(1.08); }
  .cta-secondary {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    background: rgb(var(--jc-panel));
    color: rgb(var(--jc-slate-200));
    border: 1px solid rgb(var(--jc-slate-700));
    padding: 0.5rem 0.9rem;
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.85rem;
    cursor: pointer;
  }
  .cta-secondary:hover { border-color: rgb(var(--jc-yellow-500)); }
</style>
