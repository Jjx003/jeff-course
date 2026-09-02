<script lang="ts">
  /**
   * FreePlayTable — continuous heads-up play against a bot.
   *
   * Two phases: pick an opponent, then play hands. The engine
   * (`$lib/poker/engine`) owns all hand state; bots decide through
   * `$lib/poker/bots` and only ever receive a `BotView` — the same
   * information a human in that seat would have (own cards, board, pot,
   * stacks, action history, and observable tendencies about *you*).
   *
   * Every bot decision is logged with its reasoning and can be reviewed —
   * cards up — once the hand is over. That's the training loop: play the
   * hand, then audit the opponent's thinking against your own.
   */
  import { onDestroy } from 'svelte';
  import PokerTable from '$lib/components/PokerTable.svelte';
  import {
    applyAction,
    legalActions,
    other,
    startHand,
    viewFor,
    type HandState,
    type SessionRead,
    type Street
  } from '$lib/poker/engine.js';
  import { BOT_PROFILES, decide, type BotProfile, type Difficulty } from '$lib/poker/bots.js';
  import { evaluateBest } from '$lib/poker/evaluator.js';
  import type { GameFreePlayConfig, GameSetup } from '$lib/types/course.js';

  interface Props {
    config: GameFreePlayConfig;
    onExit?: () => void;
  }

  let { config, onExit }: Props = $props();

  let blinds = $derived<[number, number]>([config.blinds?.[0] ?? 1, config.blinds?.[1] ?? 2]);
  let startingStack = $derived(config.startingStack ?? 200);

  // ── Session state ─────────────────────────────────────────────────────
  let profile = $state<BotProfile | null>(null);
  let hand = $state<HandState | null>(null);
  let dealer = $state<'hero' | 'villain'>('villain'); // flips before hand 1
  // Seeded properly in pickBot(); a hand never starts before that.
  let stacks = $state<{ hero: number; villain: number }>({ hero: 0, villain: 0 });
  let handNo = $state(0);
  let botBusy = $state(false);
  let reviewOpen = $state(false);
  let botLog = $state<Array<{ street: Street; label: string; reasoning: string[] }>>([]);
  let explainerOpen = $state(false);

  // Session stats + the observable read the hard bot adapts to.
  let heroNet = $state(0);
  let biggestPot = $state(0);
  let rebuys = $state({ hero: 0, villain: 0 });
  let heroFacedBets = $state(0);
  let heroFoldsToBets = $state(0);
  let heroVoluntary = $state(0);
  let heroAggro = $state(0);

  let sessionRead = $derived<SessionRead>({
    handsPlayed: handNo,
    oppFoldToBet: heroFacedBets > 0 ? heroFoldsToBets / heroFacedBets : 0.5,
    oppAggression: heroVoluntary > 0 ? heroAggro / heroVoluntary : 0.4
  });

  /** Invalidated on unmount / new hand so a stale bot loop can't act. */
  let loopToken = 0;
  onDestroy(() => { loopToken++; });

  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  // ── Hand lifecycle ────────────────────────────────────────────────────
  function pickBot(p: BotProfile) {
    profile = p;
    stacks = { hero: startingStack, villain: startingStack };
    dealer = Math.random() < 0.5 ? 'hero' : 'villain';
    handNo = 0;
    heroNet = 0;
    biggestPot = 0;
    rebuys = { hero: 0, villain: 0 };
    heroFacedBets = 0;
    heroFoldsToBets = 0;
    heroVoluntary = 0;
    heroAggro = 0;
    nextHand();
  }

  function nextHand() {
    if (!profile) return;
    // Top up a felted player — free play is practice, not bankroll management.
    if (stacks.hero < blinds[1]) { stacks.hero = startingStack; rebuys.hero += 1; }
    if (stacks.villain < blinds[1]) { stacks.villain = startingStack; rebuys.villain += 1; }
    dealer = other(dealer);
    handNo += 1;
    reviewOpen = false;
    botLog = [];
    hand = startHand(handNo, dealer, stacks, blinds);
    void runBots();
  }

  async function runBots() {
    if (!hand || !profile) return;
    const token = ++loopToken;
    while (hand && !hand.result && hand.toAct === 'villain') {
      botBusy = true;
      await sleep(650 + Math.random() * 700);
      if (token !== loopToken || !hand || hand.result || hand.toAct !== 'villain') break;
      const view = viewFor(hand, 'villain', sessionRead);
      const d = decide(profile.id as Difficulty, view);
      botLog = [
        ...botLog,
        { street: hand.street, label: describeBotAction(d.action, d.toTotal, view.myCommitted), reasoning: d.reasoning }
      ];
      if (d.action === 'fold') applyAction(hand, { type: 'fold' });
      else if (d.action === 'check') applyAction(hand, { type: 'check' });
      else if (d.action === 'call') applyAction(hand, { type: 'call' });
      else applyAction(hand, { type: 'bet', toTotal: d.toTotal ?? 0 });
    }
    botBusy = false;
    if (hand?.result) settleHand();
  }

  function describeBotAction(action: string, toTotal: number | undefined, committed: number): string {
    if (action === 'fold') return 'folds';
    if (action === 'check') return 'checks';
    if (action === 'call') return 'calls';
    const amount = toTotal !== undefined ? toTotal : committed;
    return `${action === 'raise' ? 'raises to' : 'bets'} $${amount}`;
  }

  function settleHand() {
    if (!hand?.result) return;
    stacks = { ...hand.stacks };
    heroNet += hand.result.heroNet;
    if (hand.result.pot > biggestPot) biggestPot = hand.result.pot;
  }

  // ── Hero actions ──────────────────────────────────────────────────────
  let legal = $derived(hand && hand.toAct === 'hero' && !hand.result ? legalActions(hand) : null);

  function heroAct(action: 'fold' | 'check' | 'call' | { toTotal: number }) {
    if (!hand || !legal) return;
    const facing = legal.toCall > 0;
    if (facing) heroFacedBets += 1;
    if (typeof action === 'object') {
      heroVoluntary += 1;
      heroAggro += 1;
      applyAction(hand, { type: 'bet', toTotal: action.toTotal });
    } else if (action === 'fold') {
      if (facing) heroFoldsToBets += 1;
      heroVoluntary += 1;
      applyAction(hand, { type: 'fold' });
    } else if (action === 'call') {
      heroVoluntary += 1;
      applyAction(hand, { type: 'call' });
    } else {
      applyAction(hand, { type: 'check' });
    }
    if (hand.result) settleHand();
    else void runBots();
  }

  /** Bet/raise preset buttons: label + total-committed target, deduped. */
  let betPresets = $derived.by<Array<{ label: string; toTotal: number }>>(() => {
    if (!hand || !legal?.betRange) return [];
    const { min, max } = legal.betRange;
    const potTotal = hand.pot + hand.committed.hero + hand.committed.villain;
    const out: Array<{ label: string; toTotal: number }> = [];
    const add = (label: string, target: number) => {
      const toTotal = Math.max(min, Math.min(max, Math.round(target)));
      if (!out.some((p) => p.toTotal === toTotal)) out.push({ label: `${label} $${toTotal}`, toTotal });
    };
    if (legal.isRaise) {
      const potAfterCall = potTotal + legal.toCall;
      add('Min', min);
      add('½ pot', hand.committed.villain + 0.5 * potAfterCall);
      add('Pot', hand.committed.villain + potAfterCall);
    } else {
      add('⅓ pot', hand.committed.hero + potTotal / 3);
      add('½ pot', hand.committed.hero + potTotal / 2);
      add('¾ pot', hand.committed.hero + potTotal * 0.75);
      add('Pot', hand.committed.hero + potTotal);
    }
    add('All-in', max);
    return out;
  });

  // ── Display helpers ───────────────────────────────────────────────────
  let showdownReveal = $derived(
    hand?.result != null && (hand.result.reason === 'showdown' || reviewOpen)
  );

  let tableSetup = $derived.by<GameSetup | null>(() => {
    if (!hand || !profile) return null;
    return {
      street: hand.street,
      heroPosition: hand.dealer === 'hero' ? 'BTN' : 'BB',
      villainPosition: hand.dealer === 'villain' ? 'BTN' : 'BB',
      blinds: `$${blinds[0]}/$${blinds[1]}`,
      villainName: profile.name,
      heroStack: hand.stacks.hero,
      villainStack: hand.stacks.villain,
      heroCards: hand.cards.hero,
      board: hand.board,
      pot: hand.pot + hand.committed.hero + hand.committed.villain,
      ...(hand.committed.villain > 0 ? { villainBet: hand.committed.villain } : {}),
      ...(legal && legal.toCall > 0 ? { toCall: legal.toCall } : {})
    };
  });

  let heroHandLabel = $derived.by(() => {
    if (!hand || hand.board.length < 3) return null;
    return evaluateBest([...hand.cards.hero, ...hand.board]).name;
  });

  let actionFeed = $derived.by(() => {
    if (!hand || !profile) return [];
    const streetLabel: Record<string, string> = { preflop: 'Pre-flop', flop: 'Flop', turn: 'Turn', river: 'River' };
    const rows: Array<{ street: string; text: string }> = [];
    for (const a of hand.actions) {
      const who = a.actor === 'hero' ? 'You' : profile.name;
      let text: string;
      if (a.kind === 'blind') text = `${who} post${a.actor === 'hero' ? '' : 's'} $${a.amount}`;
      else if (a.kind === 'fold') text = `${who} fold${a.actor === 'hero' ? '' : 's'}`;
      else if (a.kind === 'check') text = `${who} check${a.actor === 'hero' ? '' : 's'}`;
      else if (a.kind === 'call') text = `${who} call${a.actor === 'hero' ? '' : 's'} $${a.amount}`;
      else text = `${who} ${a.kind === 'raise' ? 'raise' : 'bet'}${a.actor === 'hero' ? '' : 's'} ${a.kind === 'raise' ? 'to ' : ''}$${a.toTotal}`;
      rows.push({ street: streetLabel[a.street], text });
    }
    return rows.slice(-8);
  });

  let resultBanner = $derived.by(() => {
    if (!hand?.result || !profile) return null;
    const r = hand.result;
    if (r.reason === 'fold') {
      return r.winner === 'hero'
        ? { tone: 'win', text: `${profile.name} folds — you take the $${r.pot} pot.` }
        : { tone: 'lose', text: `You fold. ${profile.name} takes the $${r.pot} pot.` };
    }
    if (r.winner === 'split') {
      return { tone: 'split', text: `Split pot — both show ${r.heroHandName}.` };
    }
    return r.winner === 'hero'
      ? { tone: 'win', text: `Your ${r.heroHandName} beats ${r.villainHandName} — you win $${r.pot}.` }
      : { tone: 'lose', text: `${profile.name}'s ${r.villainHandName} beats your ${r.heroHandName} — $${r.pot} the other way.` };
  });

  function onKeyDown(e: KeyboardEvent) {
    if (e.defaultPrevented || e.altKey || e.metaKey || e.ctrlKey) return;
    const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase() ?? '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    if (hand?.result && e.key === 'Enter') {
      e.preventDefault();
      nextHand();
    }
  }
</script>

<svelte:window onkeydown={onKeyDown} />

{#if !profile}
  <!-- ── Opponent picker ── -->
  <div class="picker">
    <div class="picker-head">
      <h2 class="picker-title">Choose your opponent</h2>
      <p class="picker-sub">
        Heads-up no-limit, ${blinds[0]}/${blinds[1]} blinds, ${startingStack} stacks, auto top-up.
        Every opponent sees exactly what you see: their own cards, the board, and how you've been playing —
        never your cards, never the deck.
      </p>
    </div>
    <div class="bot-grid">
      {#each BOT_PROFILES as p}
        <button class="bot-card bot-card-{p.id}" onclick={() => pickBot(p)}>
          <span class="bot-emoji" aria-hidden="true">{p.emoji}</span>
          <span class="bot-name">{p.name}</span>
          <span class="bot-diff bot-diff-{p.id}">{p.id}</span>
          <span class="bot-tagline">{p.tagline}</span>
          <span class="bot-leak">{p.leak}</span>
          <span class="bot-cta">Sit down →</span>
        </button>
      {/each}
    </div>

    <div class="explainer">
      <button class="explainer-toggle" onclick={() => (explainerOpen = !explainerOpen)} aria-expanded={explainerOpen}>
        <span>How the bots think</span>
        <span aria-hidden="true">{explainerOpen ? '▴' : '▾'}</span>
      </button>
      {#if explainerOpen}
        <div class="explainer-body">
          <p>
            Every bot runs the loop this course teaches: <strong>estimate equity</strong> (hundreds of
            simulated runouts against the hands you could hold), <strong>price the decision</strong>
            (pot odds, break-even bluff math), then <strong>pick a line</strong> from its personality —
            with randomized frequencies, so none of them is a predictable chart.
          </p>
          <p>
            Callie simulates against random hands and calls at a discount to the correct price.
            Rocky prices everything honestly but pays a caution tax against big bets. Vera models your
            range from your actions (a raise means a top-35% hand until you show otherwise), tightens it
            street by street, defends toward MDF — and tracks how often you fold to bets and how
            aggressive you are, adjusting her bluffing and calling in response.
          </p>
          <p>
            After every hand you can open the review panel to see the bot's cards and its full reasoning
            for each decision — equity estimate, price, and the line it chose.
          </p>
        </div>
      {/if}
    </div>
  </div>
{:else if hand && tableSetup}
  <!-- ── Live hand ── -->
  <div class="session-bar">
    <span class="session-stat">Hand <strong>{handNo}</strong></span>
    <span class="session-stat" class:stat-up={heroNet > 0} class:stat-down={heroNet < 0}>
      Net <strong>{heroNet >= 0 ? '+' : '−'}${Math.abs(Math.round(heroNet))}</strong>
    </span>
    <span class="session-stat">Biggest pot <strong>${biggestPot}</strong></span>
    {#if rebuys.hero + rebuys.villain > 0}
      <span class="session-stat">Top-ups <strong>you {rebuys.hero} · {profile.name} {rebuys.villain}</strong></span>
    {/if}
    <button class="leave-link" onclick={() => { loopToken++; profile = null; hand = null; onExit?.(); }}>← Leave table</button>
  </div>

  <PokerTable
    setup={tableSetup}
    dealKey={handNo}
    heroBet={hand.committed.hero}
    villainCards={showdownReveal ? hand.cards.villain : null}
    dealerSeat={hand.dealer}
    villainThinking={botBusy}
  />

  <!-- Action feed -->
  {#if actionFeed.length > 0}
    <div class="feed">
      {#each actionFeed as row}
        <span class="feed-row"><span class="feed-street">{row.street}</span>{row.text}</span>
      {/each}
    </div>
  {/if}

  {#if hand.result}
    <!-- ── Hand over ── -->
    {#if resultBanner}
      <div class="banner banner-{resultBanner.tone}">{resultBanner.text}</div>
    {/if}

    <div class="after-row">
      <button class="cta-primary" onclick={nextHand}>Next hand <kbd>Enter</kbd></button>
      <button class="cta-secondary" onclick={() => (reviewOpen = !reviewOpen)} aria-expanded={reviewOpen}>
        {reviewOpen ? 'Hide' : 'Review'} {profile.name}'s thinking {reviewOpen ? '▴' : '▾'}
      </button>
    </div>

    {#if reviewOpen}
      <div class="review">
        <p class="review-note">
          Training aid — {profile.name}'s cards and reasoning, revealed only after the hand.
          During play, it knew exactly what you knew.
        </p>
        {#if botLog.length === 0}
          <p class="review-empty">{profile.name} never got to act this hand.</p>
        {/if}
        {#each botLog as entry, i}
          <div class="review-entry">
            <div class="review-entry-head">
              <span class="review-street">{entry.street}</span>
              <span class="review-action">{profile.name} {entry.label}</span>
            </div>
            <ul class="review-reasons">
              {#each entry.reasoning as line}<li>{line}</li>{/each}
            </ul>
          </div>
        {/each}
      </div>
    {/if}
  {:else if legal}
    <!-- ── Hero to act ── -->
    <div class="controls">
      {#if heroHandLabel}
        <span class="hand-label">You have: <strong>{heroHandLabel}</strong></span>
      {/if}
      <div class="controls-row">
        {#if legal.canCall}
          <button class="act-btn act-fold" onclick={() => heroAct('fold')}>Fold</button>
          <button class="act-btn act-call" onclick={() => heroAct('call')}>
            Call ${Math.min(legal.toCall, hand.stacks.hero)}
          </button>
        {:else}
          <button class="act-btn act-call" onclick={() => heroAct('check')}>Check</button>
        {/if}
        {#each betPresets as preset}
          <button class="act-btn act-bet" onclick={() => heroAct({ toTotal: preset.toTotal })}>
            {legal.isRaise ? 'Raise' : 'Bet'} · {preset.label}
          </button>
        {/each}
      </div>
    </div>
  {:else}
    <div class="waiting">{profile.name} is thinking…</div>
  {/if}
{/if}

<style>
  /* ── Picker ── */
  .picker { display: flex; flex-direction: column; gap: 1.25rem; }
  .picker-title {
    font-size: 1.2rem;
    font-weight: 700;
    color: rgb(var(--jc-slate-100));
    margin: 0 0 0.35rem;
  }
  .picker-sub {
    margin: 0;
    color: rgb(var(--jc-slate-400));
    font-size: 0.88rem;
    line-height: 1.6;
    max-width: 60ch;
  }

  .bot-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
  }
  @media (max-width: 720px) { .bot-grid { grid-template-columns: 1fr; } }

  .bot-card {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.4rem;
    text-align: left;
    background: linear-gradient(180deg, rgba(29, 107, 70, 0.1), rgb(var(--jc-panel)) 70%);
    border: 1px solid #22443a;
    border-radius: 14px;
    padding: 1.1rem;
    cursor: pointer;
    transition: transform 120ms ease, border-color 120ms ease, box-shadow 120ms ease;
  }
  .bot-card:hover {
    transform: translateY(-2px);
    border-color: #2f7c5a;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
  }
  .bot-emoji { font-size: 1.7rem; line-height: 1; }
  .bot-name { color: rgb(var(--jc-slate-100)); font-size: 1.05rem; font-weight: 700; }
  .bot-diff {
    font-size: 0.62rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-radius: 999px;
    padding: 0.14rem 0.5rem;
  }
  .bot-diff-easy { background: rgb(var(--jc-green-500) / 0.15); color: rgb(var(--jc-green-300)); }
  .bot-diff-medium { background: rgb(var(--jc-yellow-500) / 0.15); color: rgb(var(--jc-yellow-300)); }
  .bot-diff-hard { background: rgb(var(--jc-red-500) / 0.15); color: rgb(var(--jc-red-300)); }
  .bot-tagline { color: rgb(var(--jc-slate-400)); font-size: 0.8rem; line-height: 1.55; flex: 1; }
  .bot-leak { color: rgb(var(--jc-slate-500)); font-size: 0.73rem; line-height: 1.5; font-style: italic; }
  .bot-cta { color: rgb(var(--jc-green-400)); font-size: 0.8rem; font-weight: 700; }

  .explainer {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    overflow: hidden;
  }
  .explainer-toggle {
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    background: transparent;
    border: none;
    color: rgb(var(--jc-blue-300));
    font-size: 0.85rem;
    font-weight: 650;
    padding: 0.7rem 1rem;
    cursor: pointer;
  }
  .explainer-toggle:hover { background: rgb(var(--jc-slate-400) / 0.05); }
  .explainer-body {
    padding: 0.25rem 1rem 0.9rem;
    border-top: 1px solid rgb(var(--jc-slate-800));
    color: rgb(var(--jc-slate-300));
    font-size: 0.85rem;
    line-height: 1.65;
  }
  .explainer-body p { margin: 0.6rem 0 0; }

  /* ── Session bar ── */
  .session-bar {
    display: flex;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
    margin-bottom: 0.75rem;
  }
  .session-stat {
    color: rgb(var(--jc-slate-400));
    font-size: 0.78rem;
    font-variant-numeric: tabular-nums;
  }
  .session-stat strong { color: rgb(var(--jc-slate-200)); font-weight: 700; }
  .stat-up strong { color: rgb(var(--jc-green-400)); }
  .stat-down strong { color: rgb(var(--jc-red-400)); }
  .leave-link {
    margin-left: auto;
    background: transparent;
    border: none;
    color: rgb(var(--jc-slate-500));
    font-size: 0.78rem;
    cursor: pointer;
    padding: 0.2rem 0.4rem;
    border-radius: 4px;
  }
  .leave-link:hover { color: rgb(var(--jc-slate-300)); background: rgb(var(--jc-slate-800)); }

  /* ── Feed ── */
  .feed {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem 0.9rem;
    background: rgb(var(--jc-bg2));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 10px;
    padding: 0.5rem 0.85rem;
    margin: 0.5rem 0 0.85rem;
  }
  .feed-row {
    color: rgb(var(--jc-slate-400));
    font-size: 0.76rem;
    white-space: nowrap;
  }
  .feed-street {
    color: rgb(var(--jc-slate-600));
    font-size: 0.62rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-right: 0.35rem;
  }

  /* ── Controls ── */
  .controls { margin-bottom: 1rem; }
  .hand-label {
    display: block;
    color: rgb(var(--jc-slate-400));
    font-size: 0.8rem;
    margin-bottom: 0.5rem;
  }
  .hand-label strong { color: rgb(var(--jc-slate-200)); }
  .controls-row {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
  }
  .act-btn {
    border: 1px solid rgb(var(--jc-slate-700));
    border-radius: 10px;
    background: rgb(var(--jc-bg5));
    color: rgb(var(--jc-slate-200));
    font-size: 0.88rem;
    font-weight: 650;
    padding: 0.6rem 0.95rem;
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease, transform 120ms ease;
    font-variant-numeric: tabular-nums;
  }
  .act-btn:hover { transform: translateY(-1px); }
  .act-fold:hover { border-color: rgb(var(--jc-red-500)); background: rgb(var(--jc-red-500) / 0.07); }
  .act-call { border-color: rgb(var(--jc-blue-400) / 0.45); }
  .act-call:hover { border-color: rgb(var(--jc-blue-400)); background: rgb(var(--jc-blue-400) / 0.08); }
  .act-bet { border-color: rgb(var(--jc-green-400) / 0.4); }
  .act-bet:hover { border-color: rgb(var(--jc-green-400)); background: rgb(var(--jc-green-400) / 0.07); }

  .waiting {
    color: rgb(var(--jc-slate-500));
    font-size: 0.85rem;
    font-style: italic;
    padding: 0.5rem 0 1rem;
  }

  /* ── Result / review ── */
  .banner {
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.95rem;
    font-weight: 650;
    margin-bottom: 0.85rem;
  }
  .banner-win { background: rgb(var(--jc-green-500) / 0.1); border: 1px solid rgb(var(--jc-green-500) / 0.35); color: rgb(var(--jc-green-200)); }
  .banner-lose { background: rgb(var(--jc-red-500) / 0.08); border: 1px solid rgb(var(--jc-red-500) / 0.3); color: rgb(var(--jc-red-200)); }
  .banner-split { background: rgb(var(--jc-blue-400) / 0.08); border: 1px solid rgb(var(--jc-blue-400) / 0.3); color: rgb(var(--jc-blue-100)); }

  .after-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.85rem;
  }

  .cta-primary {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: linear-gradient(180deg, #22a05a, #178048);
    color: #fff;
    border: 1px solid rgb(var(--jc-green-500) / 0.4);
    padding: 0.6rem 1.1rem;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
    cursor: pointer;
  }
  .cta-primary:active { transform: translateY(1px); }
  .cta-secondary {
    background: rgb(var(--jc-panel));
    color: rgb(var(--jc-slate-200));
    border: 1px solid rgb(var(--jc-slate-700));
    padding: 0.55rem 0.95rem;
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.85rem;
    cursor: pointer;
  }
  .cta-secondary:hover { border-color: rgb(var(--jc-green-400)); }

  kbd {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0.05rem 0.35rem;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.7rem;
    color: rgb(var(--jc-slate-300));
    background: rgba(0, 0, 0, 0.25);
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-bottom-width: 2px;
    border-radius: 4px;
    line-height: 1.2;
  }

  .review {
    background: rgb(var(--jc-panel));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
  }
  .review-note {
    margin: 0 0 0.65rem;
    color: rgb(var(--jc-slate-500));
    font-size: 0.75rem;
    font-style: italic;
  }
  .review-empty { color: rgb(var(--jc-slate-500)); font-size: 0.82rem; margin: 0; }
  .review-entry { padding: 0.5rem 0; }
  .review-entry + .review-entry { border-top: 1px dashed rgb(var(--jc-line2)); }
  .review-entry-head {
    display: flex;
    align-items: baseline;
    gap: 0.6rem;
    margin-bottom: 0.3rem;
  }
  .review-street {
    color: rgb(var(--jc-slate-600));
    font-size: 0.62rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .review-action { color: rgb(var(--jc-slate-200)); font-size: 0.85rem; font-weight: 650; }
  .review-reasons {
    margin: 0;
    padding-left: 1.1rem;
    color: rgb(var(--jc-slate-400));
    font-size: 0.8rem;
    line-height: 1.55;
  }
</style>
