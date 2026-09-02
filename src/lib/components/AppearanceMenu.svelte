<script lang="ts">
  /**
   * AppearanceMenu — the "Aa" popover in the header.
   *
   * Theme swatches plus content display settings (text size, figure size,
   * reading width). Everything applies instantly via CSS variables and
   * persists in localStorage (see $lib/appearance).
   */
  import { onMount } from 'svelte';
  import {
    applyAppearance,
    DEFAULT_APPEARANCE,
    FIGURE_SCALES,
    FONT_SCALES,
    loadAppearance,
    READING_WIDTHS,
    THEMES,
    type Appearance
  } from '$lib/appearance.js';

  let open = $state(false);
  let appearance = $state<Appearance>({ ...DEFAULT_APPEARANCE });

  onMount(() => {
    appearance = loadAppearance();
  });

  function update(patch: Partial<Appearance>) {
    appearance = { ...appearance, ...patch };
    applyAppearance(appearance);
  }

  function onKeydown(e: KeyboardEvent) {
    if (e.key === 'Escape') open = false;
  }
</script>

<svelte:window onkeydown={onKeydown} />

<div class="appearance-wrap">
  <button
    class="appearance-btn"
    class:open
    onclick={() => (open = !open)}
    title="Appearance: theme, text size, figures"
    aria-haspopup="true"
    aria-expanded={open}
  >
    Aa
  </button>

  {#if open}
    <div class="backdrop" role="presentation" onclick={() => (open = false)}></div>
    <div class="panel" role="dialog" aria-label="Appearance settings">
      <div class="section-label">Theme</div>
      <div class="theme-grid">
        {#each THEMES as t (t.id)}
          <button
            class="theme-card"
            class:selected={appearance.theme === t.id}
            onclick={() => update({ theme: t.id })}
            title={t.blurb}
          >
            <span class="swatch" style="background: {t.swatch[0]}">
              <span class="swatch-panel" style="background: {t.swatch[1]}"></span>
              <span class="swatch-dot" style="background: {t.swatch[2]}"></span>
            </span>
            <span class="theme-name">{t.label}</span>
          </button>
        {/each}
      </div>

      <div class="section-label">Text size</div>
      <div class="segmented">
        {#each FONT_SCALES as s (s.value)}
          <button
            class="segment"
            class:active={appearance.fontScale === s.value}
            style="font-size: {0.65 + 0.09 * FONT_SCALES.indexOf(s)}rem"
            onclick={() => update({ fontScale: s.value })}
          >{s.label}</button>
        {/each}
      </div>

      <div class="section-label">Figure size</div>
      <div class="segmented">
        {#each FIGURE_SCALES as s (s.value)}
          <button
            class="segment"
            class:active={appearance.figureScale === s.value}
            onclick={() => update({ figureScale: s.value })}
          >{s.label}</button>
        {/each}
      </div>

      <div class="section-label">Reading width</div>
      <div class="segmented">
        {#each READING_WIDTHS as s (s.value)}
          <button
            class="segment"
            class:active={appearance.readingWidth === s.value}
            onclick={() => update({ readingWidth: s.value })}
          >{s.label}</button>
        {/each}
      </div>

      <p class="hint">Saved on this device. Text and figure sizes apply to course content; the editor keeps its own zoom.</p>
    </div>
  {/if}
</div>

<style>
  .appearance-wrap {
    position: relative;
  }
  .appearance-btn {
    padding: 0.4rem 0.6rem;
    border-radius: 7px;
    font-weight: 700;
    font-size: 0.78rem;
    color: rgb(var(--jc-slate-400));
    transition: color 0.15s, background 0.15s;
  }
  .appearance-btn:hover,
  .appearance-btn.open {
    color: rgb(var(--jc-slate-200));
    background: rgb(var(--jc-slate-700) / 0.42);
  }
  .backdrop {
    position: fixed;
    inset: 0;
    z-index: 40;
  }
  .panel {
    position: absolute;
    right: 0;
    top: calc(100% + 8px);
    z-index: 50;
    width: 264px;
    padding: 0.75rem 0.85rem 0.65rem;
    border: 1px solid rgb(var(--jc-slate-700) / 0.7);
    border-radius: 12px;
    background: rgb(var(--jc-bg3) / 0.97);
    box-shadow: 0 18px 40px rgb(0 0 0 / 0.35);
    backdrop-filter: blur(14px);
  }
  .section-label {
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: rgb(var(--jc-slate-500));
    margin: 0.55rem 0 0.35rem;
  }
  .section-label:first-child {
    margin-top: 0;
  }
  .theme-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.4rem;
  }
  .theme-card {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.5rem;
    border: 1px solid rgb(var(--jc-slate-700) / 0.7);
    border-radius: 9px;
    text-align: left;
    transition: border-color 0.15s, background 0.15s;
  }
  .theme-card:hover {
    background: rgb(var(--jc-slate-800) / 0.5);
  }
  .theme-card.selected {
    border-color: rgb(var(--jc-blue-400));
    background: rgb(var(--jc-blue-500) / 0.12);
  }
  .swatch {
    position: relative;
    width: 30px;
    height: 22px;
    flex-shrink: 0;
    border-radius: 5px;
    border: 1px solid rgb(0 0 0 / 0.35);
    overflow: hidden;
  }
  .swatch-panel {
    position: absolute;
    left: 4px;
    top: 4px;
    width: 14px;
    height: 14px;
    border-radius: 3px;
  }
  .swatch-dot {
    position: absolute;
    right: 4px;
    bottom: 4px;
    width: 7px;
    height: 7px;
    border-radius: 999px;
  }
  .theme-name {
    font-size: 0.74rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-300));
  }
  .segmented {
    display: flex;
    gap: 2px;
    padding: 2px;
    border: 1px solid rgb(var(--jc-slate-700) / 0.7);
    border-radius: 8px;
    background: rgb(var(--jc-slate-800) / 0.4);
  }
  .segment {
    flex: 1;
    padding: 0.28rem 0;
    border-radius: 6px;
    font-size: 0.72rem;
    font-weight: 600;
    color: rgb(var(--jc-slate-400));
    transition: color 0.15s, background 0.15s;
  }
  .segment:hover {
    color: rgb(var(--jc-slate-200));
  }
  .segment.active {
    color: rgb(var(--jc-slate-100));
    background: rgb(var(--jc-slate-600) / 0.55);
  }
  .hint {
    margin-top: 0.6rem;
    font-size: 0.66rem;
    line-height: 1.45;
    color: rgb(var(--jc-slate-500));
  }
</style>
