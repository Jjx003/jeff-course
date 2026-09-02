/**
 * Appearance settings — theme + content display preferences.
 *
 * CLIENT-SIDE ONLY. The whole system is CSS-variable driven: themes override
 * the `--jc-*` palette tokens (see the jc-theme-tokens block in app.css), and
 * the display settings set three scalar variables consumed by the markdown
 * and reading styles. Persisted per-browser in localStorage and applied
 * before first paint by the inline script in src/app.html.
 */

export interface Appearance {
  theme: ThemeId;
  /** Multiplier on content font size (readings + study panes). */
  fontScale: number;
  /** Multiplier on figure/image display size. */
  figureScale: number;
  /** Reading-view column width, px. */
  readingWidth: number;
}

export type ThemeId = 'midnight' | 'ember' | 'forest' | 'paper';

export const THEMES: Array<{ id: ThemeId; label: string; blurb: string; swatch: [string, string, string] }> = [
  { id: 'midnight', label: 'Midnight', blurb: 'The default blue-slate dark', swatch: ['#0d0f10', '#1e293b', '#60a5fa'] },
  { id: 'ember', label: 'Ember', blurb: 'Warm charcoal and amber', swatch: ['#0f0d0b', '#292524', '#fbbf24'] },
  { id: 'forest', label: 'Forest', blurb: 'Green-cast dark with emerald', swatch: ['#0a0f0b', '#22332a', '#34d399'] },
  { id: 'paper', label: 'Paper', blurb: 'Warm light, for daylight reading', swatch: ['#faf7f1', '#e3dfd4', '#1d4ed8'] }
];

export const FONT_SCALES = [
  { label: 'S', value: 0.9 },
  { label: 'M', value: 1 },
  { label: 'L', value: 1.12 },
  { label: 'XL', value: 1.25 }
];

export const FIGURE_SCALES = [
  { label: 'S', value: 0.72 },
  { label: 'M', value: 1 },
  { label: 'L', value: 1.35 }
];

export const READING_WIDTHS = [
  { label: 'Narrow', value: 680 },
  { label: 'Normal', value: 820 },
  { label: 'Wide', value: 1000 }
];

export const DEFAULT_APPEARANCE: Appearance = {
  theme: 'midnight',
  fontScale: 1,
  figureScale: 1,
  readingWidth: 820
};

const KEY = 'jc-appearance';

export function loadAppearance(): Appearance {
  if (typeof localStorage === 'undefined') return { ...DEFAULT_APPEARANCE };
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return { ...DEFAULT_APPEARANCE };
    const parsed = JSON.parse(raw) as Partial<Appearance>;
    return { ...DEFAULT_APPEARANCE, ...parsed };
  } catch {
    return { ...DEFAULT_APPEARANCE };
  }
}

/** Apply to the document, persist, and notify listeners (e.g. the editor). */
export function applyAppearance(a: Appearance): void {
  if (typeof document === 'undefined') return;
  const el = document.documentElement;
  if (a.theme === 'midnight') delete el.dataset.theme;
  else el.dataset.theme = a.theme;
  el.style.setProperty('--jc-font-scale', String(a.fontScale));
  el.style.setProperty('--jc-figure-scale', String(a.figureScale));
  el.style.setProperty('--jc-reading-width', `${a.readingWidth}px`);
  try {
    localStorage.setItem(KEY, JSON.stringify(a));
  } catch {
    // Private mode etc. — the session still gets the appearance.
  }
  window.dispatchEvent(new CustomEvent('jc-appearance', { detail: a }));
}

/** True when the active theme wants light chrome (e.g. a light Monaco). */
export function isLightTheme(theme: ThemeId): boolean {
  return theme === 'paper';
}
