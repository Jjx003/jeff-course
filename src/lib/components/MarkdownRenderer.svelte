<script lang="ts">
  /**
   * MarkdownRenderer
   *
   * Renders a Markdown string (with optional LaTeX and Mermaid diagrams) to HTML.
   * Uses the unified/remark/rehype pipeline from renderMarkdown.ts.
   *
   * Mermaid diagrams (```mermaid fences) are upgraded from <pre><code> blocks
   * to inline SVG after the HTML is inserted into the DOM. This avoids the
   * heavy server-side rendering requirements of rehype-mermaid (Playwright).
   * If the `mermaid` package is not installed, blocks render as plain code
   * with a small notice — the rest of the markdown still works.
   *
   * Fenced code in supported languages (Python, C++/CUDA, SQL, Bash) gets
   * syntax highlighting from a lazily loaded highlight.js core; see
   * $lib/markdown/highlightCode.ts. Other fences stay plain. With
   * `codeLanguage` (coding pages), untagged code-like fences and code-shaped
   * inline spans are highlighted in that language too.
   *
   * Rendering happens client-side on mount so that KaTeX fonts are available.
   */
  import { onMount } from 'svelte';
  import { browser } from '$app/environment';
  import { highlightCodeBlocks } from '$lib/markdown/highlightCode.js';

  interface Props {
    content: string;
    variant?: 'default' | 'reading' | 'study' | 'compact';
    headingPrefix?: string;
    /**
     * Set while `content` is growing token by token, as with a streamed AI
     * reply. Re-renders are coalesced and the post-render DOM passes are
     * deferred until the stream ends, which keeps the pipeline from running
     * per character.
     */
    streaming?: boolean;
    /**
     * Language for untagged fences and code-shaped inline code (coding pages
     * pass the module's default language). Omit to highlight tagged fences only.
     */
    codeLanguage?: string;
  }

  let {
    content,
    variant = 'default',
    headingPrefix = 'md',
    streaming = false,
    codeLanguage = undefined
  }: Props = $props();

  let html = $state('');
  /**
   * The spinner is only for the very first render. Showing it on every
   * re-render makes streamed content flash, because the rendered reply gets
   * swapped out for a spinner between tokens.
   */
  let hasRendered = $state(false);
  let container = $state<HTMLDivElement>();
  /** Lightbox content: a raster/SVG image by URL, or an inline SVG string (diagrams). */
  let expandedImage = $state<{ src?: string; svg?: string; alt: string } | null>(null);

  /** Fastest re-render cadence while streaming. */
  const STREAM_RENDER_MS = 90;
  /** Bumped per render so a slow earlier pass can't overwrite a newer one. */
  let renderToken = 0;
  let renderStartedAt = 0;
  let throttleTimer: ReturnType<typeof setTimeout> | null = null;

  function slugify(text: string): string {
    const slug = text
      .toLowerCase()
      .replace(/<[^>]+>/g, '')
      .replace(/[`*_~[\]()]/g, '')
      .replace(/&[a-z0-9#]+;/g, '')
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '');
    return slug || 'section';
  }

  function assignHeadingIds(root: HTMLElement | null | undefined) {
    if (!root) return;
    const seen = new Map<string, number>();
    const headings = root.querySelectorAll<HTMLHeadingElement>('h1, h2, h3, h4');

    for (const heading of headings) {
      const base = `${headingPrefix}-${slugify(heading.textContent ?? '')}`;
      const count = seen.get(base) ?? 0;
      seen.set(base, count + 1);
      const id = count === 0 ? base : `${base}-${count + 1}`;
      heading.id = id;
      heading.dataset.markdownHeadingId = id;
    }
  }

  /** Reads a `--jc-*` token ("R G B") and returns it as a hex color mermaid can digest. */
  function jcHex(name: string, fallback: string): string {
    const triple = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    if (!triple) return fallback;
    const parts = triple.split(/\s+/).map(Number);
    if (parts.length !== 3 || parts.some(Number.isNaN)) return fallback;
    return '#' + parts.map((n) => n.toString(16).padStart(2, '0')).join('');
  }

  /**
   * Mermaid config derived from the app's theme tokens, so diagrams follow
   * [data-theme] like everything else. Uses the 'base' theme — the only one
   * mermaid allows themeVariables to fully override.
   */
  function mermaidConfig() {
    const light = document.documentElement.dataset.theme === 'paper';
    return {
      startOnLoad: false as const,
      theme: 'base' as const,
      themeVariables: {
        darkMode: !light,
        background: jcHex('--jc-bg5', '#0f1117'),
        primaryColor: jcHex('--jc-slate-800', '#1e293b'),
        primaryTextColor: jcHex('--jc-slate-200', '#e2e8f0'),
        primaryBorderColor: jcHex('--jc-slate-600', '#475569'),
        lineColor: jcHex('--jc-slate-500', '#64748b'),
        secondaryColor: jcHex('--jc-bg6', '#1e2535'),
        tertiaryColor: jcHex('--jc-panel', '#131720'),
        textColor: jcHex('--jc-slate-300', '#cbd5e1'),
        fontSize: '14px'
      },
      securityLevel: 'strict' as const,
      fontFamily: 'Inter, system-ui, sans-serif'
    };
  }

  let mermaidCounter = 0;

  /** Renders one diagram source into a wrapper, replacing its content. */
  async function renderMermaidInto(
    mermaid: typeof import('mermaid').default,
    wrapper: HTMLElement,
    source: string
  ): Promise<boolean> {
    const id = `mermaid-${Date.now()}-${mermaidCounter++}`;
    try {
      const { svg } = await mermaid.render(id, source);
      wrapper.innerHTML = svg;
      return true;
    } catch (err) {
      console.warn('[MarkdownRenderer] mermaid render error', err);
      return false;
    }
  }

  /** Marks a diagram wrapper as openable in the lightbox. */
  function makeDiagramExpandable(wrapper: HTMLElement) {
    wrapper.dataset.expandableDiagram = 'true';
    wrapper.tabIndex = 0;
    wrapper.setAttribute('role', 'button');
    wrapper.setAttribute('title', 'Open diagram');
    wrapper.setAttribute('aria-label', 'Open diagram');
  }

  /**
   * Find every <pre><code class="language-mermaid">…</code></pre> in the
   * container and replace it with the SVG produced by mermaid.render().
   * Each diagram gets a unique id so concurrent renders don't collide.
   * The source is kept on the wrapper so theme switches can re-render.
   */
  async function upgradeMermaidBlocks(root: HTMLElement | null | undefined) {
    if (!root || !browser) return;

    const blocks = root.querySelectorAll<HTMLElement>('pre > code.language-mermaid');
    if (blocks.length === 0) return;

    let mermaid: typeof import('mermaid').default;
    try {
      mermaid = (await import('mermaid')).default;
    } catch (err) {
      console.warn('[MarkdownRenderer] mermaid not available; leaving fences as code blocks', err);
      return;
    }

    mermaid.initialize(mermaidConfig());

    for (const codeEl of blocks) {
      const pre = codeEl.parentElement;
      if (!pre) continue;
      const source = codeEl.textContent ?? '';
      const wrapper = document.createElement('div');
      wrapper.className = 'mermaid-diagram';
      wrapper.dataset.mermaidSource = source;
      if (await renderMermaidInto(mermaid, wrapper, source)) {
        makeDiagramExpandable(wrapper);
        pre.replaceWith(wrapper);
      } else {
        pre.classList.add('mermaid-error');
      }
    }
  }

  /** Re-renders every mermaid diagram under the current theme tokens. */
  async function rethemeMermaidBlocks(root: HTMLElement | null | undefined) {
    if (!root || !browser) return;
    const wrappers = root.querySelectorAll<HTMLElement>('.mermaid-diagram[data-mermaid-source]');
    if (wrappers.length === 0) return;

    let mermaid: typeof import('mermaid').default;
    try {
      mermaid = (await import('mermaid')).default;
    } catch {
      return;
    }

    mermaid.initialize(mermaidConfig());
    for (const wrapper of wrappers) {
      await renderMermaidInto(mermaid, wrapper, wrapper.dataset.mermaidSource ?? '');
    }
  }

  /**
   * Upgrade ```chess fences (FEN + options) to inline SVG board diagrams,
   * mirroring the mermaid upgrade pass. Rendering is local and synchronous
   * apart from the module import; a malformed block keeps its code fence and
   * gains a small notice instead of breaking the page.
   */
  async function upgradeChessBlocks(root: HTMLElement | null | undefined) {
    if (!root || !browser) return;
    const blocks = root.querySelectorAll<HTMLElement>('pre > code.language-chess');
    if (blocks.length === 0) return;

    const { renderChessFenceHtml } = await import('$lib/chess/diagram.js');
    for (const codeEl of blocks) {
      const pre = codeEl.parentElement;
      if (!pre) continue;
      const result = renderChessFenceHtml(codeEl.textContent ?? '');
      if ('error' in result) {
        console.warn('[MarkdownRenderer] chess diagram error:', result.error);
        pre.classList.add('mermaid-error');
        continue;
      }
      const wrapper = document.createElement('div');
      wrapper.innerHTML = result.html;
      const figure = wrapper.firstElementChild;
      if (figure) pre.replaceWith(figure);
    }
  }

  /**
   * Upgrade ```geom fences to inline SVG geometry figures. Same shape as the
   * chess pass: local, synchronous after the import, and a malformed block
   * keeps its code fence rather than taking the page down with it.
   */
  async function upgradeGeomBlocks(root: HTMLElement | null | undefined) {
    if (!root || !browser) return;
    const blocks = root.querySelectorAll<HTMLElement>('pre > code.language-geom');
    if (blocks.length === 0) return;

    const { renderGeomFenceHtml } = await import('$lib/geometry/diagram.ts');
    for (const codeEl of blocks) {
      const pre = codeEl.parentElement;
      if (!pre) continue;
      const result = renderGeomFenceHtml(codeEl.textContent ?? '');
      if ('error' in result) {
        console.warn('[MarkdownRenderer] geom diagram error:', result.error, 'line', result.line);
        pre.classList.add('mermaid-error');
        continue;
      }
      const wrapper = document.createElement('div');
      wrapper.innerHTML = result.html;
      const figure = wrapper.firstElementChild as HTMLElement | null;
      if (figure) {
        makeDiagramExpandable(figure);
        pre.replaceWith(figure);
      }
    }
  }

  function enhanceImages(root: HTMLElement | null | undefined) {
    if (!root || !browser) return;

    const images = root.querySelectorAll<HTMLImageElement>('img');
    for (const image of images) {
      image.dataset.expandableImage = 'true';
      image.tabIndex = 0;
      image.setAttribute('role', 'button');
      image.setAttribute('title', 'Open image');
      image.setAttribute('aria-label', image.alt ? `Open image: ${image.alt}` : 'Open image');
    }
  }

  function openImage(image: HTMLImageElement) {
    expandedImage = {
      src: image.currentSrc || image.src,
      alt: image.alt || 'Course image'
    };
  }

  function openDiagram(wrapper: HTMLElement) {
    const svg = wrapper.querySelector('svg');
    if (!svg) return;
    expandedImage = {
      svg: svg.outerHTML,
      alt: 'Diagram'
    };
  }

  function closeImage() {
    expandedImage = null;
  }

  function expandTarget(target: EventTarget | null): (() => void) | null {
    if (target instanceof HTMLImageElement) return () => openImage(target);
    if (target instanceof Element) {
      const wrapper = target.closest<HTMLElement>('[data-expandable-diagram="true"]');
      if (wrapper) return () => openDiagram(wrapper);
    }
    return null;
  }

  function handleMarkdownClick(event: MouseEvent) {
    expandTarget(event.target)?.();
  }

  function handleMarkdownKeydown(event: KeyboardEvent) {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const open = expandTarget(event.target);
    if (!open) return;
    event.preventDefault();
    open();
  }

  function handleWindowKeydown(event: KeyboardEvent) {
    if (event.key === 'Escape' && expandedImage) closeImage();
  }

  async function render(source: string, isStreaming: boolean) {
    const token = ++renderToken;
    renderStartedAt = Date.now();

    if (!source.trim()) {
      html = '<p class="text-slate-500 italic">No content.</p>';
      hasRendered = true;
      return;
    }

    try {
      const { renderMarkdown } = await import('$lib/markdown/renderMarkdown.js');
      const next = await renderMarkdown(source);
      // A newer render started while this one was awaiting; its output wins.
      if (token !== renderToken) return;
      html = next;
    } catch (err) {
      if (token !== renderToken) return;
      console.error('[MarkdownRenderer] render error:', err);
      html = `<pre class="text-red-400">${source}</pre>`;
    }
    hasRendered = true;

    // Mermaid rendering and DOM decoration are pointless on a half-written
    // document, and mermaid.render() on a truncated fence throws. Wait for the
    // stream to finish; the effect re-runs with isStreaming false at the end.
    if (isStreaming) return;
    queueMicrotask(() => {
      assignHeadingIds(container);
      upgradeMermaidBlocks(container);
      upgradeChessBlocks(container);
      upgradeGeomBlocks(container);
      // Stale check: a newer render (or a new stream) must not be decorated
      // by this pass once its lazy highlight.js import resolves.
      void highlightCodeBlocks(container, () => token === renderToken, {
        defaultLanguage: codeLanguage
      });
      enhanceImages(container);
    });
  }

  $effect(() => {
    const source = content;
    // Tracked so a prefix change still triggers a re-render.
    void headingPrefix;
    const isStreaming = streaming;

    if (!isStreaming) {
      if (throttleTimer) {
        clearTimeout(throttleTimer);
        throttleTimer = null;
      }
      void render(source, false);
      return;
    }

    const elapsed = Date.now() - renderStartedAt;
    if (elapsed >= STREAM_RENDER_MS) {
      void render(source, true);
    } else if (!throttleTimer) {
      // Trailing edge, so the newest content still lands if tokens stop.
      // Deliberately not cleared on effect teardown: this effect re-runs on
      // every token, and clearing would starve the timer forever.
      throttleTimer = setTimeout(() => {
        throttleTimer = null;
        void render(content, streaming);
      }, STREAM_RENDER_MS - elapsed);
    }
  });

  $effect(() => {
    return () => {
      if (throttleTimer) clearTimeout(throttleTimer);
    };
  });

  $effect(() => {
    const root = container;
    if (!root) return;

    const clickListener = (event: MouseEvent) => handleMarkdownClick(event);
    const keydownListener = (event: KeyboardEvent) => handleMarkdownKeydown(event);
    root.addEventListener('click', clickListener);
    root.addEventListener('keydown', keydownListener);

    return () => {
      root.removeEventListener('click', clickListener);
      root.removeEventListener('keydown', keydownListener);
    };
  });

  onMount(() => {
    assignHeadingIds(container);
    upgradeMermaidBlocks(container);
    upgradeChessBlocks(container);
    upgradeGeomBlocks(container);
    const mountToken = renderToken;
    if (browser) {
      void highlightCodeBlocks(container, () => mountToken === renderToken, {
        defaultLanguage: codeLanguage
      });
    }
    enhanceImages(container);

    // Re-render mermaid diagrams when the app theme changes (the Appearance
    // menu dispatches this). Font/figure scale changes don't affect them.
    let lastTheme = document.documentElement.dataset.theme ?? '';
    const onAppearance = () => {
      const theme = document.documentElement.dataset.theme ?? '';
      if (theme === lastTheme) return;
      lastTheme = theme;
      void rethemeMermaidBlocks(container);
    };
    window.addEventListener('jc-appearance', onAppearance);
    return () => window.removeEventListener('jc-appearance', onAppearance);
  });
</script>

<svelte:window onkeydown={handleWindowKeydown} />

{#if !hasRendered}
  <div class="flex items-center gap-2 px-6 py-8 text-slate-500">
    <span class="inline-block h-4 w-4 animate-spin rounded-full border-2 border-slate-600 border-t-accent-400"></span>
    <span class="text-sm">Rendering…</span>
  </div>
{:else}
  <!-- eslint-disable-next-line svelte/no-at-html-tags -->
  <div
    bind:this={container}
    class="prose prose-invert prose-dark max-w-none
              {variant === 'reading' ? 'markdown-reading prose-base px-0 py-5' : ''}
              {variant === 'study' ? 'markdown-study prose-sm px-6 py-5' : ''}
              {variant === 'compact' ? 'markdown-compact prose-sm px-0 py-0' : ''}
              {variant === 'default' ? 'prose-sm px-6 py-5' : ''}
              prose-headings:font-semibold prose-headings:tracking-tight
              prose-a:text-accent-400 prose-a:no-underline hover:prose-a:underline
              prose-code:before:content-none prose-code:after:content-none
              prose-pre:rounded-lg prose-pre:border prose-pre:border-slate-700">
    {@html html}
  </div>
{/if}

{#if expandedImage}
  <div class="image-modal-shell">
    <button class="image-modal-backdrop" type="button" aria-label="Close image" onclick={closeImage}></button>
    <div
      class="image-modal"
      role="dialog"
      tabindex="-1"
      aria-modal="true"
      aria-label={expandedImage.alt}>
      <div class="image-modal-toolbar">
        <div class="image-modal-title">{expandedImage.alt}</div>
        <button type="button" class="image-modal-close" aria-label="Close image" onclick={closeImage}>
          x
        </button>
      </div>
      <div class="image-modal-canvas">
        {#if expandedImage.svg}
          <!-- eslint-disable-next-line svelte/no-at-html-tags -->
          <div class="image-modal-diagram">{@html expandedImage.svg}</div>
        {:else}
          <img src={expandedImage.src} alt={expandedImage.alt} />
        {/if}
      </div>
    </div>
  </div>
{/if}

<style>
  :global(.mermaid-diagram) {
    display: flex;
    justify-content: center;
    margin: 1.5rem 0;
    padding: 1rem;
    background: rgb(var(--jc-bg1));
    border: 1px solid rgb(var(--jc-slate-800));
    border-radius: 8px;
    overflow-x: auto;
  }
  :global(.mermaid-diagram svg) {
    max-width: 100%;
    height: auto;
  }
  /* Mermaid measures its HTML labels against the page default (14px, line-height
     1.5) before layout. The surrounding prose styles inflate line-height and
     font-size inside the foreignObjects, so labels overflow the boxes mermaid
     sized for them and get clipped. Pin them back to what was measured. */
  :global(.mermaid-diagram foreignObject div),
  :global(.mermaid-diagram foreignObject span),
  :global(.mermaid-diagram foreignObject p),
  :global(.image-modal-diagram foreignObject div),
  :global(.image-modal-diagram foreignObject span),
  :global(.image-modal-diagram foreignObject p) {
    margin: 0 !important;
    font-size: 14px !important;
    line-height: 1.5 !important;
  }
  :global(.mermaid-diagram[data-expandable-diagram='true']) {
    cursor: zoom-in;
    transition:
      border-color 150ms ease,
      box-shadow 150ms ease;
  }
  :global(.mermaid-diagram[data-expandable-diagram='true']:hover),
  :global(.mermaid-diagram[data-expandable-diagram='true']:focus-visible) {
    border-color: rgb(var(--jc-sky-400) / 0.75);
    box-shadow: 0 0 0 3px rgb(var(--jc-sky-400) / 0.16);
    outline: none;
  }
  :global(.mermaid-error) {
    border-color: rgb(var(--jc-red-700)) !important;
  }
  :global(.chess-diagram) {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
    margin: 1.5rem auto;
  }

  :global(.geom-diagram) {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.5rem;
    margin: 1.6rem auto;
    cursor: zoom-in;
  }
  :global(.geom-diagram svg) {
    max-width: 100%;
    height: auto;
    border-radius: 0.5rem;
    background: rgb(var(--jc-bg2));
    border: 1px solid rgb(var(--jc-line2));
    padding: 0.4rem;
  }
  :global(.geom-caption) {
    font-size: 0.82rem;
    color: rgb(var(--jc-slate-400));
    text-align: center;
    max-width: 44rem;
  }
  :global(.chess-diagram svg) {
    border-radius: 6px;
    box-shadow: 0 6px 18px rgb(0 0 0 / 0.35);
  }
  :global(.chess-diagram-caption) {
    color: rgb(var(--jc-slate-400));
    font-size: 0.8rem;
    text-align: center;
    font-style: italic;
  }
  :global(.prose :where(h1, h2, h3, h4)[data-markdown-heading-id]) {
    scroll-margin-top: 1.25rem;
  }
  :global(.prose img[data-expandable-image='true']) {
    cursor: zoom-in;
    transition:
      border-color 150ms ease,
      box-shadow 150ms ease;
  }
  :global(.prose img[data-expandable-image='true']:hover),
  :global(.prose img[data-expandable-image='true']:focus-visible) {
    border-color: rgb(var(--jc-sky-400) / 0.75);
    box-shadow: 0 0 0 3px rgb(var(--jc-sky-400) / 0.16);
    outline: none;
  }
  .image-modal-shell {
    position: fixed;
    inset: 0;
    z-index: 80;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 1rem;
  }
  .image-modal-backdrop {
    position: absolute;
    inset: 0;
    display: block;
    height: 100%;
    width: 100%;
    cursor: zoom-out;
    border: 0;
    background: rgb(var(--jc-slate-950) / 0.86);
    backdrop-filter: blur(10px);
  }
  .image-modal {
    position: relative;
    z-index: 1;
    display: flex;
    max-height: min(94vh, 1100px);
    width: min(92vw, 1200px);
    flex-direction: column;
    overflow: hidden;
    border: 1px solid rgb(var(--jc-slate-600) / 0.9);
    border-radius: 10px;
    background: rgb(var(--jc-slate-950));
    box-shadow: 0 24px 80px rgb(0 0 0 / 0.55);
  }
  .image-modal-toolbar {
    display: flex;
    min-height: 3rem;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    border-bottom: 1px solid rgb(var(--jc-slate-800) / 0.95);
    padding: 0.5rem 0.75rem 0.5rem 1rem;
  }
  .image-modal-title {
    overflow: hidden;
    color: rgb(var(--jc-slate-300));
    font-size: 0.875rem;
    font-weight: 600;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .image-modal-close {
    display: inline-flex;
    height: 2rem;
    width: 2rem;
    flex-shrink: 0;
    align-items: center;
    justify-content: center;
    border-radius: 6px;
    color: rgb(var(--jc-slate-300));
    font-size: 1.25rem;
    line-height: 1;
  }
  .image-modal-close:hover,
  .image-modal-close:focus-visible {
    background: rgb(var(--jc-slate-700) / 0.8);
    color: rgb(var(--jc-slate-50));
    outline: none;
  }
  .image-modal-canvas {
    overflow: auto;
    padding: 1rem;
  }
  .image-modal-canvas img {
    display: block;
    width: auto;
    max-width: 100%;
    max-height: calc(94vh - 6rem);
    height: auto;
    margin: 0 auto;
    border-radius: 6px;
    background: rgb(var(--jc-slate-50));
  }
  .image-modal-diagram {
    padding: 1rem;
    border-radius: 6px;
    background: rgb(var(--jc-bg1));
  }
  /* Mermaid stamps an inline max-width on its SVGs; in the lightbox, let the
     diagram fill the modal instead. */
  .image-modal-diagram :global(svg) {
    display: block;
    width: 100%;
    max-width: 100% !important;
    height: auto;
    max-height: calc(94vh - 9rem);
    margin: 0 auto;
  }
</style>
