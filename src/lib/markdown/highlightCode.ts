/**
 * highlightCode.ts
 *
 * Client-side syntax highlighting for fenced code blocks in rendered Markdown.
 * MarkdownRenderer.svelte calls this after inserting HTML, the same way it
 * upgrades mermaid/chess/geom fences, so the Markdown pipeline (and SSR,
 * InlineMarkdown, quiz labels…) stays untouched.
 *
 * Deliberately small:
 *   - highlight.js *core* plus only the grammars the courses use (Python,
 *     C++, SQL, Bash). CUDA fences reuse the C++ grammar.
 *   - Lazy: nothing is imported until a page actually contains a supported
 *     fence, and each grammar loads on first use.
 *   - No auto-detection. Untagged fences, ```text, and unknown languages are
 *     left exactly as the renderer produced them. Inline code is never touched
 *     (only `pre > code.language-*`).
 *   - Safe: the source comes from `textContent`, and highlight.js escapes every
 *     text run it emits, so the resulting markup is only its own <span> tags.
 */

import type { HLJSApi, LanguageFn } from 'highlight.js';

type GrammarId = 'python' | 'cpp' | 'sql' | 'bash';

/** Fence language (lowercased) -> grammar. Anything not listed stays plain. */
const FENCE_LANGUAGES: Record<string, GrammarId> = {
  python: 'python',
  py: 'python',
  cpp: 'cpp',
  'c++': 'cpp',
  cc: 'cpp',
  cxx: 'cpp',
  hpp: 'cpp',
  cuda: 'cpp',
  cu: 'cpp',
  sql: 'sql',
  bash: 'bash',
  sh: 'bash',
  shell: 'bash',
  zsh: 'bash'
};

const GRAMMAR_LOADERS: Record<GrammarId, () => Promise<{ default: LanguageFn }>> = {
  python: () => import('highlight.js/lib/languages/python'),
  cpp: () => import('highlight.js/lib/languages/cpp'),
  sql: () => import('highlight.js/lib/languages/sql'),
  bash: () => import('highlight.js/lib/languages/bash')
};

let corePromise: Promise<HLJSApi> | null = null;
const grammarPromises = new Map<GrammarId, Promise<boolean>>();

function loadCore(): Promise<HLJSApi> {
  corePromise ??= import('highlight.js/lib/core').then((m) => m.default);
  return corePromise;
}

function loadGrammar(hljs: HLJSApi, id: GrammarId): Promise<boolean> {
  let pending = grammarPromises.get(id);
  if (!pending) {
    pending = GRAMMAR_LOADERS[id]()
      .then((m) => {
        if (!hljs.getLanguage(id)) hljs.registerLanguage(id, m.default);
        return true;
      })
      .catch((err) => {
        console.warn(`[highlightCode] could not load ${id} grammar`, err);
        grammarPromises.delete(id);
        return false;
      });
    grammarPromises.set(id, pending);
  }
  return pending;
}

/** The grammar for a `<code class="language-xyz">`, or null to leave it plain. */
function grammarFor(code: HTMLElement): GrammarId | null {
  for (const cls of code.classList) {
    if (!cls.startsWith('language-')) continue;
    const lang = cls.slice('language-'.length).toLowerCase();
    return Object.prototype.hasOwnProperty.call(FENCE_LANGUAGES, lang) ? FENCE_LANGUAGES[lang] : null;
  }
  return null;
}

/**
 * Highlight every supported fenced block under `root`. `isCurrent` is checked
 * after each await so a render superseded mid-load (new content, streaming)
 * doesn't get decorated; detached nodes are skipped for the same reason.
 * Never throws: failures leave the block as plain escaped text.
 */
export async function highlightCodeBlocks(
  root: HTMLElement | null | undefined,
  isCurrent: () => boolean = () => true
): Promise<void> {
  if (!root) return;

  const targets: Array<{ code: HTMLElement; grammar: GrammarId }> = [];
  for (const code of root.querySelectorAll<HTMLElement>('pre > code[class*="language-"]')) {
    if (code.dataset.highlighted) continue;
    const grammar = grammarFor(code);
    if (grammar) targets.push({ code, grammar });
  }
  if (targets.length === 0) return;

  let hljs: HLJSApi;
  try {
    hljs = await loadCore();
  } catch (err) {
    console.warn('[highlightCode] highlight.js unavailable; leaving code plain', err);
    corePromise = null;
    return;
  }
  if (!isCurrent()) return;

  const needed = [...new Set(targets.map((t) => t.grammar))];
  const loaded = await Promise.all(needed.map((id) => loadGrammar(hljs, id)));
  if (!isCurrent()) return;
  const ready = new Set(needed.filter((_, i) => loaded[i]));

  for (const { code, grammar } of targets) {
    if (!ready.has(grammar) || !code.isConnected || code.dataset.highlighted) continue;
    try {
      const source = code.textContent ?? '';
      const { value } = hljs.highlight(source, { language: grammar, ignoreIllegals: true });
      code.innerHTML = value;
      code.classList.add('hljs');
      code.dataset.highlighted = 'yes';
    } catch (err) {
      console.warn(`[highlightCode] ${grammar} highlight failed; leaving block plain`, err);
    }
  }
}
