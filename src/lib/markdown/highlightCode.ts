/**
 * highlightCode.ts
 *
 * Client-side syntax highlighting for code in rendered Markdown and for
 * standalone code panels. MarkdownRenderer.svelte calls this after inserting
 * HTML, the same way it upgrades mermaid/chess/geom fences, so the Markdown
 * pipeline (and SSR, InlineMarkdown, quiz labels…) stays untouched.
 *
 * Deliberately small:
 *   - highlight.js *core* plus only the grammars the courses use (Python,
 *     C++, SQL, Bash). CUDA fences reuse the C++ grammar. The Python grammar
 *     is wrapped with a few extra modes (calls, constructors, assignment
 *     targets, receivers) so ordinary lines like `best = alignments[0]` get
 *     colors, not only keywords and strings.
 *   - Lazy: nothing is imported until a page actually contains a supported
 *     target, and each grammar loads on first use.
 *   - No auto-detection. Tagged fences use their tag; ```text and unknown
 *     languages stay plain. Only when the caller passes a `defaultLanguage`
 *     (coding problem pages) are untagged fences that look like code and
 *     code-shaped inline spans (`print(best.score)`, `best[0]`) highlighted
 *     in that language; plain words, file names and diagram-like blocks are
 *     left alone.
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

/**
 * The stock Python grammar colors keywords, strings, `def` names and
 * `.method(` calls, but leaves most of a line plain. These extra modes sit
 * after its own (strings, comments, `def`/`class`, imports still win) and only
 * match identifiers that are not keywords/built-ins/literals, so those keep
 * their colors.
 */
function extendPython(base: LanguageFn): LanguageFn {
  return (hljs) => {
    const lang = base(hljs);
    const words = new Set<string>(['self']);
    const kw = lang.keywords;
    if (kw && typeof kw === 'object' && !Array.isArray(kw)) {
      for (const [group, list] of Object.entries(kw)) {
        if (group.startsWith('$')) continue;
        const items = Array.isArray(list) ? list : typeof list === 'string' ? list.split(/\s+/) : [];
        for (const item of items) {
          const name = String(item).split('|')[0];
          if (/^\w+$/.test(name)) words.add(name);
        }
      }
    }
    // The grammar compiles with the `u` flag, so \p{…} classes are fine here.
    const notWord = `(?!(?:${[...words].join('|')})(?![\\p{XID_Continue}]))`;
    const ident = `${notWord}[\\p{XID_Start}_][\\p{XID_Continue}]*`;
    const start = '(?<![\\p{XID_Continue}.])';
    const extra = [
      // Foo(...)  constructor / class call
      { scope: 'title.class', match: `${start}(?=[A-Z])${ident}(?=\\s*\\()`, relevance: 0 },
      // foo(...)  plain function call
      { scope: 'title.function.invoke', match: `${start}${ident}(?=\\s*\\()`, relevance: 0 },
      // name = …, name += …, name: T = …  at the start of a line
      {
        match: [
          '^[ \\t]*',
          ident,
          '(?=\\s*(?::[^=\\n]+)?(?:[-+*/%&|^@]|//|\\*\\*|<<|>>)?=(?!=))'
        ],
        scope: { 2: 'variable' },
        relevance: 0
      },
      // Module.attr / Class.attr  capitalised receiver (e.g. Align.PairwiseAligner)
      { scope: 'title.class', match: `${start}(?=[A-Z])${ident}(?=\\.[\\p{XID_Start}_])`, relevance: 0 },
      // name[…], name.attr  the object being indexed or accessed
      { scope: 'variable', match: `${start}${ident}(?=\\s*\\[|\\.[\\p{XID_Start}_])`, relevance: 0 }
    ];
    lang.contains = [...(lang.contains ?? []), ...extra];
    return lang;
  };
}

const GRAMMAR_LOADERS: Record<GrammarId, () => Promise<{ default: LanguageFn }>> = {
  python: () => import('highlight.js/lib/languages/python').then((m) => ({ default: extendPython(m.default) })),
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

/** Grammar for a language name ("python", "cuda"…), or null to leave it plain. */
function grammarForName(name: string | null | undefined): GrammarId | null {
  if (!name) return null;
  const lang = name.toLowerCase();
  return Object.prototype.hasOwnProperty.call(FENCE_LANGUAGES, lang) ? FENCE_LANGUAGES[lang] : null;
}

/** The grammar for a `<code class="language-xyz">`, or null to leave it plain. */
function grammarFor(code: HTMLElement): GrammarId | null {
  for (const cls of code.classList) {
    if (cls.startsWith('language-')) return grammarForName(cls.slice('language-'.length));
  }
  return null;
}

function hasLanguageClass(code: HTMLElement): boolean {
  for (const cls of code.classList) if (cls.startsWith('language-')) return true;
  return false;
}

const FILE_LIKE = /\.(?:py|ipynb|md|ya?ml|txt|json|csv|tsv|cpp|cc|cxx|hpp|h|cu|cuh|sh|js|ts|svelte|svg|png|jpe?g|gif|fasta|fa|pdb|cif|html?|toml|cfg|ini|duckdb)$/i;

/** Inline `code` that reads as a code expression rather than a word or name. */
function looksLikeInlineCode(text: string): boolean {
  const t = text.trim();
  if (!t || t.length > 160 || t.includes('\n')) return false;
  if (FILE_LIKE.test(t) || /^(?:https?:|\/|\.\/|~)/.test(t)) return false;
  return (
    /[\p{L}_][\p{L}\p{N}_]*\s*[([]/u.test(t) || // call or subscript: f(x), best[0]
    /[\p{L}_][\p{L}\p{N}_]*\.[\p{L}_]/u.test(t) || // attribute: best.score
    /^[\p{L}_][\p{L}\p{N}_]*\s*(?:[-+*/%]|\*\*|\/\/)?=(?!=)/u.test(t) || // assignment
    /^[rbfu]{0,2}(["']).*\1$/i.test(t) // string literal
  );
}

/**
 * Drop `# ...` and `// ...` line comments (at line start or after whitespace,
 * followed by a space or end of line), so arrows in a code comment do not make
 * the block look like a diagram. `#include` and `#define` are kept.
 */
function stripLineComments(text: string): string {
  return text.replace(/(^|\s)(?:#|\/\/)(?=\s|$).*$/gm, '$1');
}

/** Untagged fence that reads as code rather than output, a table or a diagram. */
function looksLikeCodeBlock(text: string): boolean {
  if (!text.trim() || /[\u2190-\u21ff\u2500-\u259f]/.test(stripLineComments(text))) return false;
  return /[=([]|^\s*(?:import|from|def|class|return|for|while|if|print|#include)\b/m.test(text);
}

type Target = { code: HTMLElement; grammar: GrammarId };

/** Load what the targets need and highlight them. Never throws. */
async function highlightTargets(targets: Target[], isCurrent: () => boolean): Promise<void> {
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
      console.warn(`[highlightCode] ${grammar} highlight failed; leaving code plain`, err);
    }
  }
}

/**
 * Highlight every supported fenced block under `root`. With `defaultLanguage`
 * (coding pages), untagged code-like fences and code-shaped inline spans are
 * highlighted in that language too. `isCurrent` is checked after each await
 * so a render superseded mid-load (new content, streaming) doesn't get
 * decorated; detached nodes are skipped for the same reason. Never throws:
 * failures leave the code as plain escaped text.
 */
export async function highlightCodeBlocks(
  root: HTMLElement | null | undefined,
  isCurrent: () => boolean = () => true,
  options: { defaultLanguage?: string | null } = {}
): Promise<void> {
  if (!root) return;
  const fallback = grammarForName(options.defaultLanguage);

  const targets: Target[] = [];
  for (const code of root.querySelectorAll<HTMLElement>('code')) {
    if (code.dataset.highlighted) continue;
    const inPre = code.parentElement?.tagName === 'PRE';
    let grammar: GrammarId | null = null;
    if (hasLanguageClass(code)) {
      grammar = inPre ? grammarFor(code) : null;
    } else if (fallback && !code.closest('.katex')) {
      const text = code.textContent ?? '';
      if (inPre ? looksLikeCodeBlock(text) : !code.closest('pre') && looksLikeInlineCode(text)) {
        grammar = fallback;
      }
    }
    if (grammar) targets.push({ code, grammar });
  }
  await highlightTargets(targets, isCurrent);
}

/**
 * Svelte action for a standalone `<code>` panel outside Markdown (the
 * Solution Code block): `<code use:highlightCode={{ code, language }}></code>`.
 * The action owns the element's text, so client-side navigation to another
 * module replaces the source instead of leaving stale highlighted spans.
 */
export function highlightCode(node: HTMLElement, params: { code: string; language: string }) {
  let token = 0;
  let current = params;
  const apply = (p: { code: string; language: string }) => {
    const mine = ++token;
    node.classList.remove('hljs');
    delete node.dataset.highlighted;
    node.textContent = p.code ?? '';
    const grammar = grammarForName(p.language);
    if (grammar) void highlightTargets([{ code: node, grammar }], () => mine === token);
  };
  apply(params);
  return {
    update(next: { code: string; language: string }) {
      if (next.code === current.code && next.language === current.language) return;
      current = next;
      apply(next);
    },
    destroy() {
      token++;
    }
  };
}
