/**
 * Textbook-style callouts for course Markdown.
 *
 * Course authors write ordinary Markdown; the renderer upgrades two shapes
 * into styled callout boxes:
 *
 *   1. A paragraph opening with a recognized bold label —
 *      `**Theorem:** ...`, `**Definition (Markov property):** ...`,
 *      `**Key idea:** ...` — becomes a single-paragraph callout.
 *
 *   2. A blockquote whose FIRST paragraph opens with such a label becomes a
 *      multi-paragraph callout of the same kind:
 *
 *          > **Derivation (the policy gradient):** Start from the objective...
 *          >
 *          > $$ ...math... $$
 *          >
 *          > ...which is the estimator the lab implements.
 *
 * Proof, derivation, and answer labels additionally render *collapsed*, as a
 * native <details>: the label becomes the summary and the body hides behind it,
 * so the reader meets the prompt and can attempt it before seeing the answer.
 *
 * Both degrade gracefully anywhere else Markdown is rendered (a git viewer
 * shows bold text / a plain blockquote). The label vocabulary deliberately
 * mirrors the LaTeX textbook theme's environments (definition, theorem,
 * example, key idea, pitfall...) so course emphasis maps one-to-one onto a
 * `/textbook` build. Keep the kinds in sync with the `.math-statement-*`
 * styles in `src/app.css` and the authoring docs in
 * `docs/course-authoring.md`.
 */

/** label (lowercased, parenthetical stripped) -> callout kind (css suffix). */
const CALLOUT_KINDS: Record<string, string> = {
  // formal statements — sky
  theorem: 'statement',
  lemma: 'statement',
  corollary: 'statement',
  proposition: 'statement',
  claim: 'statement',
  // definitions — emerald
  definition: 'definition',
  notation: 'definition',
  // worked examples — amber
  example: 'example',
  'worked example': 'example',
  // the one thing to retain — violet
  'key idea': 'keyidea',
  keyidea: 'keyidea',
  // why it's true / where it comes from — teal
  intuition: 'intuition',
  // mistakes worth naming — rose
  pitfall: 'pitfall',
  warning: 'pitfall',
  gotcha: 'pitfall',
  // history and asides — muted
  history: 'aside',
  aside: 'aside'
};

const PROOF_LABELS = [
  'proof',
  'proof sketch',
  'proof strategy',
  'proof of existence',
  'proof of uniqueness',
  'derivation'
];

/**
 * Labels whose whole point is that the reader should attempt the thing before
 * reading it. These render as a collapsed disclosure: the label is the
 * summary, the body is hidden until clicked.
 */
const REVEAL_LABELS = [
  'answer',
  'answers',
  'solution',
  'try it',
  'try first',
  'check yourself',
  'reveal'
];

/** Kinds that render collapsed, as <details> rather than <div>. */
const COLLAPSIBLE_KINDS = new Set(['proof', 'reveal']);

type HastNode = {
  type?: string;
  tagName?: string;
  value?: string;
  properties?: Record<string, unknown>;
  children?: HastNode[];
};

function textContent(node: HastNode | undefined): string {
  if (!node) return '';
  if (node.type === 'text') return node.value ?? '';
  return (node.children ?? []).map(textContent).join('');
}

function firstText(node: HastNode): string {
  const first = node.children?.[0];
  if (!first) return '';
  return textContent(first).trim();
}

function normalizedLabel(text: string): string | null {
  const match = text.match(/^([A-Za-z ]+(?:\s+\d+)?(?:\s*\([^)]+\))?)\s*:/);
  if (!match) return null;
  return match[1].replace(/\s+\d+$/, '').replace(/\s*\([^)]+\)$/, '').trim().toLowerCase();
}

function paragraphLabel(node: HastNode): string | null {
  if (node.tagName !== 'p') return null;
  const first = node.children?.[0];
  if (!first) return null;
  if (first.tagName === 'strong') return normalizedLabel(firstText(node));
  if (first.type === 'text') return normalizedLabel(first.value ?? '');
  return null;
}

/** The kind for a labelled node, or null when the label isn't ours. */
function calloutKind(label: string | null): string | null {
  if (!label) return null;
  if (label in CALLOUT_KINDS) return CALLOUT_KINDS[label];
  if (PROOF_LABELS.includes(label)) return 'proof';
  if (REVEAL_LABELS.includes(label)) return 'reveal';
  return null;
}

/** First element child of a blockquote that is a paragraph. */
function blockquoteLeadParagraph(node: HastNode): HastNode | null {
  if (node.tagName !== 'blockquote') return null;
  for (const child of node.children ?? []) {
    if (child.type === 'text' && !(child.value ?? '').trim()) continue;
    return child.tagName === 'p' ? child : null;
  }
  return null;
}

function classNames(value: unknown): string[] {
  if (Array.isArray(value)) return value.map(String);
  if (typeof value === 'string') return value.split(/\s+/).filter(Boolean);
  return [];
}

function addClass(node: HastNode, ...names: string[]) {
  node.properties ??= {};
  const next = new Set([...classNames(node.properties.className), ...names]);
  node.properties.className = Array.from(next);
}

function applyCallout(node: HastNode, kind: string) {
  node.tagName = 'div';
  if (kind === 'proof') {
    addClass(node, 'math-proof');
  } else {
    addClass(node, 'math-statement', `math-statement-${kind}`);
  }
}

/** The label text without its trailing colon: "Derivation (the trick)". */
function summaryText(strong: HastNode): string {
  return textContent(strong).trim().replace(/\s*:\s*$/, '');
}

/**
 * Render a callout collapsed, as a native <details>.
 *
 * The label becomes the <summary> and everything else becomes the hidden body,
 * so a derivation reads as an invitation to try it first rather than as an
 * answer the reader's eye has already landed on. <details> is used rather than
 * a scripted toggle because it works without JavaScript, is keyboard
 * operable, and is announced correctly by screen readers for free.
 *
 * Returns false when the shape is not one we can split cleanly — a label that
 * is plain text rather than bold, say — and the caller falls back to the
 * ordinary open callout.
 */
function applyCollapsible(node: HastNode, kind: string, lead: HastNode): boolean {
  const strong = lead.children?.[0];
  if (strong?.tagName !== 'strong') return false;

  const summary: HastNode = {
    type: 'element',
    tagName: 'summary',
    properties: {},
    children: [{ type: 'text', value: summaryText(strong) }]
  };

  // Drop the label from the lead paragraph; what follows it on the same line
  // is body text and stays. A lead paragraph that was *only* the label leaves
  // an empty <p>, so it goes.
  const rest = (lead.children ?? []).slice(1);
  // The label was followed by a space; without this the body opens with one.
  if (rest[0]?.type === 'text') rest[0].value = (rest[0].value ?? '').replace(/^\s+/, '');
  const leadHasBody = rest.some((n) => textContent(n).trim() !== '');
  lead.children = rest;

  const body =
    node === lead
      ? // Single-paragraph form: the paragraph itself becomes the details, so
        // its remaining inline children need re-wrapping in a paragraph.
        leadHasBody
        ? [{ type: 'element', tagName: 'p', properties: {}, children: rest } as HastNode]
        : []
      : (node.children ?? []).filter((child) => child !== lead || leadHasBody);

  node.tagName = 'details';
  node.properties = {};
  node.children = [summary, ...body];
  addClass(node, 'math-reveal', `math-reveal-${kind}`);
  return true;
}

/** Convert a matched node, collapsing it when the kind calls for that. */
function render(node: HastNode, kind: string, lead: HastNode) {
  if (COLLAPSIBLE_KINDS.has(kind) && applyCollapsible(node, kind, lead)) return;
  applyCallout(node, kind);
}

function transformChildren(parent: HastNode) {
  if (!parent.children?.length) return;

  for (const child of parent.children) {
    // Multi-paragraph form: a blockquote led by a labelled paragraph.
    const lead = blockquoteLeadParagraph(child);
    if (lead) {
      const kind = calloutKind(paragraphLabel(lead));
      if (kind) {
        render(child, kind, lead);
        // Deliberately no recursion into a converted callout: its lead
        // paragraph would match again and nest a second box.
        continue;
      }
    }

    // Single-paragraph form.
    const kind = calloutKind(paragraphLabel(child));
    if (kind) {
      render(child, kind, child);
      continue;
    }

    transformChildren(child);
  }
}

export function rehypeProofBlocks() {
  return (tree: HastNode) => {
    transformChildren(tree);
  };
}
