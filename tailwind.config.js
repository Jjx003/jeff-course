/** @type {import('tailwindcss').Config} */

// Every themed palette resolves through the `--jc-<hue>-<shade>` CSS
// variables defined at the bottom of src/app.css (see the jc-theme-tokens
// block there). A theme is just a block of variable overrides, so utility
// classes and component <style> colors move together.
const SHADES = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950];
const varScale = (hue) =>
  Object.fromEntries(
    SHADES.map((s) => [s, `rgb(var(--jc-${hue}-${s}) / <alpha-value>)`])
  );
const jc = (name) => `rgb(var(--jc-${name}) / <alpha-value>)`;

export default {
  content: ['./src/**/*.{html,js,svelte,ts}'],
  theme: {
    extend: {
      colors: {
        slate: varScale('slate'),
        blue: varScale('blue'),
        sky: varScale('sky'),
        indigo: varScale('indigo'),
        violet: varScale('violet'),
        green: varScale('green'),
        emerald: varScale('emerald'),
        teal: varScale('teal'),
        red: varScale('red'),
        rose: varScale('rose'),
        amber: varScale('amber'),
        yellow: varScale('yellow'),
        orange: varScale('orange'),
        surface: {
          50:  '#f8f9fa',
          100: '#f1f3f5',
          200: '#e9ecef',
          700: '#343a40',
          800: '#212529',
          900: jc('bg3'),
          950: jc('bg0')
        },
        accent: {
          400: jc('blue-400'),
          500: jc('blue-500'),
          600: jc('blue-600')
        }
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Fira Code', 'Cascadia Code', 'monospace']
      },
      typography: () => ({
        invert: {
          css: {
            '--tw-prose-body':          'rgb(var(--jc-slate-300))',
            '--tw-prose-headings':      'rgb(var(--jc-slate-100))',
            '--tw-prose-lead':          'rgb(var(--jc-slate-400))',
            '--tw-prose-links':         'rgb(var(--jc-blue-400))',
            '--tw-prose-bold':          'rgb(var(--jc-slate-100))',
            '--tw-prose-counters':      'rgb(var(--jc-slate-400))',
            '--tw-prose-bullets':       'rgb(var(--jc-slate-500))',
            '--tw-prose-hr':            'rgb(var(--jc-slate-700))',
            '--tw-prose-quotes':        'rgb(var(--jc-slate-300))',
            '--tw-prose-quote-borders': 'rgb(var(--jc-slate-600))',
            '--tw-prose-captions':      'rgb(var(--jc-slate-400))',
            '--tw-prose-code':          'rgb(var(--jc-sky-300))',
            '--tw-prose-pre-code':      'rgb(var(--jc-slate-300))',
            '--tw-prose-pre-bg':        'rgb(var(--jc-slate-800))',
            '--tw-prose-th-borders':    'rgb(var(--jc-slate-600))',
            '--tw-prose-td-borders':    'rgb(var(--jc-slate-700))'
          }
        }
      })
    }
  },
  plugins: [
    // @tailwindcss/typography is added for prose classes used in MarkdownRenderer
    // Install: npm install -D @tailwindcss/typography
    require('@tailwindcss/typography')
  ]
};
