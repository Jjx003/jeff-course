import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [
    sveltekit(),
    {
      name: 'course-metadata-invalidation',
      configureServer(server) {
        // Reuse Vite's watcher rather than recursively watching the catalog twice.
        const state = globalThis as { __jcCourseRevision?: number };
        server.watcher.on('all', (event, file) => {
          if (event === 'addDir' || event === 'unlinkDir' || /[\\/](course|module)\.yaml$/.test(file)) {
            state.__jcCourseRevision = (state.__jcCourseRevision ?? 0) + 1;
          }
        });
      }
    }
  ],

  // Monaco Editor is browser-only; exclude from SSR bundle analysis.
  // Workers are handled with no-op blobs inside CodeEditor.svelte (onMount only).
  // duckdb uses native binaries — must remain external so Vite doesn't try to bundle it.
  ssr: {
    noExternal: [],
    external: ['duckdb']
  },

  optimizeDeps: {
    // Pre-bundle monaco-editor so Vite doesn't re-process it on every page load.
    // monaco-vim is listed too: it is only imported when the user turns vim mode
    // on, and discovering it lazily forces a dev-server reload mid-edit.
    include: ['monaco-editor', 'monaco-vim']
  },

  // Allow the dev server to serve files from the courses directory.
  server: {
    // Bind IPv4 loopback. Tailscale Serve proxies to 127.0.0.1, but Vite's
    // default "localhost" resolves to IPv6 (::1) first on Windows, causing 502s.
    host: '127.0.0.1',
    // Permit access via Tailscale MagicDNS hostnames (e.g. machine.tailnet.ts.net).
    allowedHosts: ['.ts.net'],
    fs: {
      allow: ['..']
    }
  }
});
