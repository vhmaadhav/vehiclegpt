// @lovable.dev/vite-tanstack-config already includes the following — do NOT add them manually
// or the app will break with duplicate plugins:
//   - TanStack devtools (dev-only, first), tanstackStart, viteReact, tailwindcss, tsConfigPaths,
//     nitro (build-only using cloudflare as a default target), VITE_* env injection, @ path alias,
//     React/TanStack dedupe, error logger plugins, and sandbox detection (port/host/strictPort).
// Never set ssr.external or resolve.external: the Worker has no runtime module resolution, so
// the build fails. Never add compression (compressPublicAssets, vite-plugin-compression):
// hosting already compresses at the edge.
// You can pass additional config via defineConfig({ vite: { ... }, etc... }) if needed.
import { defineConfig } from "@lovable.dev/vite-tanstack-config";

export default defineConfig({
  tanstackStart: {
    // Redirect TanStack Start's bundled server entry to src/server.ts (our SSR error wrapper).
    // nitro/vite builds from this
    server: { entry: "server" },
  },
  vite: {
    server: {
      // Dev-time proxy to the live demo server (demo/server.py, default :8770) so
      // same-origin /api calls reach it without CORS. Override the target with
      // VITE_PROXY_TARGET (e.g. the Pi 5's LAN address). In production the built
      // bundle is served by demo.server itself (same origin) or falls back to
      // the labelled sample replay.
      proxy: {
        "/api": {
          target: process.env["VITE_PROXY_TARGET"] ?? "http://127.0.0.1:8770",
          changeOrigin: true,
        },
      },
    },
  },
});
