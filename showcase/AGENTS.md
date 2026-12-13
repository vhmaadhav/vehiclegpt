<!-- LOVABLE:BEGIN -->
> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `add_connector` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.
<!-- LOVABLE:END -->

## Project rules
- The app is live-first: when the demo server (`demo/server.py`: `/api/ask`, `/api/hud`, `/api/asr`, `/api/tts`) is reachable it renders real answers, telemetry and voice via `src/lib/api.ts`; otherwise it falls back to the typed scenarios in `src/lib/scenarios.ts`, explicitly labelled "SAMPLE REPLAY · backend offline". Why: it must run anywhere for the demo video and judges, but must never fake a live backend.
- Every number in a replayed answer is a ledger token ({L1}) resolved from the scenario ledger, never literal text; live answers render the server's own spoken text, cockpit badge and evidence card verbatim. Why: this mirrors the product's "model never writes a number" guarantee.
- Visual direction is a minimal EV cabin: day/night tokens in src/styles.css (one accent, --volt), Inter Tight + JetBrains Mono, soft shadows and large radii; cabin UI lives in src/components/cabin. Why: the product is for EVs and must feel calm and premium.
- Theme switching goes through src/lib/theme.ts (html.dark + localStorage); the 3D scene is keyed on theme so it re-reads tokens. Why: WebGL colors are resolved once at mount.
- The cockpit vehicle twin uses React Three Fiber with the home route client-rendered; scene colors are resolved from the same theme tokens in the browser. Why: WebGL must not run during SSR, and the 3D view must stay visually identical to the rest of the cluster.
- No animation library; motion is CSS transitions and keyframes. Why: keeps the bundle light.
- Switch sounds use Web Audio synthesis in src/lib/sound.ts, off by default. Why: no audio files, and visitors opt in.
- Proof figures are the measured v4.1 shipped-system numbers and carry a provenance tier and repo source path (src/lib/scenarios.ts PROOF + CERT616); known limits are shown beside them. Why: judges must be able to trace every headline number to results/v4_prod/pi5_q4_v4_1_cert616_rerun.json or results/pi5/demo_v4_1_live_smoke.json, and numbers from non-shipped candidates (MiniCPM5, dev-set F1) must not appear.
- Unmatched questions fall back to the generic "refuse" scenario, and the ledger resolver throws on a missing entry. Why: the showcase must fail closed, like the product.
