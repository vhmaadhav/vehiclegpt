# v5: Minimal EV cabin redesign

Replace the Group B rally cockpit with a calm, premium EV cabin look in the spirit of a Polestar or Rivian centre screen. The app stays a standalone showcase with the same scenarios and evidence flow.

## Look and feel
- Two surfaces: warm white (day) and graphite (night), with a toggle; one accent colour, electric yellow-lime, used only for live values and the main action.
- Big, clear sans-serif type (one family, tight tracking), large numerals for state of charge and range, generous spacing, soft 1px dividers, no textures, stamps, screws or paper grids.
- Motion is quiet: soft fades, a slow charge ring fill, no needle overshoot or flicker.

## Home screen (centre-screen layout)
```text
+-----------------------------------------------------------+
| V/GPT          Offline · on-device          09:41   Day/Night |
+------------------------------+----------------------------+
|  71%   286 km                |   Ask your car             |
|  ───── charge ring           |   [ question field     ]   |
|                              |   suggested questions      |
|   3D car twin, clean studio  |   (pill row)               |
|   render, soft shadow        |   [ Hold to talk ]         |
|   Systems | Thermal | Body   |                            |
+------------------------------+----------------------------+
|  Answer card: short answer, highlighted figures,          |
|  evidence list and small chart, "how this was checked"    |
+-----------------------------------------------------------+
```
- The 3D twin becomes a clean studio model (solid matte body, light floor, subtle shadow) with thermal and systems modes as overlays, not wireframe glow.
- Battery, motors, tyres and climate shown as quiet status tiles beneath the car.
- Warnings appear as a single calm banner with the accent swapped for a soft red.

## Other pages
- Replay and Proof restyled with the same cards, type and spacing.

## Technical details
- Rewrite tokens in src/styles.css (light + dark), swap fonts in __root.tsx (e.g. Inter Tight + JetBrains Mono for figures).
- New src/components/cabin (ChargeRing, StatTile, AskPanel, AnswerCard, ModeSegment); retire cockpit and rally-only components from the home route.
- Update ChassisScene materials/lighting to read colours from the new tokens.
- Keep scenarios, ledger tokens and tests unchanged; update AGENTS.md rules and the visual-direction memory to "minimal EV cabin", recording the rally look as rejected (feels petrol-era).
- Verify desktop and mobile in the browser, both themes.
