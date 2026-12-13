# Real Rally Cockpit — v4

Turn the whole home screen into the inside of a Group B rally car, seen from the driver's seat. Instead of a web page with panels, you sit behind a dashboard full of physical controls that drive VehicleGPT.

## The experience

```text
┌───────────────── windscreen: 3D car twin / stage view ─────────────────┐
│  roadbook tripmeter (left)                 warning lamp cluster (right) │
├─────────────────────────────────────────────────────────────────────────┤
│  [RPM dial]   [ SPEED / RANGE big dial ]   [ battery temp ]  [ SoC ]    │
│   toggle row: SYS | THERM | XRAY | LAMPS | REPLAY   (flip-up guards)    │
│   push-to-talk knob + rotary question selector + engraved answer strip  │
└─────────────────────────────────────────────────────────────────────────┘
```

- Dashboard fascia: brushed alloy / carbon-weave surface, screws, engraved labels, Dymo-tape stickers, worn paint — built in CSS with theme tokens.
- Dials: real analogue needles with sweep-on-start ("ignition check"), needle overshoot and settle physics, backlit numerals.
- Toggle switches with flip-up safety covers: switch 3D modes (Systems / Thermal / X-ray), lamp test, replay. Click sound + snap animation.
- Rotary selector knob: drag or scroll to pick a preset question; detents click.
- Big push-to-talk button: press and hold; a VU meter needle reacts while "listening".
- Answer appears on a dot-matrix / engraved strip display plus a co-driver roadbook card that slides out of a slot, with evidence numbers stamped from the ledger.
- Warning lamps: real incandescent-style lamps that flicker on and stay lit when a warning fires.
- Ignition intro: first visit shows a key-turn — lamps test, dials sweep, then idle.
- Windscreen: the existing 3D car twin sits above the dash; selected subsystems react to switches and answers.
- Replay and Proof pages restyled as the co-driver's clipboard and the scrutineering sheet, matching the cockpit.

## Feel details

- Optional sound effects (switch click, knob detent, ignition chime) with a mute toggle, off by default sound respects user choice.
- Reduced-motion users get instant states, no sweeps.
- Mobile: dashboard becomes a vertical steering-wheel-centric layout with large switches.

## Technical details

- New components in src/components/cluster: DashFascia, NeedleDial (spring physics via framer-motion), ToggleSwitch (with guard), RotaryKnob (pointer + wheel, keyboard arrows), PushToTalk, DotMatrixDisplay, LampCluster, IgnitionSequence.
- Sounds generated with Web Audio (no files), client-only.
- All values still from scenario ledger tokens; ChassisScene receives mode/selection from switches.
- Update design memory: cockpit direction layered on the rally palette.
- Verify with Playwright on desktop and mobile: ignition, switches change 3D mode, knob selects question, answer shows ledger numbers.
