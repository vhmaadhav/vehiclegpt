// Shared layout constants for chapter s1 (The vehicle speaks). Private helper: only s1_capture.js imports this.
// Local coordinates, metres-ish, flow along +X. See s1_capture.js for the story.

export const NL = 7;                 // lanes = FACTS.sources.length
export const Y_L = 1.5;              // height of the signal lanes through the ingest cell and the raw slab
export const X_C0 = -4.0;            // ingest cell: entry wall
export const X_C1 = 1.0;             // ingest cell: exit wall
export const LANE_DZ = 0.62;
export const laneZ = (i) => (3 - i) * LANE_DZ;

// seven source port-modules on a gentle arc (ends curl toward the ingest cell)
export const srcX = (i) => -12.0 + 0.11 * (i - 3) * (i - 3);
export const srcZ = (i) => (3 - i) * 1.32;
export const MOD_W = 1.25;
export const portX = (i) => srcX(i) + MOD_W / 2 + 0.075;
export const PORT_Y = 0.27;

// storage strata: TWO slabs (raw, 1-minute rollups). Raw on top, rollups below.
export const TIER_H = 0.8;
export const PITCH = 0.96;           // distance between the two tier centre lines
export const RU = PITCH / 2;         // U-turn radius of the sinking path
export const Y0 = Y_L;               // raw slab centre
export const Y1 = Y_L - PITCH;       // rollup slab centre
export const SLAB_X0 = 1.5;
export const SLAB_X1 = 7.55;
export const SLAB_D = 5.5;
export const XR0 = 6.9;              // where raw dots turn down
export const XL1 = 2.3;              // where rollup dots come to rest

// isolation wall + one-way slot
export const X_W = 9.0;
export const Y_G = 1.7;
