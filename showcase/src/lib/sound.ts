let ctx: AudioContext | null = null;
let enabled = false;

export function setSoundEnabled(on: boolean) { enabled = on; }
export function isSoundEnabled() { return enabled; }

function audio() {
  if (!enabled || typeof window === "undefined") return null;
  ctx ??= new AudioContext();
  return ctx;
}

/** Short mechanical tick: filtered noise burst. */
export function click(strength = 1) {
  const a = audio(); if (!a) return;
  const len = Math.floor(a.sampleRate * 0.025);
  const buf = a.createBuffer(1, len, a.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len) ** 3;
  const src = a.createBufferSource(); src.buffer = buf;
  const f = a.createBiquadFilter(); f.type = "bandpass"; f.frequency.value = 2400 * strength; f.Q.value = 1.4;
  const g = a.createGain(); g.gain.value = 0.5 * strength;
  src.connect(f).connect(g).connect(a.destination); src.start();
}

/** Two-tone ignition chime. */
export function chime() {
  const a = audio(); if (!a) return;
  [660, 880].forEach((hz, i) => {
    const o = a.createOscillator(); const g = a.createGain();
    o.type = "triangle"; o.frequency.value = hz;
    const t = a.currentTime + i * 0.16;
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.12, t + 0.02); g.gain.exponentialRampToValueAtTime(0.001, t + 0.5);
    o.connect(g).connect(a.destination); o.start(t); o.stop(t + 0.55);
  });
}
