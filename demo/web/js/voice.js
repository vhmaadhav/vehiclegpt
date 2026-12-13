/* VehicleGPT voice: read-aloud (TTS), push-to-talk (ASR) and the OEM warning chime.
 * Attaches window.VG.voice = { available:{asr,tts}, speak(text), stop(), chime() }.
 * Audio only goes to this car's own /api/tts and /api/asr endpoints.
 */
(function () {
  'use strict';
  const VG = (window.VG = window.VG || {});
  const MAX_TTS_CHARS = 600;
  const MAX_REC_MS = 15000;
  const NO_VOICE = 'Voice not loaded on this car';
  const NO_VOICE_PARKED = 'Voice not loaded on this car — type in Parked view';
  const CHECKING = 'Checking voice…';

  const $ = VG.$;
  const available = { asr: false, tts: false };
  let known = false;

  /* ---------------- text to speech ---------------- */
  let audio = null;
  let audioUrl = null;
  let speakSeq = 0;

  function stop() {
    speakSeq++;
    if (audio) { try { audio.pause(); audio.removeAttribute('src'); audio.load(); } catch (e) { /* ignore */ } }
    if (audioUrl) { try { URL.revokeObjectURL(audioUrl); } catch (e) { /* ignore */ } audioUrl = null; }
    audio = null;
  }

  function speakAllowed() {
    const b = $('btn-speak');
    return (!!b && b.getAttribute('aria-pressed') === 'true') || VG.state.mode === 'driving';
  }

  function speak(text) {
    const t = String(text || '').trim().slice(0, MAX_TTS_CHARS);
    if (!t || !available.tts || !speakAllowed()) return;
    stop();
    const mine = speakSeq;
    fetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: t })
    }).then((r) => (r.ok ? r.blob() : null))
      .then((blob) => {
        if (!blob || mine !== speakSeq) return;
        const url = URL.createObjectURL(blob);
        const a = new Audio(url);
        audio = a;
        audioUrl = url;
        a.onended = () => { if (audio === a) stop(); };
        a.play().catch(() => { /* autoplay refused: stay silent */ });
      })
      .catch(() => { /* voice is best effort */ });
  }

  /* ---------------- OEM warning chime (WebAudio) ---------------- */
  let chimeCtx = null;

  /* opts.safety = true: a safety alarm. It always sounds; the toggle only mutes non-safety chimes. */
  function chime(opts) {
    const b = $('btn-chime');
    const safety = !!(opts && opts.safety);
    if (!safety && (!b || b.getAttribute('aria-pressed') !== 'true')) return;
    stop();
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!chimeCtx) chimeCtx = new Ctx();
      const ctx = chimeCtx;
      if (ctx.state === 'suspended') ctx.resume().catch(() => {});
      [880, 1320].forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.value = freq;
        const t0 = ctx.currentTime + idx * 0.12;
        gain.gain.setValueAtTime(0.18, t0);
        gain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.16);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(t0);
        osc.stop(t0 + 0.17);
      });
    } catch (e) { /* no audio device: stay silent */ }
  }

  /* ---------------- push-to-talk (ASR) ---------------- */
  let capture = null;      // {stream, ctx, source, proc, chunks, sr, timer}
  let captureSrc = null;   // 'mic' | 'd' : which button started the capture
  let starting = false;
  let transcribing = false;

  function encodeWav16k(chunks, srcSr) {
    const total = chunks.reduce((s, c) => s + c.length, 0);
    const merged = new Float32Array(total);
    let off = 0;
    chunks.forEach((c) => { merged.set(c, off); off += c.length; });
    const dstSr = 16000;
    const nOut = Math.max(1, Math.round(merged.length * (dstSr / srcSr)));
    const ratio = (merged.length - 1) / Math.max(1, nOut - 1);
    const buf = new ArrayBuffer(44 + nOut * 2);
    const view = new DataView(buf);
    const wStr = (pos, s) => { for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i)); };
    wStr(0, 'RIFF'); view.setUint32(4, 36 + nOut * 2, true); wStr(8, 'WAVE');
    wStr(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
    view.setUint16(22, 1, true); view.setUint32(24, dstSr, true);
    view.setUint32(28, dstSr * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    wStr(36, 'data'); view.setUint32(40, nOut * 2, true);
    for (let i = 0; i < nOut; i++) {
      const pos = i * ratio, lo = Math.floor(pos), hi = Math.min(lo + 1, merged.length - 1);
      let v = merged[lo] * (1 - (pos - lo)) + merged[hi] * (pos - lo);
      v = Math.max(-1, Math.min(1, v));
      view.setInt16(44 + i * 2, Math.round(v * 32767), true);
    }
    return new Blob([buf], { type: 'audio/wav' });
  }

  function paintMic() {
    const listening = !!capture;
    const working = transcribing;
    const main = listening ? 'Listening… tap to stop' : working ? 'Transcribing…' : 'Ask by voice';
    const drv = listening ? 'Listening… tap to stop' : working ? 'Transcribing…' : 'Tap to ask';
    const ml = $('mic-label'); if (ml) ml.textContent = main;
    const dl = $('d-mic-l1'); if (dl) dl.textContent = drv;
    const bm = $('btn-mic'); if (bm) bm.setAttribute('aria-pressed', String(listening && captureSrc === 'mic'));
    const bd = $('d-mic'); if (bd) bd.setAttribute('aria-pressed', String(listening && captureSrc === 'd'));
  }

  function startCapture(src) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !Ctx) {
      VG.notice('Microphone is not available in this browser.');
      return;
    }
    stop();
    starting = true;
    navigator.mediaDevices.getUserMedia({ audio: true }).then((stream) => {
      starting = false;
      let ctx, source, proc;
      try {
        ctx = new Ctx();
        source = ctx.createMediaStreamSource(stream);
        proc = ctx.createScriptProcessor(4096, 1, 1);
      } catch (e) {
        stream.getTracks().forEach((t) => t.stop());
        VG.notice('Microphone could not start in this browser.');
        return;
      }
      const chunks = [];
      proc.onaudioprocess = (ev) => { chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0))); };
      source.connect(proc);
      proc.connect(ctx.destination);
      if (ctx.state === 'suspended') ctx.resume().catch(() => {});
      capture = { stream, ctx, source, proc, chunks, sr: ctx.sampleRate, timer: setTimeout(finishCapture, MAX_REC_MS) };
      captureSrc = src;
      paintMic();
      VG.notice('Listening. Tap to stop.');
    }).catch(() => {
      starting = false;
      VG.notice('Microphone permission was not granted.');
    });
  }

  function finishCapture() {
    const c = capture;
    if (!c) return;
    capture = null;
    captureSrc = null;
    clearTimeout(c.timer);
    try {
      c.proc.disconnect();
      c.source.disconnect();
      c.stream.getTracks().forEach((t) => t.stop());
      c.ctx.close();
    } catch (e) { /* already torn down */ }
    const wav = encodeWav16k(c.chunks, c.sr);
    transcribing = true;
    paintMic();
    VG.notice('Transcribing offline');
    fetch('/api/asr', { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: wav })
      .then(async (r) => {
        let j = {};
        try { j = await r.json(); } catch (e) { j = {}; }
        return { ok: r.ok, j: j || {} };
      })
      .then((res) => {
        const text = res.j.text ? String(res.j.text).trim() : '';
        if (text) {
          VG.notice('');
          const q = $('q');
          if (q) q.value = text;
          // The ASR fields travel with the transcript: the server gates low-confidence speech before any route.
          const asr = {
            input_mode: 'voice',
            asr_confidence: typeof res.j.asr_confidence === 'number' ? res.j.asr_confidence : null,
            asr_parseable: typeof res.j.asr_parseable === 'boolean' ? res.j.asr_parseable : null
          };
          if (typeof VG.ask === 'function') VG.ask(text, asr);
        } else {
          VG.notice(res.j.error || (res.ok ? 'No speech detected.' : 'Offline speech recognition failed. Try again.'));
        }
      })
      .catch(() => VG.notice('Offline speech recognition failed. Try again.'))
      .finally(() => { transcribing = false; paintMic(); });
  }

  function toggleMic(src) {
    if (capture) { finishCapture(); return; }
    if (starting || transcribing || !available.asr) return;
    startCapture(src);
  }

  /* ---------------- availability ---------------- */
  const L2_OK = (() => { const el = $('d-mic-l2'); return el ? el.textContent : ''; })();

  function applyAvailability() {
    const ts = $('btn-speak');
    if (ts) {
      ts.disabled = !known || !available.tts;
      if (!known) ts.setAttribute('title', CHECKING);
      else if (!available.tts) ts.setAttribute('title', NO_VOICE);
      else ts.removeAttribute('title');
    }
    if (known && !available.tts) stop();
    const asrOff = known && !available.asr;
    for (const id of ['btn-mic', 'd-mic']) {
      const b = $(id);
      if (!b) continue;
      b.disabled = !known || !available.asr;
      if (!known) b.setAttribute('title', CHECKING);
      else if (!available.asr) b.setAttribute('title', NO_VOICE);
      else b.removeAttribute('title');
    }
    const l2 = $('d-mic-l2');
    if (l2) l2.textContent = asrOff ? NO_VOICE_PARKED : L2_OK;
    if (asrOff && capture) finishCapture();
  }

  VG.on('health', (h) => {
    const v = (h && h.voice) || {};
    available.asr = !!v.asr;
    available.tts = !!v.tts;
    known = true;
    VG.voice.available = available;
    applyAvailability();
  });

  /* ---------------- wiring ---------------- */
  const bSpeak = $('btn-speak');
  if (bSpeak) bSpeak.addEventListener('click', () => {
    if (bSpeak.disabled) return;
    const on = bSpeak.getAttribute('aria-pressed') !== 'true';
    bSpeak.setAttribute('aria-pressed', String(on));
    if (!on) stop();
  });

  const bChime = $('btn-chime');
  if (bChime) bChime.addEventListener('click', () => {
    const on = bChime.getAttribute('aria-pressed') !== 'true';
    bChime.setAttribute('aria-pressed', String(on));
    VG.notice(on ? 'Warning chime on.' : 'Chime off for answers. Safety alarms still sound.');
  });

  const bMic = $('btn-mic');
  if (bMic) bMic.addEventListener('click', () => toggleMic('mic'));
  const bDMic = $('d-mic');
  if (bDMic) bDMic.addEventListener('click', () => toggleMic('d'));

  VG.voice = { available, speak, stop, chime };
  applyAvailability();
})();
