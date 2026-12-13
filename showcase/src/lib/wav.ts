/**
 * Client-side WAV helpers for the live voice path.
 *
 * The browser's MediaRecorder produces compressed webm/opus; demo/server.py's
 * /api/asr expects a 16-bit PCM WAV (it resamples to 16 kHz itself). We decode
 * the recording with AudioContext and re-encode mono PCM16 WAV here.
 */

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
}

/** Encode mono float samples (any sample rate) as a 16-bit PCM WAV buffer. */
export function encodeWav(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const bytesPerSample = 2;
  const dataBytes = samples.length * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true); // byte rate
  view.setUint16(32, bytesPerSample, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const s = samples[i] ?? 0;
    const clamped = Math.max(-1, Math.min(1, s));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += bytesPerSample;
  }
  return buffer;
}

/** Mix an AudioBuffer down to mono Float32 samples. */
export function monoFromAudioBuffer(buffer: AudioBuffer): Float32Array {
  const channels = buffer.numberOfChannels;
  if (channels === 1) return buffer.getChannelData(0).slice();
  const length = buffer.length;
  const out = new Float32Array(length);
  for (let ch = 0; ch < channels; ch += 1) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < length; i += 1) out[i] = (out[i] ?? 0) + (data[i] ?? 0) / channels;
  }
  return out;
}

type AudioContextCtor = new () => AudioContext;

/** Decode a recorded Blob (webm/opus …) and re-encode it as a PCM16 WAV. */
export async function blobToWav(
  blob: Blob,
): Promise<{ wav: ArrayBuffer; sampleRate: number; durationS: number }> {
  const w = window as unknown as Record<string, AudioContextCtor | undefined>;
  const Ctor = w["AudioContext"] ?? w["webkitAudioContext"];
  if (!Ctor) throw new Error("Web Audio API unavailable");
  const ctx = new Ctor();
  try {
    const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
    const mono = monoFromAudioBuffer(decoded);
    return {
      wav: encodeWav(mono, decoded.sampleRate),
      sampleRate: decoded.sampleRate,
      durationS: decoded.duration,
    };
  } finally {
    void ctx.close().catch(() => undefined);
  }
}
