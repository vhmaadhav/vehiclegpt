import { describe, expect, it } from "vitest";
import { encodeWav, monoFromAudioBuffer } from "@/lib/wav";

function ascii(view: DataView, offset: number, len: number): string {
  let out = "";
  for (let i = 0; i < len; i += 1) out += String.fromCharCode(view.getUint8(offset + i));
  return out;
}

describe("encodeWav", () => {
  it("writes a spec-conformant 16-bit PCM mono header the demo server can decode", () => {
    const samples = new Float32Array([0, 0.5, -0.5, 1, -1]);
    const buf = encodeWav(samples, 48000);
    const view = new DataView(buf);
    expect(buf.byteLength).toBe(44 + samples.length * 2);
    expect(ascii(view, 0, 4)).toBe("RIFF");
    expect(view.getUint32(4, true)).toBe(36 + samples.length * 2);
    expect(ascii(view, 8, 4)).toBe("WAVE");
    expect(ascii(view, 12, 4)).toBe("fmt ");
    expect(view.getUint32(16, true)).toBe(16); // fmt chunk size
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(48000); // sample rate
    expect(view.getUint32(28, true)).toBe(96000); // byte rate = sr × 2
    expect(view.getUint16(32, true)).toBe(2); // block align
    expect(view.getUint16(34, true)).toBe(16); // bits per sample
    expect(ascii(view, 36, 4)).toBe("data");
    expect(view.getUint32(40, true)).toBe(samples.length * 2);
  });

  it("encodes samples with correct polarity, scale and clamping", () => {
    const view = new DataView(encodeWav(new Float32Array([0, 0.5, -0.5, 1, -1, 1.5, -1.5]), 16000));
    expect(view.getInt16(44, true)).toBe(0);
    expect(view.getInt16(46, true)).toBe(16383); // 0.5 × 32767, positive scale
    expect(view.getInt16(48, true)).toBe(-16384); // −0.5 × 32768, negative scale
    expect(view.getInt16(50, true)).toBe(32767); // +1 clamps to full scale
    expect(view.getInt16(52, true)).toBe(-32768); // −1 clamps to full scale
    expect(view.getInt16(54, true)).toBe(32767); // over-range clamps
    expect(view.getInt16(56, true)).toBe(-32768);
  });

  it("handles an empty buffer", () => {
    const buf = encodeWav(new Float32Array(0), 16000);
    expect(buf.byteLength).toBe(44);
    expect(new DataView(buf).getUint32(40, true)).toBe(0);
  });
});

describe("monoFromAudioBuffer", () => {
  it("averages stereo channels into mono", () => {
    const buffer = {
      numberOfChannels: 2,
      length: 3,
      getChannelData: (ch: number) =>
        ch === 0 ? new Float32Array([1, 0.5, -1]) : new Float32Array([0.5, 0.5, 1]),
    } as unknown as AudioBuffer;
    const mono = monoFromAudioBuffer(buffer);
    expect(Array.from(mono)).toEqual([(1 + 0.5) / 2, 0.5, 0]);
  });

  it("copies a mono buffer without mixing", () => {
    const data = new Float32Array([0.25, -0.75]);
    const buffer = {
      numberOfChannels: 1,
      length: 2,
      getChannelData: () => data,
    } as unknown as AudioBuffer;
    const mono = monoFromAudioBuffer(buffer);
    expect(Array.from(mono)).toEqual([0.25, -0.75]);
    expect(mono).not.toBe(data); // a defensive copy
  });
});
