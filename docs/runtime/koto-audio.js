// koto-audio.js: zero-dependency Web Audio runtime. Renders with the WASM core and plays through an
// AudioWorklet at the engine's native 48 kHz, with sample-accurate looping and position reporting.
export const WORKLET_SRC = `
class KotoPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.l = new Float32Array(0); this.r = new Float32Array(0);
    this.pos = 0; this.playing = false; this.loop = false; this.tick = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'load') { this.l = m.left; this.r = m.right; this.pos = 0; this.playing = false; }
      else if (m.type === 'play') { this.playing = true; this.loop = !!m.loop; if (Number.isFinite(m.from)) this.pos = Math.max(0, Math.min(this.l.length, Math.floor(m.from))); }
      else if (m.type === 'stop') { this.playing = false; this.pos = 0; this.port.postMessage({ type: 'pos', pos: 0, playing: false }); }
      else if (m.type === 'loop') { this.loop = !!m.loop; }
    };
  }
  process(_in, out) {
    const o = out[0], n = o[0].length, len = this.l.length;
    if (!this.playing || len === 0) { o[0].fill(0); o[1].fill(0); return true; }
    for (let i = 0; i < n; i++) {
      if (this.pos >= len) { if (this.loop) this.pos = 0; else { this.playing = false; o[0].fill(0, i); o[1].fill(0, i); this.pos = 0; this.port.postMessage({ type: 'ended' }); return true; } }
      o[0][i] = this.l[this.pos]; o[1][i] = this.r[this.pos]; this.pos++;
    }
    if ((this.tick++ & 7) === 0) this.port.postMessage({ type: 'pos', pos: this.pos / len, playing: this.playing });
    return true;
  }
}
registerProcessor('koto-player', KotoPlayer);`;

export class KotoAudio {
  constructor(onState = () => {}) {
    this.ctx = null;
    this.node = null;
    this.onState = onState;
    this.sampleRate = 48000;
  }
  async init() {
    if (this.ctx) {
      if (this.ctx.state === "suspended") await this.ctx.resume();
      return;
    }
    this.ctx = new AudioContext({
      sampleRate: this.sampleRate,
      latencyHint: "interactive",
    });
    const url = URL.createObjectURL(
      new Blob([WORKLET_SRC], { type: "text/javascript" }),
    );
    try {
      await this.ctx.audioWorklet.addModule(url);
    } catch (error) {
      await this.ctx.close();
      this.ctx = null;
      throw error;
    } finally {
      URL.revokeObjectURL(url);
    }
    this.node = new AudioWorkletNode(this.ctx, "koto-player", {
      outputChannelCount: [2],
    });
    this.node.connect(this.ctx.destination);
    this.node.port.onmessage = (e) => this.onState(e.data);
  }
  load(left, right) {
    this.node.port.postMessage({
      type: "load",
      left: left.slice(),
      right: right.slice(),
    });
  }
  async play(loop = false, from) {
    await this.init();
    this.node.port.postMessage({ type: "play", loop, from });
  }
  setLoop(loop) {
    if (this.node) this.node.port.postMessage({ type: "loop", loop });
  }
  stop() {
    if (this.node) this.node.port.postMessage({ type: "stop" });
  }
}

/** Encode planar f32 to a 16-bit stereo WAV Blob (for download). */
export function wavBlob(left, right, sr = 48000) {
  const n = left.length,
    buf = new ArrayBuffer(44 + n * 4),
    v = new DataView(buf);
  const w = (o, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
  };
  w(0, "RIFF");
  v.setUint32(4, 36 + n * 4, true);
  w(8, "WAVEfmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 2, true);
  v.setUint32(24, sr, true);
  v.setUint32(28, sr * 4, true);
  v.setUint16(32, 4, true);
  v.setUint16(34, 16, true);
  w(36, "data");
  v.setUint32(40, n * 4, true);
  const q = (x) => Math.max(-32768, Math.min(32767, Math.round(x * 32767)));
  for (let i = 0; i < n; i++) {
    v.setInt16(44 + i * 4, q(left[i]), true);
    v.setInt16(46 + i * 4, q(right[i]), true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
