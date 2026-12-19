// Koto-Nano: 100% client-side 8-step Neural Text-to-Audio engine (INT8 ONNX via onnxruntime-web)
// Pipeline: WordPiece -> CLAP-Distilled Text -> 8-Step Flow DiT (16x64) -> Mel-VAE Dec -> Vocos24k -> Pure-JS ISTFT

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";

function loadScriptOnce(src) {
  return new Promise((resolve, reject) => {
    if (window.ort) return resolve(window.ort);
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    s.onload = () => resolve(window.ort);
    s.onerror = () => reject(new Error("Failed to load onnxruntime-web"));
    document.head.appendChild(s);
  });
}

class WordPieceTokenizer {
  constructor(vocab) {
    this.vocab = vocab;
    this.clsId = vocab["[CLS]"] ?? 101;
    this.sepId = vocab["[SEP]"] ?? 102;
    this.unkId = vocab["[UNK]"] ?? 100;
    this.padId = vocab["[PAD]"] ?? 0;
  }

  encode(text, maxLen = 48) {
    const clean = String(text || "")
      .toLowerCase()
      .replace(/([.,!?;:()\-/"'])/g, " $1 ")
      .trim();
    const words = clean ? clean.split(/\s+/) : [];
    const ids = [this.clsId];
    for (const w of words) {
      if (ids.length >= maxLen - 1) break;
      if (this.vocab[w] !== undefined) {
        ids.push(this.vocab[w]);
        continue;
      }
      let start = 0;
      const sub = [];
      let bad = false;
      while (start < w.length) {
        let end = w.length;
        let found = null;
        while (start < end) {
          const piece = (start > 0 ? "##" : "") + w.slice(start, end);
          if (this.vocab[piece] !== undefined) {
            found = this.vocab[piece];
            break;
          }
          end--;
        }
        if (found === null) {
          bad = true;
          break;
        }
        sub.push(found);
        start = end;
      }
      if (bad) {
        ids.push(this.unkId);
      } else {
        for (const id of sub) {
          if (ids.length >= maxLen - 1) break;
          ids.push(id);
        }
      }
    }
    ids.push(this.sepId);
    const mask = new Array(ids.length).fill(1);
    return {
      inputIds: BigInt64Array.from(ids.map((x) => BigInt(x))),
      attentionMask: BigInt64Array.from(mask.map((x) => BigInt(x))),
      length: ids.length,
    };
  }
}

// Fast in-place Radix-2 FFT/IFFT for 1024-pt Vocos24k ISTFT
function fftInPlace(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nRe;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

// Vocos24k centered Hann ISTFT (n_fft=1024, hop=256) -> 24 kHz Float32Array
function istftVocos(realData, imagData, nFreqs = 513, nFrames = 256, nFft = 1024, hop = 256) {
  const pad = nFft >> 1;
  const outLen = (nFrames - 1) * hop + nFft;
  const y = new Float32Array(outLen);
  const wSum = new Float32Array(outLen);
  const win = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) {
    win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / nFft);
  }
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);

  for (let t = 0; t < nFrames; t++) {
    for (let f = 0; f < nFreqs; f++) {
      const idx = f * nFrames + t;
      re[f] = realData[idx];
      im[f] = imagData[idx];
    }
    for (let f = 1; f < nFreqs - 1; f++) {
      re[nFft - f] = re[f];
      im[nFft - f] = -im[f];
    }
    fftInPlace(re, im, true);
    const offset = t * hop;
    for (let i = 0; i < nFft; i++) {
      const w = win[i];
      y[offset + i] += re[i] * w;
      wSum[offset + i] += w * w;
    }
  }

  const trimmedLen = Math.max(0, outLen - 2 * pad);
  const pcm = new Float32Array(trimmedLen);
  let peak = 1e-6;
  for (let i = 0; i < trimmedLen; i++) {
    const denom = wSum[i + pad];
    const v = denom > 1e-8 ? y[i + pad] / denom : 0;
    pcm[i] = v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const scale = 0.92 / peak;
  for (let i = 0; i < trimmedLen; i++) pcm[i] *= scale;
  return pcm;
}

// Linear upsample 24kHz -> 48kHz stereo for KotoAudio player
function toStereo48k(mono24) {
  const n48 = mono24.length * 2;
  const left = new Float32Array(n48);
  const right = new Float32Array(n48);
  for (let i = 0; i < mono24.length; i++) {
    const a = mono24[i];
    const b = i + 1 < mono24.length ? mono24[i + 1] : a;
    left[2 * i] = a;
    left[2 * i + 1] = 0.5 * (a + b);
    right[2 * i] = a;
    right[2 * i + 1] = 0.5 * (a + b);
  }
  return { left, right, sampleRate: 48000 };
}

// Seeded Box-Muller PRNG for reproducible neural noise z_0
function seededGaussian(n, seed = 42) {
  let s = (seed >>> 0) || 1;
  const rand = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1));
    const th = 2 * Math.PI * u2;
    out[i] = r * Math.cos(th);
    if (i + 1 < n) out[i + 1] = r * Math.sin(th);
  }
  return out;
}

export class KotoNanoEngine {
  constructor(baseUrl = "./models/koto-nano") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.ready = false;
    this.loading = null;
  }

  async load(onProgress = () => {}) {
    if (this.ready) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      onProgress("Loading ONNX Runtime Web...");
      const ort = await loadScriptOnce(ORT_CDN);
      ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
      const opts = { executionProviders: ["wasm"] };

      onProgress("Loading vocabulary...");
      const vocab = await fetch(`${this.baseUrl}/vocab.json`).then((r) => {
        if (!r.ok) throw new Error("vocab.json not found");
        return r.json();
      });
      this.tokenizer = new WordPieceTokenizer(vocab);

      const loadSession = async (file, label) => {
        onProgress(`Loading ${label}...`);
        const buf = await fetch(`${this.baseUrl}/${file}`).then((r) => {
          if (!r.ok) throw new Error(`Failed to fetch ${file}`);
          return r.arrayBuffer();
        });
        return ort.InferenceSession.create(buf, opts);
      };

      this.textSess = await loadSession("koto_nano_text.onnx", "CLAP Text Encoder (5 MB)");
      this.flowSess = await loadSession("koto_nano_flow.onnx", "Flow DiT Generator (19 MB)");
      this.melSess = await loadSession("koto_nano_mel_dec.onnx", "Mel-VAE Decoder (2 MB)");
      this.vocosSess = await loadSession("koto_nano_vocos.onnx", "Vocos 24kHz Vocoder (14 MB)");
      this.ort = ort;
      this.ready = true;
      onProgress("Koto-Nano ready (client-side neural TTA)");
    })();
    return this.loading;
  }

  async generate(prompt, { steps = 8, seed = null, onProgress = () => {} } = {}) {
    if (!this.ready) await this.load(onProgress);
    const ort = this.ort;
    const t0 = performance.now();

    onProgress("Encoding prompt...");
    const tok = this.tokenizer.encode(prompt, 48);
    const textOut = await this.textSess.run({
      input_ids: new ort.Tensor("int64", tok.inputIds, [1, tok.length]),
      attention_mask: new ort.Tensor("int64", tok.attentionMask, [1, tok.length]),
    });
    const clapEmb = textOut.clap_emb;

    const useSeed = seed ?? Math.floor(Math.random() * 1e9);
    const z = seededGaussian(16 * 64, useSeed);
    const dt = 1.0 / steps;

    for (let s = 0; s < steps; s++) {
      onProgress(`Synthesizing latent flow (${s + 1}/${steps})...`);
      const out = await this.flowSess.run({
        z_t: new ort.Tensor("float32", z, [1, 16, 64]),
        t: new ort.Tensor("float32", Float32Array.from([s / steps]), [1]),
        clap_emb: clapEmb,
      });
      const v = out.v_pred.data;
      for (let i = 0; i < z.length; i++) z[i] += dt * v[i];
    }

    onProgress("Decoding 24 kHz neural audio...");
    const melOut = await this.melSess.run({
      z: new ort.Tensor("float32", z, [1, 16, 64]),
    });
    const vocOut = await this.vocosSess.run({ mel: melOut.mel });
    const pcm24 = istftVocos(vocOut.stft_real.data, vocOut.stft_imag.data, 513, 256, 1024, 256);
    const stereo48 = toStereo48k(pcm24);
    const ms = Math.round(performance.now() - t0);
    onProgress(`Generated 2.7s neural audio in ${ms} ms (seed ${useSeed})`);
    return { ...stereo48, ms, seed: useSeed };
  }
}
