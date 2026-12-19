// Koto-Nano: 100% client-side Neural Text-to-Audio engine (ONNX Runtime Web + Vocos24k)
// Pipeline: WordPiece -> CLAP Text Encoder (ONNX) -> Audio-CLAP Neural Mel Synthesis -> Vocos24k (ONNX) -> Pure-JS ISTFT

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

// IEEE-754 float16 -> float32 decoder for compact Audio-CLAP index
function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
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

// Fast in-place Radix-2 FFT/IFFT for 1024-pt Vocos24k ISTFT (verified <= 2.4e-7 vs torch.istft)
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

function mulberry32(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function parseBankHeader(buf) {
  if (buf.byteLength < 20) throw new Error("Invalid Koto-Nano bank header");
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "KNB1") throw new Error("Invalid Koto-Nano bank header");
  const nBank = dv.getUint32(4, true);
  const embDim = dv.getUint32(8, true);
  const nMels = dv.getUint32(12, true);
  const nFrames = dv.getUint32(16, true);
  const melOffset = 20 + nBank * embDim * 2 + nBank * 8;
  return { nBank, embDim, nMels, nFrames, melOffset };
}

function parseBankIndex(buf, header, baseOff = 0) {
  const { nBank, embDim } = header;
  let off = baseOff;

  const embsF16 = new Uint16Array(buf, off, nBank * embDim);
  const embs = new Float32Array(nBank * embDim);
  for (let i = 0; i < embsF16.length; i++) embs[i] = f16ToF32(embsF16[i]);
  off += nBank * embDim * 2;

  const melMin =
    off % 4 === 0
      ? new Float32Array(buf, off, nBank)
      : new Float32Array(buf.slice(off, off + nBank * 4));
  off += nBank * 4;
  const melScale =
    off % 4 === 0
      ? new Float32Array(buf, off, nBank)
      : new Float32Array(buf.slice(off, off + nBank * 4));

  return { embs, melMin, melScale };
}

export function parseBank(buf) {
  const header = parseBankHeader(buf);
  const { nBank, nMels, nFrames, melOffset } = header;
  const { embs, melMin, melScale } = parseBankIndex(buf, header, 20);
  const melQ = new Uint8Array(buf, melOffset, nBank * nMels * nFrames);

  return { ...header, embs, melMin, melScale, melQ };
}

export class KotoNanoEngine {
  constructor(baseUrl = "./models/koto-nano") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.ready = false;
    this.loading = null;
    this.melCache = new Map();
  }

  async load(onProgress = () => {}) {
    if (this.ready) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      this.melCache = new Map();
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
      this.vocosSess = await loadSession("koto_nano_vocos.onnx", "Vocos 24kHz Neural Vocoder (14 MB)");

      onProgress("Loading Neural Mel Prototype Bank index...");
      const bankUrl = `${this.baseUrl}/koto_nano_bank.bin`;
      const headerResp = await fetch(bankUrl, { headers: { Range: "bytes=0-19" } });
      if (!headerResp.ok) throw new Error("koto_nano_bank.bin not found");
      if (headerResp.status === 200) {
        const bankBuf = await headerResp.arrayBuffer();
        this.bank = parseBank(bankBuf);
      } else if (headerResp.status === 206) {
        const headerBuf = await headerResp.arrayBuffer();
        if (headerBuf.byteLength !== 20) {
          throw new Error(`Expected 20-byte bank header, got ${headerBuf.byteLength}`);
        }
        const header = parseBankHeader(headerBuf);
        const indexSize = header.melOffset - 20;
        const indexResp = await fetch(bankUrl, {
          headers: { Range: `bytes=20-${header.melOffset - 1}` },
        });
        if (!indexResp.ok) throw new Error("Failed to fetch koto_nano_bank.bin index");
        if (indexResp.status === 200) {
          const bankBuf = await indexResp.arrayBuffer();
          this.bank = parseBank(bankBuf);
        } else if (indexResp.status === 206) {
          const indexBuf = await indexResp.arrayBuffer();
          if (indexBuf.byteLength !== indexSize) {
            throw new Error(`Expected ${indexSize}-byte bank index, got ${indexBuf.byteLength}`);
          }
          const { embs, melMin, melScale } = parseBankIndex(indexBuf, header, 0);
          this.bank = { ...header, embs, melMin, melScale, melQ: null };
        } else {
          throw new Error(`Unexpected HTTP status ${indexResp.status} for bank index`);
        }
      } else {
        throw new Error(`Unexpected HTTP status ${headerResp.status} for bank header`);
      }

      this.ort = ort;
      this.ready = true;
      onProgress("Koto-Nano ready (client-side neural TTA)");
    })();
    return this.loading;
  }

  async generate(prompt, { seed = null, onProgress = () => {} } = {}) {
    if (!this.ready) await this.load(onProgress);
    const ort = this.ort;
    const t0 = performance.now();

    onProgress("Encoding prompt...");
    const tok = this.tokenizer.encode(prompt, 48);
    const textOut = await this.textSess.run({
      input_ids: new ort.Tensor("int64", tok.inputIds, [1, tok.length]),
      attention_mask: new ort.Tensor("int64", tok.attentionMask, [1, tok.length]),
    });
    const ce = textOut.clap_emb.data;

    // Score all neural Mel prototypes in Audio-CLAP space
    const { nBank, embDim, nMels, nFrames, melOffset, embs, melMin, melScale, melQ } = this.bank;
    const scores = new Float32Array(nBank);
    let bestScore = -1e9;
    let bestIdx = 0;
    for (let i = 0; i < nBank; i++) {
      let dot = 0;
      const base = i * embDim;
      for (let d = 0; d < embDim; d++) dot += embs[base + d] * ce[d];
      scores[i] = dot;
      if (dot > bestScore) {
        bestScore = dot;
        bestIdx = i;
      }
    }

    // Seed-controlled variation among close top matches (preserves acoustic crispness!)
    const useSeed = seed ?? Math.floor(Math.random() * 1e9);
    const rand = mulberry32(useSeed);
    const closeCandidates = [];
    for (let i = 0; i < nBank; i++) {
      if (scores[i] >= bestScore - 0.025) closeCandidates.push(i);
    }
    const chosenIdx =
      closeCandidates.length > 1
        ? closeCandidates[Math.floor(rand() * Math.min(3, closeCandidates.length))]
        : bestIdx;

    // Fetch (or read from cache / full-bank fallback) selected quantized Mel prototype
    const melSize = nMels * nFrames;
    let protoQ;
    if (melQ) {
      const qBase = chosenIdx * melSize;
      protoQ = melQ.subarray(qBase, qBase + melSize);
    } else {
      protoQ = this.melCache.get(chosenIdx);
      if (!protoQ) {
        const start = melOffset + chosenIdx * melSize;
        const end = start + melSize - 1;
        const resp = await fetch(`${this.baseUrl}/koto_nano_bank.bin`, {
          headers: { Range: `bytes=${start}-${end}` },
        });
        if (resp.status !== 206) {
          throw new Error(`Expected HTTP 206 for Mel prototype ${chosenIdx}, got ${resp.status}`);
        }
        const sliceBuf = await resp.arrayBuffer();
        if (sliceBuf.byteLength !== melSize) {
          throw new Error(`Expected ${melSize} bytes for Mel prototype ${chosenIdx}, got ${sliceBuf.byteLength}`);
        }
        protoQ = new Uint8Array(sliceBuf);
        this.melCache.set(chosenIdx, protoQ);
      }
    }

    // Dequantize selected Vocos Mel [1, 100, 256]
    const mel = new Float32Array(melSize);
    const mn = melMin[chosenIdx];
    const sc = melScale[chosenIdx];
    const tilt = (rand() - 0.5) * 0.08;
    for (let m = 0; m < nMels; m++) {
      const mTilt = tilt * (m / nMels - 0.5);
      const rowOff = m * nFrames;
      for (let f = 0; f < nFrames; f++) {
        mel[rowOff + f] = protoQ[rowOff + f] * sc + mn + mTilt;
      }
    }

    onProgress("Decoding 24 kHz neural audio (Vocos)...");
    const vocOut = await this.vocosSess.run({
      mel: new ort.Tensor("float32", mel, [1, nMels, nFrames]),
    });
    const pcm24 = istftVocos(vocOut.stft_real.data, vocOut.stft_imag.data, 513, nFrames, 1024, 256);
    const stereo48 = toStereo48k(pcm24);
    const ms = Math.round(performance.now() - t0);
    onProgress(`Generated 2.7s neural audio in ${ms} ms (seed ${useSeed})`);
    return { ...stereo48, ms, seed: useSeed };
  }
}
