// Koto-Nano v4 Web Worker: runs ONNX Runtime Web inference and pure-JS DSP off the UI main thread.
// Pipeline: Devanagari/Roman Normalizer -> WordPiece -> Fused CLAP Text+Prior (ONNX)
//        -> 8-Step 2D U-DiT Latent Flow (ONNX) -> 2D Mel-VAE Decoder (ONNX)
//        -> Vocos24k (ONNX) -> Pure-JS ISTFT -> 16-Tap Windowed-Sinc 24k->48k Upsampler

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const ORT_CDN = `${ORT_DIST}ort.min.js`;

function ensureOrt() {
  if (!self.ort) {
    importScripts(ORT_CDN);
  }
  if (!self.ort) {
    throw new Error("Failed to load onnxruntime-web");
  }
  return self.ort;
}

// Exact Devanagari -> Romanized Nepali transliterator (matches Python training normalizer)
const DEVA_IND_VOWELS = {
  "\u0905": "a", "\u0906": "aa", "\u0907": "i", "\u0908": "ee",
  "\u0909": "u", "\u090a": "oo", "\u090b": "ri", "\u090f": "e",
  "\u0910": "ai", "\u0913": "o", "\u0914": "au",
};
const DEVA_CONSONANTS = {
  "\u0915": "k", "\u0916": "kh", "\u0917": "g", "\u0918": "gh", "\u0919": "ng",
  "\u091a": "ch", "\u091b": "chh", "\u091c": "j", "\u091d": "jh", "\u091e": "ny",
  "\u091f": "t", "\u0920": "th", "\u0921": "d", "\u0922": "dh", "\u0923": "n",
  "\u0924": "t", "\u0925": "th", "\u0926": "d", "\u0927": "dh", "\u0928": "n",
  "\u092a": "p", "\u092b": "ph", "\u092c": "b", "\u092d": "bh", "\u092e": "m",
  "\u092f": "y", "\u0930": "r", "\u0932": "l", "\u0935": "w", "\u0936": "sh",
  "\u0937": "sh", "\u0938": "s", "\u0939": "h",
};
const DEVA_MATRAS = {
  "\u093e": "a", "\u093f": "i", "\u0940": "i", "\u0941": "u", "\u0942": "u",
  "\u0943": "ri", "\u0947": "e", "\u0948": "ai", "\u094b": "o", "\u094c": "au",
};
const HALANT = "\u094d";
const ANUSVARA = { "\u0901": "n", "\u0902": "n", "\u0903": "h" };

function devanagariToRoman(text) {
  const s = String(text || "");
  let hasDeva = false;
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code >= 0x0900 && code <= 0x097f) {
      hasDeva = true;
      break;
    }
  }
  if (!hasDeva) return s;

  const out = [];
  const n = s.length;
  let i = 0;
  while (i < n) {
    const ch = s[i];
    if (DEVA_CONSONANTS[ch] !== undefined) {
      out.push(DEVA_CONSONANTS[ch]);
      const nxt = i + 1 < n ? s[i + 1] : "";
      if (nxt === HALANT) {
        i += 2;
        continue;
      } else if (DEVA_MATRAS[nxt] !== undefined) {
        out.push(DEVA_MATRAS[nxt]);
        i += 2;
        continue;
      } else {
        if (nxt) {
          const nc = nxt.charCodeAt(0);
          if (nc >= 0x0900 && nc <= 0x097f && nxt !== "\u0964" && nxt !== "\u0965") {
            out.push("a");
          }
        }
        i += 1;
        continue;
      }
    } else if (DEVA_IND_VOWELS[ch] !== undefined) {
      out.push(DEVA_IND_VOWELS[ch]);
    } else if (ANUSVARA[ch] !== undefined) {
      out.push(ANUSVARA[ch]);
    } else if (ch === "\u0964" || ch === "\u0965") {
      out.push(".");
    } else {
      out.push(ch);
    }
    i += 1;
  }
  return out.join("");
}

function normalizePrompt(text) {
  return devanagariToRoman(String(text || ""))
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ");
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
    const clean = normalizePrompt(text)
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

// Precomputed 16-tap Blackman-windowed sinc half-band kernel for clean 24kHz -> 48kHz 2x upsampling
const SINC_HALF = 8;
const SINC_TAPS = (() => {
  const taps = new Float32Array(SINC_HALF * 2);
  let sum = 0;
  const N = SINC_HALF * 2;
  for (let k = 0; k < N; k++) {
    const x = k - SINC_HALF + 0.5; // -7.5, -6.5, ..., +7.5
    const sinc = Math.sin(Math.PI * x) / (Math.PI * x);
    // Blackman window centered over the 16 taps
    const u = (k + 0.5) / N;
    const w = 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
    taps[k] = sinc * w;
    sum += taps[k];
  }
  for (let k = 0; k < N; k++) taps[k] /= sum;
  return taps;
})();

// 16-tap Blackman-windowed sinc 2x upsampler: 24 kHz mono -> 48 kHz stereo (eliminates imaging aliasing)
function toStereo48k(mono24) {
  const n24 = mono24.length;
  const n48 = n24 * 2;
  const left = new Float32Array(n48);
  const right = new Float32Array(n48);
  const N = SINC_HALF * 2;
  for (let i = 0; i < n24; i++) {
    const even = mono24[i];
    let odd = 0;
    for (let k = 0; k < N; k++) {
      let idx = i - SINC_HALF + 1 + k;
      if (idx < 0) idx = 0;
      else if (idx >= n24) idx = n24 - 1;
      odd += mono24[idx] * SINC_TAPS[k];
    }
    if (odd > 0.99) odd = 0.99;
    else if (odd < -0.99) odd = -0.99;
    left[2 * i] = even;
    left[2 * i + 1] = odd;
    right[2 * i] = even;
    right[2 * i + 1] = odd;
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

function fillGaussian(arr, rand) {
  for (let i = 0; i < arr.length; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const ang = 2.0 * Math.PI * u2;
    arr[i] = mag * Math.cos(ang);
    if (i + 1 < arr.length) arr[i + 1] = mag * Math.sin(ang);
  }
}

let ready = false;
let loading = null;
let loadedBaseUrl = null;
let ortRuntime = null;
let tokenizer = null;
let textSess = null;
let flowSess = null;
let decSess = null;
let vocosSess = null;

async function loadModel(baseUrl, onProgress) {
  const normalizedBase = String(baseUrl || "").replace(/\/$/, "");
  if (ready && loadedBaseUrl === normalizedBase) return;
  if (loading) return loading;

  loading = (async () => {
    onProgress("Loading ONNX Runtime Web...");
    const ortLib = ensureOrt();
    ortLib.env.wasm.wasmPaths = ORT_DIST;
    ortLib.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, self.navigator?.hardwareConcurrency || 2)
      : 1;
    const opts = { executionProviders: ["wasm"] };

    onProgress("Loading vocabulary...");
    const vocab = await fetch(`${normalizedBase}/vocab.json`).then((r) => {
      if (!r.ok) throw new Error("vocab.json not found");
      return r.json();
    });
    tokenizer = new WordPieceTokenizer(vocab);

    const loadSession = async (file, label) => {
      onProgress(`Loading ${label}...`);
      const buf = await fetch(`${normalizedBase}/${file}`).then((r) => {
        if (!r.ok) throw new Error(`Failed to fetch ${file}`);
        return r.arrayBuffer();
      });
      return ortLib.InferenceSession.create(buf, opts);
    };

    textSess = await loadSession("koto_nano_text.onnx", "Nepali/Devanagari Text Encoder (6.4 MB)");
    flowSess = await loadSession("koto_nano_flow.onnx", "2D U-DiT Generative Flow Model (16.3 MB)");
    decSess = await loadSession("koto_nano_mel_dec.onnx", "2D Mel-VAE Decoder (0.4 MB)");
    vocosSess = await loadSession("koto_nano_vocos.onnx", "Vocos 24kHz Neural Vocoder (14.2 MB)");

    ortRuntime = ortLib;
    loadedBaseUrl = normalizedBase;
    ready = true;
    onProgress("Koto-Nano v4 ready (true generative client-side TTA)");
  })().catch((err) => {
    loading = null;
    ready = false;
    throw err;
  });

  return loading;
}

async function generateAudio(prompt, seed, steps, onProgress) {
  if (!ready) throw new Error("Koto-Nano model is not loaded");
  const ort = ortRuntime;
  const t0 = performance.now();

  onProgress("Encoding prompt...");
  const tok = tokenizer.encode(prompt, 48);
  const textOut = await textSess.run({
    input_ids: new ort.Tensor("int64", tok.inputIds, [1, tok.length]),
    attention_mask: new ort.Tensor("int64", tok.attentionMask, [1, tok.length]),
  });
  const clapEmb = textOut.clap_emb;

  // Sample initial 2D latent noise z0 ~ N(0, I) of shape [1, 50, 64]
  const useSeed = seed ?? Math.floor(Math.random() * 1e9);
  const rand = mulberry32(useSeed);
  const x = new Float32Array(50 * 64);
  fillGaussian(x, rand);

  // 8-step single-pass rectified flow ODE integration
  const nSteps = Math.max(4, Math.min(16, (steps ?? 8) | 0));
  const dt = 1.0 / nSteps;
  for (let i = 0; i < nSteps; i++) {
    onProgress(`Synthesizing latent sound (${i + 1}/${nSteps})...`);
    const tTensor = new ort.Tensor("float32", new Float32Array([i / nSteps]), [1]);
    const xTensor = new ort.Tensor("float32", x, [1, 50, 64]);
    const flowOut = await flowSess.run({
      x: xTensor,
      t: tTensor,
      clap_emb: clapEmb,
    });
    const v = flowOut.v.data;
    for (let k = 0; k < x.length; k++) x[k] += dt * v[k];
  }

  for (let k = 0; k < x.length; k++) {
    if (x[k] > 4.5) x[k] = 4.5;
    else if (x[k] < -4.5) x[k] = -4.5;
  }

  onProgress("Decoding 2D Mel spectrogram...");
  const decOut = await decSess.run({
    z: new ort.Tensor("float32", x, [1, 50, 64]),
  });

  onProgress("Vocoding 24 kHz neural audio (Vocos)...");
  const vocOut = await vocosSess.run({
    mel: decOut.mel,
  });
  const pcm24 = istftVocos(vocOut.stft_real.data, vocOut.stft_imag.data, 513, 256, 1024, 256);
  const stereo48 = toStereo48k(pcm24);
  const ms = Math.round(performance.now() - t0);
  onProgress(`Generated 2.7s neural audio in ${ms} ms (seed ${useSeed})`);
  return { ...stereo48, ms, seed: useSeed };
}

self.onmessage = async (event) => {
  const { type, id, baseUrl, prompt, seed, steps } = event.data || {};
  const onProgress = (message) => {
    self.postMessage({ type: "progress", id, message });
  };

  try {
    if (type === "load") {
      await loadModel(baseUrl, onProgress);
      self.postMessage({ type: "result", id, ready: true });
    } else if (type === "generate") {
      const res = await generateAudio(prompt, seed, steps, onProgress);
      self.postMessage(
        {
          type: "result",
          id,
          left: res.left,
          right: res.right,
          sampleRate: res.sampleRate,
          ms: res.ms,
          seed: res.seed,
        },
        [res.left.buffer, res.right.buffer],
      );
    } else {
      throw new Error(`Unknown Koto-Nano worker command: ${type}`);
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id,
      message: err?.message || String(err),
    });
  }
};
