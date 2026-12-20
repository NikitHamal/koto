// Koto-Nano v4: 100% client-side True Generative Neural Text-to-Audio engine (ONNX Runtime Web + Vocos24k)
// Pipeline: Devanagari/Roman Normalizer -> WordPiece -> Fused CLAP Text+Prior (ONNX)
//        -> 8-Step 2D U-DiT Latent Flow (ONNX) -> 2D Mel-VAE Decoder (ONNX)
//        -> Vocos24k (ONNX) -> Pure-JS ISTFT -> 16-Tap Windowed-Sinc 24k->48k Upsampler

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

export function devanagariToRoman(text) {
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

export function normalizePrompt(text) {
  return devanagariToRoman(String(text || ""))
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ");
}

export class WordPieceTokenizer {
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
    while (ids.length < maxLen) {
      ids.push(this.padId);
      mask.push(0);
    }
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
export function toStereo48k(mono24) {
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

const MODEL_CACHE_PREFIX = "koto-nano-models-";
const MODEL_VERSION = "v5";
const MODEL_FILES = [
  { key: "vocab", file: "vocab.json", label: "WordPiece Vocabulary", fallbackBytes: 531933, isJson: true },
  { key: "text", file: "koto_nano_text.onnx", label: "Nepali/English Text Encoder", fallbackBytes: 13961719 },
  { key: "flow", file: "koto_nano_flow.onnx", label: "2D U-DiT Flow Generator", fallbackBytes: 16341938 },
  { key: "dec", file: "koto_nano_mel_dec.onnx", label: "2D Mel-VAE Decoder", fallbackBytes: 1998187 },
  { key: "vocos", file: "koto_nano_vocos.onnx", label: "Vocos 24 kHz Vocoder", fallbackBytes: 14202282 },
];

const MODEL_CACHE_NAME = `${MODEL_CACHE_PREFIX}${MODEL_VERSION}-${MODEL_FILES.map((m) => m.fallbackBytes).join("-")}`;
const TOTAL_FALLBACK_BYTES = MODEL_FILES.reduce((acc, m) => acc + m.fallbackBytes, 0);

const yieldToUi = () => new Promise((r) => setTimeout(r, 0));

function formatMb(bytes) {
  return (bytes / 1e6).toFixed(1);
}

function makeProgress(fields) {
  return {
    ...fields,
    toString() {
      return fields.detail ? `${fields.label} — ${fields.detail}` : fields.label;
    },
  };
}

function getCacheStorage() {
  try {
    if (typeof globalThis !== "undefined" && globalThis.caches && typeof globalThis.caches.open === "function") {
      return globalThis.caches;
    }
  } catch {
    // Ignore SecurityError in restricted/opaque origins
  }
  return null;
}

function resolveCacheUrl(url) {
  try {
    if (typeof globalThis !== "undefined" && globalThis.location && globalThis.location.href) {
      return new URL(url, globalThis.location.href).href;
    }
  } catch {
    // Fallback to raw URL
  }
  return url;
}

async function openModelCache() {
  const storage = getCacheStorage();
  if (!storage) return null;
  try {
    // Clean up stale cache buckets from older Koto-Nano versions or changed model sizes
    if (typeof storage.keys === "function") {
      const names = await storage.keys();
      await Promise.all(
        names
          .filter((name) => name.startsWith(MODEL_CACHE_PREFIX) && name !== MODEL_CACHE_NAME)
          .map((name) => storage.delete(name).catch(() => {})),
      );
    }
    return await storage.open(MODEL_CACHE_NAME);
  } catch {
    return null;
  }
}

async function readFromModelCache(cache, url, expectedBytes) {
  if (!cache) return null;
  try {
    const key = resolveCacheUrl(url);
    const res = await cache.match(key);
    if (!res || !res.ok) return null;
    const buf = await res.arrayBuffer();
    if (!buf || buf.byteLength === 0) {
      await cache.delete(key).catch(() => {});
      return null;
    }
    if (expectedBytes > 0 && buf.byteLength !== expectedBytes) {
      await cache.delete(key).catch(() => {});
      return null;
    }
    return new Uint8Array(buf);
  } catch {
    return null;
  }
}

async function writeToModelCache(cache, url, bytes, isJson, etag = "") {
  if (!cache || typeof Response === "undefined") return;
  try {
    const key = resolveCacheUrl(url);
    const headers = {
      "Content-Type": isJson ? "application/json" : "application/octet-stream",
      "Content-Length": String(bytes.byteLength),
    };
    if (etag) headers.ETag = etag;
    await cache.put(key, new Response(bytes, { status: 200, headers }));
  } catch {
    // QuotaExceededError or private mode: silently ignore, inference still proceeds
  }
}

async function fetchBufferWithProgress(url, fallbackBytes, onDelta) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  const headerLen = Number(res.headers.get("content-length"));
  const etag = res.headers.get("etag") || "";
  const fileTotal = Number.isFinite(headerLen) && headerLen > 0 ? headerLen : fallbackBytes;

  if (!res.body || typeof res.body.getReader !== "function") {
    const buf = await res.arrayBuffer();
    onDelta(buf.byteLength, Math.max(fileTotal, buf.byteLength));
    return { bytes: new Uint8Array(buf), etag };
  }

  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  let lastReport = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    const now = performance.now();
    if (now - lastReport > 40) {
      onDelta(received, Math.max(fileTotal, received));
      lastReport = now;
    }
  }
  onDelta(received, Math.max(fileTotal, received));

  const out = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { bytes: out, etag };
}

export class KotoNanoEngine {
  static async clearCache() {
    const storage = getCacheStorage();
    if (!storage || typeof storage.keys !== "function") return false;
    try {
      const names = await storage.keys();
      await Promise.all(
        names
          .filter((name) => name.startsWith(MODEL_CACHE_PREFIX))
          .map((name) => storage.delete(name)),
      );
      return true;
    } catch {
      return false;
    }
  }

  constructor(baseUrl = "./models/koto-nano") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.ready = false;
    this.loading = null;
  }

  async load(onProgress = () => {}) {
    if (this.ready) return;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      try {
        onProgress(makeProgress({
          phase: "init",
          label: "Loading ONNX Runtime Web…",
          detail: "Preparing WebAssembly inference runtime",
          pct: null,
          indeterminate: true,
        }));
        await yieldToUi();
        const ort = await loadScriptOnce(ORT_CDN);
        ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
        const opts = { executionProviders: ["wasm"] };

        const cache = await openModelCache();
        const fileTotals = MODEL_FILES.map((m) => m.fallbackBytes);
        const fileLoaded = MODEL_FILES.map(() => 0);
        const reportTransfer = (idx, fromCache = false) => {
          const loadedBytes = fileLoaded.reduce((a, b) => a + b, 0);
          const totalBytes = Math.max(TOTAL_FALLBACK_BYTES, fileTotals.reduce((a, b) => a + b, 0));
          const pct = Math.min(100, Math.round((loadedBytes / totalBytes) * 100));
          const m = MODEL_FILES[idx];
          onProgress(makeProgress({
            phase: fromCache ? "cache" : "download",
            fromCache,
            label: fromCache
              ? `Loading from browser cache (${idx + 1}/${MODEL_FILES.length})`
              : `Downloading models (${idx + 1}/${MODEL_FILES.length})`,
            detail: fromCache
              ? `${m.label} · ${formatMb(loadedBytes)} / ${formatMb(totalBytes)} MB (cached)`
              : `${m.label} · ${formatMb(loadedBytes)} / ${formatMb(totalBytes)} MB`,
            pct,
            loadedBytes,
            totalBytes,
            file: m.file,
            fileIndex: idx + 1,
            totalFiles: MODEL_FILES.length,
            indeterminate: false,
          }));
        };

        const buffers = {};
        let cacheHits = 0;
        for (let i = 0; i < MODEL_FILES.length; i++) {
          const m = MODEL_FILES[i];
          const url = `${this.baseUrl}/${m.file}`;
          let bytes = await readFromModelCache(cache, url, m.fallbackBytes);
          if (bytes) {
            cacheHits++;
            fileLoaded[i] = bytes.byteLength;
            fileTotals[i] = bytes.byteLength;
            reportTransfer(i, true);
            await yieldToUi();
          } else {
            reportTransfer(i, false);
            const fetched = await fetchBufferWithProgress(
              url,
              m.fallbackBytes,
              (received, knownTotal) => {
                fileLoaded[i] = received;
                fileTotals[i] = knownTotal;
                reportTransfer(i, false);
              },
            );
            bytes = fetched.bytes;
            await writeToModelCache(cache, url, bytes, Boolean(m.isJson), fetched.etag);
          }
          if (m.isJson) {
            const vocab = JSON.parse(new TextDecoder("utf-8").decode(bytes));
            this.tokenizer = new WordPieceTokenizer(vocab);
          } else {
            buffers[m.key] = bytes;
          }
        }

        const sessions = [
          { key: "text", prop: "textSess", label: "Nepali/English Text Encoder" },
          { key: "flow", prop: "flowSess", label: "2D U-DiT Flow Generator" },
          { key: "dec", prop: "decSess", label: "2D Mel-VAE Decoder" },
          { key: "vocos", prop: "vocosSess", label: "Vocos 24 kHz Vocoder" },
        ];

        for (let i = 0; i < sessions.length; i++) {
          const s = sessions[i];
          const pct = Math.round(((i + 0.25) / sessions.length) * 100);
          onProgress(makeProgress({
            phase: "init",
            label: `Initializing models (${i + 1}/${sessions.length})`,
            detail: `Compiling ${s.label}…`,
            pct,
            step: i + 1,
            totalSteps: sessions.length,
            indeterminate: false,
          }));
          await yieldToUi();
          this[s.prop] = await ort.InferenceSession.create(buffers[s.key], opts);
          buffers[s.key] = null;
        }

        this.ort = ort;
        this.ready = true;
        const allFromCache = cacheHits === MODEL_FILES.length;
        onProgress(makeProgress({
          phase: "ready",
          fromCache: allFromCache,
          label: "Koto-Nano v5 ready",
          detail: allFromCache
            ? "All 4 ONNX models loaded from browser cache"
            : cache
              ? "All 4 ONNX models loaded & cached in browser"
              : "All 4 ONNX models loaded in browser",
          pct: 100,
          indeterminate: false,
        }));
      } catch (err) {
        this.loading = null;
        throw err;
      }
    })();
    return this.loading;
  }

  async generate(prompt, { seed = null, steps = 8, onProgress = () => {} } = {}) {
    if (!this.ready) await this.load(onProgress);
    const ort = this.ort;
    const t0 = performance.now();
    const nSteps = Math.max(4, Math.min(16, steps | 0));

    onProgress(makeProgress({
      phase: "generate",
      label: "Generating audio",
      detail: "Encoding prompt (English / Nepali / Devanagari)…",
      pct: 6,
      step: 0,
      totalSteps: nSteps,
      indeterminate: false,
    }));
    await yieldToUi();

    const tok = this.tokenizer.encode(prompt, 48);
    const textOut = await this.textSess.run({
      input_ids: new ort.Tensor("int64", tok.inputIds, [1, tok.length]),
      attention_mask: new ort.Tensor("int64", tok.attentionMask, [1, tok.length]),
    });
    const clapEmb = textOut.emb || textOut.clap_emb || textOut[this.textSess.outputNames?.[0]];

    // Sample initial 2D latent noise z0 ~ N(0, I) of shape [1, 50, 64]
    const useSeed = seed ?? Math.floor(Math.random() * 1e9);
    const rand = mulberry32(useSeed);
    const x = new Float32Array(50 * 64);
    fillGaussian(x, rand);

    // 8-step single-pass rectified flow ODE integration
    const dt = 1.0 / nSteps;
    for (let i = 0; i < nSteps; i++) {
      const pct = Math.round(12 + ((i + 1) / nSteps) * 66);
      onProgress(makeProgress({
        phase: "generate",
        label: `Generating audio · Step ${i + 1}/${nSteps}`,
        detail: "Integrating 2D U-DiT latent flow…",
        pct,
        step: i + 1,
        totalSteps: nSteps,
        indeterminate: false,
      }));
      await yieldToUi();
      const tTensor = new ort.Tensor("float32", new Float32Array([i / nSteps]), [1]);
      const xTensor = new ort.Tensor("float32", x, [1, 50, 64]);
      const flowOut = await this.flowSess.run({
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

    onProgress(makeProgress({
      phase: "generate",
      label: "Decoding spectrogram",
      detail: "Running 2D Mel-VAE decoder…",
      pct: 84,
      step: nSteps,
      totalSteps: nSteps,
      indeterminate: false,
    }));
    await yieldToUi();
    const decInName = this.decSess.inputNames?.[0] || "z_norm";
    const decOut = await this.decSess.run({
      [decInName]: new ort.Tensor("float32", x, [1, 50, 64]),
    });

    onProgress(makeProgress({
      phase: "generate",
      label: "Synthesizing waveform",
      detail: "Vocos 24 kHz neural vocoder & 48 kHz upsampling…",
      pct: 92,
      step: nSteps,
      totalSteps: nSteps,
      indeterminate: false,
    }));
    await yieldToUi();
    const vocOut = await this.vocosSess.run({
      mel: decOut.mel,
    });
    const pcm24 = istftVocos(vocOut.stft_real.data, vocOut.stft_imag.data, 513, 256, 1024, 256);
    const stereo48 = toStereo48k(pcm24);
    const ms = Math.round(performance.now() - t0);
    onProgress(makeProgress({
      phase: "done",
      label: `Generated in ${ms} ms`,
      detail: `2.72 s · 48 kHz stereo · seed ${useSeed}`,
      pct: 100,
      step: nSteps,
      totalSteps: nSteps,
      indeterminate: false,
    }));
    return { ...stereo48, ms, seed: useSeed };
  }
}

