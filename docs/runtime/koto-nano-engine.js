// Koto-Nano v4: 100% client-side True Generative Neural Text-to-Audio engine (ONNX Runtime Web + Vocos24k)
// Runs ONNX inference, 2D U-DiT flow synthesis, Mel-VAE decoding, Vocos ISTFT, and 24k->48k upsampling
// inside a dedicated Web Worker to keep the UI main thread responsive.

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
    return {
      inputIds: BigInt64Array.from(ids.map((x) => BigInt(x))),
      attentionMask: BigInt64Array.from(mask.map((x) => BigInt(x))),
      length: ids.length,
    };
  }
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

function resolveBaseUrl(baseUrl) {
  const base =
    typeof window !== "undefined" && window.location
      ? window.location.href
      : typeof self !== "undefined" && self.location
        ? self.location.href
        : undefined;
  const resolved = base ? new URL(baseUrl, base).href : baseUrl;
  return resolved.replace(/\/$/, "");
}

function makeProgress(fields) {
  return {
    ...fields,
    toString() {
      return fields.detail ? `${fields.label} — ${fields.detail}` : fields.label;
    },
  };
}

export class KotoNanoEngine {
  constructor(baseUrl = "./models/koto-nano") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.ready = false;
    this.loading = null;
    this._worker = null;
    this._pending = new Map();
    this._nextId = 1;
    this._loadProgressListeners = new Set();
  }

  _ensureWorker() {
    if (this._worker) return this._worker;
    const worker = new Worker(new URL("./koto-nano-worker.js", import.meta.url));
    worker.onmessage = (event) => {
      const msg = event.data || {};
      const req = this._pending.get(msg.id);
      if (!req) return;
      if (msg.type === "progress") {
        const progress =
          msg.message && typeof msg.message === "object"
            ? makeProgress(msg.message)
            : msg.message;
        req.onProgress(progress);
      } else if (msg.type === "result") {
        this._pending.delete(msg.id);
        req.resolve(msg);
      } else if (msg.type === "error") {
        this._pending.delete(msg.id);
        req.reject(new Error(msg.message || "Koto-Nano worker error"));
      }
    };
    worker.onerror = (event) => {
      const message = event?.message || "Koto-Nano worker error";
      this._failWorker(new Error(message));
    };
    worker.onmessageerror = () => {
      this._failWorker(new Error("Koto-Nano worker message deserialization error"));
    };
    this._worker = worker;
    return worker;
  }

  _failWorker(err) {
    const pending = Array.from(this._pending.values());
    this._pending.clear();
    this._loadProgressListeners.clear();
    if (this._worker) {
      this._worker.terminate();
      this._worker = null;
    }
    this.ready = false;
    this.loading = null;
    for (const req of pending) {
      req.reject(err);
    }
  }

  _resetWorker() {
    if (this._worker) {
      this._worker.terminate();
      this._worker = null;
    }
    this.ready = false;
    this.loading = null;
  }

  _request(payload, onProgress) {
    const worker = this._ensureWorker();
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, {
        resolve,
        reject,
        onProgress: typeof onProgress === "function" ? onProgress : () => {},
      });
      worker.postMessage({ ...payload, id });
    });
  }

  async load(onProgress = () => {}) {
    if (this.ready) return;
    if (this.loading) {
      if (typeof onProgress === "function") {
        this._loadProgressListeners.add(onProgress);
      }
      return this.loading;
    }
    this._loadProgressListeners = new Set(
      typeof onProgress === "function" ? [onProgress] : [],
    );
    const broadcastProgress = (message) => {
      for (const cb of this._loadProgressListeners) cb(message);
    };
    const absoluteBaseUrl = resolveBaseUrl(this.baseUrl);
    this.loading = (async () => {
      try {
        await this._request(
          { type: "load", baseUrl: absoluteBaseUrl },
          broadcastProgress,
        );
        this.ready = true;
      } catch (err) {
        this._resetWorker();
        throw err;
      } finally {
        this._loadProgressListeners.clear();
      }
    })();
    return this.loading;
  }

  async generate(prompt, { seed = null, steps = 8, onProgress = () => {} } = {}) {
    if (!this.ready) await this.load(onProgress);
    const res = await this._request(
      { type: "generate", prompt, seed, steps },
      onProgress,
    );
    return {
      left: res.left,
      right: res.right,
      sampleRate: res.sampleRate,
      ms: res.ms,
      seed: res.seed,
    };
  }
}

