// Koto-Nano: 100% client-side Neural Text-to-Audio engine (ONNX Runtime Web + Vocos24k)
// Runs ONNX inference, bank decoding, and Vocos ISTFT inside a dedicated Web Worker.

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
        req.onProgress(msg.message);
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

  async generate(prompt, { seed = null, onProgress = () => {} } = {}) {
    if (!this.ready) await this.load(onProgress);
    const res = await this._request(
      { type: "generate", prompt, seed },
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
