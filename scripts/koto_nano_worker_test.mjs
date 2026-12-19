// Unit tests for KotoNanoEngine client and koto-nano-worker.js protocol,
// zero-copy transfer list, crossOriginIsolated threading, URL resolution, and error recovery.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";

const enginePath = new URL("../web/runtime/koto-nano-engine.js", import.meta.url);
const workerPath = new URL("../web/runtime/koto-nano-worker.js", import.meta.url);
const docsEnginePath = new URL("../docs/runtime/koto-nano-engine.js", import.meta.url);
const docsWorkerPath = new URL("../docs/runtime/koto-nano-worker.js", import.meta.url);

// 1. Verify byte-for-byte parity between web/runtime and docs/runtime
const [webEngineBuf, docsEngineBuf, webWorkerBuf, docsWorkerBuf] = await Promise.all([
  readFile(enginePath),
  readFile(docsEnginePath),
  readFile(workerPath),
  readFile(docsWorkerPath),
]);
assert.equal(Buffer.compare(webEngineBuf, docsEngineBuf), 0, "koto-nano-engine.js must match between web/ and docs/");
assert.equal(Buffer.compare(webWorkerBuf, docsWorkerBuf), 0, "koto-nano-worker.js must match between web/ and docs/");

// 2. Verify worker uses zero-copy transfer list and crossOriginIsolated numThreads
async function runWorkerScenario({ crossOriginIsolated, hardwareConcurrency = 8 }) {
  const posted = [];
  const importedScripts = [];
  let capturedNumThreads = null;
  let capturedWasmPaths = null;

  // Build a minimal valid KNB1 bank: nBank=1, embDim=2, nMels=2, nFrames=2
  const nBank = 1, embDim = 2, nMels = 2, nFrames = 2;
  const bankBytes = 20 + nBank * embDim * 2 + nBank * 4 + nBank * 4 + nBank * nMels * nFrames;
  const bankBuf = new ArrayBuffer(bankBytes);
  const dv = new DataView(bankBuf);
  dv.setUint8(0, "K".charCodeAt(0));
  dv.setUint8(1, "N".charCodeAt(0));
  dv.setUint8(2, "B".charCodeAt(0));
  dv.setUint8(3, "1".charCodeAt(0));
  dv.setUint32(4, nBank, true);
  dv.setUint32(8, embDim, true);
  dv.setUint32(12, nMels, true);
  dv.setUint32(16, nFrames, true);
  let off = 20;
  // float16 1.0 = 0x3c00
  dv.setUint16(off, 0x3c00, true);
  dv.setUint16(off + 2, 0x3c00, true);
  off += 4;
  dv.setFloat32(off, 0.0, true);
  off += 4;
  dv.setFloat32(off, 0.01, true);
  off += 4;
  new Uint8Array(bankBuf, off, 4).set([10, 20, 30, 40]);

  const fakeOrt = {
    env: { wasm: { numThreads: 0, wasmPaths: "" } },
    Tensor: class {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
    },
    InferenceSession: {
      async create() {
        capturedNumThreads = fakeOrt.env.wasm.numThreads;
        capturedWasmPaths = fakeOrt.env.wasm.wasmPaths;
        return {
          async run(feeds) {
            if (feeds.input_ids) {
              return { clap_emb: { data: Float32Array.of(1.0, 0.5) } };
            }
            const real = new Float32Array(513 * nFrames);
            const imag = new Float32Array(513 * nFrames);
            real[0] = 1.0;
            real[1] = 0.5;
            return { stft_real: { data: real }, stft_imag: { data: imag } };
          },
        };
      },
    },
  };

  const sandbox = {
    crossOriginIsolated,
    navigator: { hardwareConcurrency },
    performance: { now: () => 100 },
    importScripts(url) {
      importedScripts.push(url);
      sandbox.ort = fakeOrt;
    },
    async fetch(url) {
      if (url.endsWith("/vocab.json")) {
        return { ok: true, async json() { return { "[CLS]": 101, "[SEP]": 102, "[UNK]": 100, "[PAD]": 0, fire: 42 }; } };
      }
      if (url.endsWith(".onnx")) {
        return { ok: true, async arrayBuffer() { return new ArrayBuffer(8); } };
      }
      if (url.endsWith("/koto_nano_bank.bin")) {
        return { ok: true, async arrayBuffer() { return bankBuf.slice(0); } };
      }
      return { ok: false, status: 404 };
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
    },
  };
  sandbox.self = sandbox;

  runInNewContext(webWorkerBuf.toString("utf8"), sandbox);
  assert.equal(typeof sandbox.onmessage, "function", "worker must register self.onmessage");

  await sandbox.onmessage({ data: { type: "load", id: 1, baseUrl: "https://example.com/koto/models/koto-nano" } });
  const loadResult = posted.find((p) => p.msg.type === "result" && p.msg.id === 1);
  assert.ok(loadResult?.msg.ready, "load should post ready result");

  await sandbox.onmessage({ data: { type: "generate", id: 2, prompt: "fire", seed: 42 } });
  const genResult = posted.find((p) => p.msg.type === "result" && p.msg.id === 2);
  assert.ok(genResult, "generate should post result");
  assert.equal(genResult.msg.seed, 42);
  assert.equal(genResult.msg.sampleRate, 48000);
  assert.equal(genResult.transfer?.length, 2, "generate must transfer [left.buffer, right.buffer]");
  assert.equal(genResult.transfer[0], genResult.msg.left.buffer);
  assert.equal(genResult.transfer[1], genResult.msg.right.buffer);

  return { importedScripts, capturedNumThreads, capturedWasmPaths, posted };
}

const nonIsolated = await runWorkerScenario({ crossOriginIsolated: false, hardwareConcurrency: 8 });
assert.equal(nonIsolated.capturedNumThreads, 1, "numThreads must be 1 when crossOriginIsolated is false");
assert.equal(nonIsolated.capturedWasmPaths, "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/");
assert.deepEqual(nonIsolated.importedScripts, ["https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"]);

const isolated = await runWorkerScenario({ crossOriginIsolated: true, hardwareConcurrency: 8 });
assert.equal(isolated.capturedNumThreads, 4, "numThreads should allow up to 4 threads when crossOriginIsolated is true");

// 3. Test KotoNanoEngine client: URL resolution, progress forwarding, error/messageerror recovery
const { KotoNanoEngine } = await import(enginePath.href);

const workers = [];
class FakeWorker {
  constructor(url) {
    this.url = String(url);
    this.messages = [];
    this.terminated = false;
    workers.push(this);
  }
  postMessage(msg) {
    this.messages.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
}

globalThis.window = { location: { href: "https://nikithamal.github.io/koto/" } };
globalThis.Worker = FakeWorker;

const engine = new KotoNanoEngine("./models/koto-nano");
const progress = [];
const loadPromise = engine.load((m) => progress.push(m));
assert.equal(workers.length, 1);
assert.equal(workers[0].messages[0].type, "load");
assert.equal(workers[0].messages[0].baseUrl, "https://nikithamal.github.io/koto/models/koto-nano");

// Simulate worker crash via onerror -> should reject, terminate, and allow fresh worker on retry
workers[0].onerror({ message: "Simulated worker crash" });
await assert.rejects(loadPromise, /Simulated worker crash/);
assert.equal(workers[0].terminated, true);
assert.equal(engine.ready, false);

// Retry load -> should spawn a second fresh worker and succeed
const retryPromise = engine.load((m) => progress.push(m));
assert.equal(workers.length, 2);
const loadId = workers[1].messages[0].id;
workers[1].onmessage({ data: { type: "progress", id: loadId, message: "Loading vocabulary..." } });
workers[1].onmessage({ data: { type: "result", id: loadId, ready: true } });
await retryPromise;
assert.equal(engine.ready, true);
assert.deepEqual(progress, ["Loading vocabulary..."]);

// Simulate messageerror during generate -> should reject, terminate, and reset ready
const genPromise = engine.generate("rain", { seed: 7 });
workers[1].onmessageerror();
await assert.rejects(genPromise, /deserialization/);
assert.equal(workers[1].terminated, true);
assert.equal(engine.ready, false);

// Subsequent generate should spawn a third fresh worker, auto-load, and return audio
const genPromise2 = engine.generate("rain", { seed: 7 });
assert.equal(workers.length, 3);
const loadId2 = workers[2].messages[0].id;
workers[2].onmessage({ data: { type: "result", id: loadId2, ready: true } });
await new Promise((r) => setTimeout(r, 0));
assert.equal(workers[2].messages[1].type, "generate");
const genId2 = workers[2].messages[1].id;
const left = new Float32Array(4);
const right = new Float32Array(4);
workers[2].onmessage({
  data: { type: "result", id: genId2, left, right, sampleRate: 48000, ms: 123, seed: 7 },
});
const out = await genPromise2;
assert.equal(out.seed, 7);
assert.equal(out.sampleRate, 48000);
assert.equal(out.ms, 123);
assert.equal(out.left, left);
assert.equal(out.right, right);

console.log("koto_nano_worker_test.mjs: all assertions passed");
