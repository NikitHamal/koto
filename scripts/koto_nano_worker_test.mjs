// Unit tests for KotoNanoEngine client and koto-nano-worker.js protocol,
// zero-copy transfer list, crossOriginIsolated threading, Devanagari transliteration,
// URL resolution, steps forwarding, and error recovery.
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

// 2. Verify worker uses zero-copy transfer list, v4.3 4-model flow pipeline, and crossOriginIsolated numThreads
async function runWorkerScenario({ crossOriginIsolated, hardwareConcurrency = 8, steps = 6 }) {
  const posted = [];
  const importedScripts = [];
  const fetchedUrls = [];
  let capturedNumThreads = null;
  let capturedWasmPaths = null;
  let flowStepsRun = 0;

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
              return { clap_emb: new fakeOrt.Tensor("float32", new Float32Array(512), [1, 512]) };
            }
            if (feeds.x && feeds.t && feeds.clap_emb) {
              flowStepsRun += 1;
              return { v: new fakeOrt.Tensor("float32", new Float32Array(50 * 64).fill(0.1), [1, 50, 64]) };
            }
            if (feeds.z) {
              return { mel: new fakeOrt.Tensor("float32", new Float32Array(100 * 256), [1, 100, 256]) };
            }
            if (feeds.mel) {
              const nFrames = 256;
              const real = new Float32Array(513 * nFrames);
              const imag = new Float32Array(513 * nFrames);
              real[0] = 1.0;
              real[1] = 0.5;
              return { stft_real: { data: real }, stft_imag: { data: imag } };
            }
            throw new Error(`Unexpected ONNX feeds: ${Object.keys(feeds).join(",")}`);
          },
        };
      },
    },
  };

  const sandbox = {
    crossOriginIsolated,
    navigator: { hardwareConcurrency },
    performance: { now: () => 100 },
    TextDecoder,
    importScripts(url) {
      importedScripts.push(url);
      sandbox.ort = fakeOrt;
    },
    async fetch(url) {
      fetchedUrls.push(url);
      if (url.endsWith("/vocab.json")) {
        const jsonBytes = new TextEncoder().encode(
          JSON.stringify({ "[CLS]": 101, "[SEP]": 102, "[UNK]": 100, "[PAD]": 0, fire: 42, madalko: 43, tal: 44 }),
        );
        return {
          ok: true,
          headers: { get: () => String(jsonBytes.byteLength) },
          async arrayBuffer() {
            return jsonBytes.buffer.slice(jsonBytes.byteOffset, jsonBytes.byteOffset + jsonBytes.byteLength);
          },
        };
      }
      if (
        url.endsWith("/koto_nano_text.onnx") ||
        url.endsWith("/koto_nano_flow.onnx") ||
        url.endsWith("/koto_nano_mel_dec.onnx") ||
        url.endsWith("/koto_nano_vocos.onnx")
      ) {
        return {
          ok: true,
          headers: { get: () => "8" },
          async arrayBuffer() {
            return new ArrayBuffer(8);
          },
        };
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
  const loadProgressPhases = posted
    .filter((p) => p.msg.type === "progress" && p.msg.id === 1)
    .map((p) => {
      assert.equal(typeof p.msg.message, "object", "worker load progress should be a structured object");
      assert.equal(typeof p.msg.message.toString, "function"); // Object.prototype.toString only
      assert.equal(Object.hasOwn(p.msg.message, "toString"), false, "worker progress must be structured-cloneable (no own toString method)");
      return p.msg.message.phase;
    });
  assert.ok(loadProgressPhases.includes("download"), "load should emit download progress");
  assert.ok(loadProgressPhases.includes("init"), "load should emit init progress");
  assert.ok(loadProgressPhases.includes("ready"), "load should emit ready progress");

  await sandbox.onmessage({ data: { type: "generate", id: 2, prompt: "मादलको ताल", seed: 42, steps } });
  const genResult = posted.find((p) => p.msg.type === "result" && p.msg.id === 2);
  assert.ok(genResult, "generate should post result");
  assert.equal(genResult.msg.seed, 42);
  assert.equal(genResult.msg.sampleRate, 48000);
  assert.equal(genResult.msg.left.length, 130560);
  assert.equal(genResult.msg.right.length, 130560);
  assert.equal(flowStepsRun, steps, "worker must run requested number of flow steps");
  assert.equal(genResult.transfer?.length, 2, "generate must transfer [left.buffer, right.buffer]");
  assert.equal(genResult.transfer[0], genResult.msg.left.buffer);
  assert.equal(genResult.transfer[1], genResult.msg.right.buffer);
  const genProgressPhases = posted
    .filter((p) => p.msg.type === "progress" && p.msg.id === 2)
    .map((p) => p.msg.message.phase);
  assert.ok(genProgressPhases.includes("generate"), "generate should emit generate progress");
  assert.ok(genProgressPhases.includes("done"), "generate should emit done progress");

  return { importedScripts, fetchedUrls, capturedNumThreads, capturedWasmPaths, posted };
}

const nonIsolated = await runWorkerScenario({ crossOriginIsolated: false, hardwareConcurrency: 8, steps: 6 });
assert.equal(nonIsolated.capturedNumThreads, 1, "numThreads must be 1 when crossOriginIsolated is false");
assert.equal(nonIsolated.capturedWasmPaths, "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/");
assert.deepEqual(nonIsolated.importedScripts, ["https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"]);
assert.deepEqual(nonIsolated.fetchedUrls, [
  "https://example.com/koto/models/koto-nano/vocab.json",
  "https://example.com/koto/models/koto-nano/koto_nano_text.onnx",
  "https://example.com/koto/models/koto-nano/koto_nano_flow.onnx",
  "https://example.com/koto/models/koto-nano/koto_nano_mel_dec.onnx",
  "https://example.com/koto/models/koto-nano/koto_nano_vocos.onnx",
]);

const isolated = await runWorkerScenario({ crossOriginIsolated: true, hardwareConcurrency: 8, steps: 8 });
assert.equal(isolated.capturedNumThreads, 4, "numThreads should allow up to 4 threads when crossOriginIsolated is true");

// 3. Test KotoNanoEngine exports & client: URL resolution, steps forwarding, progress forwarding, error/messageerror recovery
const { KotoNanoEngine, devanagariToRoman, normalizePrompt, WordPieceTokenizer, toStereo48k } = await import(
  enginePath.href
);

assert.equal(devanagariToRoman("मादलको ताल"), "madalako tal");
assert.equal(normalizePrompt("  मादलको   ताल  "), "madalako tal");
assert.equal(typeof WordPieceTokenizer, "function");
const stereoTest = toStereo48k(new Float32Array([0, 0.5, 0, -0.5]));
assert.equal(stereoTest.sampleRate, 48000);
assert.equal(stereoTest.left.length, 8);
assert.equal(stereoTest.right.length, 8);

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
workers[1].onmessage({
  data: {
    type: "progress",
    id: loadId,
    message: { phase: "download", label: "Downloading models (1/5)", detail: "WordPiece Vocabulary · 0.5 / 42.1 MB", pct: 1 },
  },
});
workers[1].onmessage({ data: { type: "result", id: loadId, ready: true } });
await retryPromise;
assert.equal(engine.ready, true);
assert.equal(progress[0], "Loading vocabulary...");
assert.equal(progress[1].phase, "download");
assert.equal(progress[1].pct, 1);
assert.equal(String(progress[1]), "Downloading models (1/5) — WordPiece Vocabulary · 0.5 / 42.1 MB");

// Simulate messageerror during generate -> should reject, terminate, and reset ready
const genPromise = engine.generate("rain", { seed: 7, steps: 6 });
workers[1].onmessageerror();
await assert.rejects(genPromise, /deserialization/);
assert.equal(workers[1].terminated, true);
assert.equal(engine.ready, false);

// Subsequent generate should spawn a third fresh worker, auto-load, forward steps, and return audio
const genPromise2 = engine.generate("rain", { seed: 7, steps: 6 });
assert.equal(workers.length, 3);
const loadId2 = workers[2].messages[0].id;
workers[2].onmessage({ data: { type: "result", id: loadId2, ready: true } });
await new Promise((r) => setTimeout(r, 0));
assert.equal(workers[2].messages[1].type, "generate");
assert.equal(workers[2].messages[1].steps, 6);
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
