import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { KotoNanoEngine, parseBank } from "../web/runtime/koto-nano-engine.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const BANK_FILE = path.join(ROOT, "docs", "models", "koto-nano", "koto_nano_bank.bin");
const VOCAB_FILE = path.join(ROOT, "docs", "models", "koto-nano", "vocab.json");

const bankNodeBuf = fs.readFileSync(BANK_FILE);
const bankArrayBuf = bankNodeBuf.buffer.slice(
  bankNodeBuf.byteOffset,
  bankNodeBuf.byteOffset + bankNodeBuf.byteLength,
);
const vocabJson = fs.readFileSync(VOCAB_FILE, "utf8");
const baselineBank = parseBank(bankArrayBuf);

function makeEmbeddingForPrototype(protoIdx) {
  const { embDim, embs } = baselineBank;
  const out = new Float32Array(embDim);
  const base = protoIdx * embDim;
  for (let d = 0; d < embDim; d++) out[d] = embs[base + d];
  return out;
}

function createMockOrt(promptToProtoIdx) {
  const recordedMels = [];

  class Tensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }

  let sessionCount = 0;
  const ort = {
    env: { wasm: { numThreads: 1 } },
    Tensor,
    InferenceSession: {
      async create() {
        const idx = sessionCount++;
        if (idx === 0) {
          // Text encoder session: map token sequence deterministically to target embedding
          return {
            async run(feeds) {
              const ids = Array.from(feeds.input_ids.data, (x) => Number(x));
              const key = ids.join(",");
              const protoIdx = promptToProtoIdx.get(key) ?? 0;
              return { clap_emb: { data: makeEmbeddingForPrototype(protoIdx) } };
            },
          };
        }
        // Vocos session: capture exact Mel Float32Array and produce deterministic STFT frames
        return {
          async run(feeds) {
            const mel = new Float32Array(feeds.mel.data);
            recordedMels.push(mel);
            const nFreqs = 513;
            const nFrames = feeds.mel.dims[2];
            const real = new Float32Array(nFreqs * nFrames);
            const imag = new Float32Array(nFreqs * nFrames);
            for (let t = 0; t < nFrames; t++) {
              const v = mel[t % mel.length];
              real[t] = v * 0.01;
              real[nFrames + t] = v * 0.005;
              imag[nFrames + t] = -v * 0.002;
            }
            return { stft_real: { data: real }, stft_imag: { data: imag } };
          },
        };
      },
    },
  };

  return { ort, recordedMels };
}

function createMockFetch({ mode = "range", corruptPrototype = null } = {}) {
  const requests = [];
  let bankCallCount = 0;

  const mockFetch = async (url, init = {}) => {
    const headers = init.headers || {};
    const range = headers.Range || headers.range || null;

    if (url.endsWith("/vocab.json")) {
      requests.push({ url, range, status: 200, bytes: vocabJson.length });
      return {
        ok: true,
        status: 200,
        async json() {
          return JSON.parse(vocabJson);
        },
      };
    }

    if (url.endsWith(".onnx")) {
      const dummy = new ArrayBuffer(8);
      requests.push({ url, range, status: 200, bytes: 8 });
      return {
        ok: true,
        status: 200,
        async arrayBuffer() {
          return dummy;
        },
      };
    }

    if (url.endsWith("/koto_nano_bank.bin")) {
      bankCallCount++;
      if (mode === "http200-always" || (mode === "http200-on-index" && bankCallCount === 2)) {
        requests.push({ url, range, status: 200, bytes: bankArrayBuf.byteLength });
        return {
          ok: true,
          status: 200,
          async arrayBuffer() {
            return bankArrayBuf.slice(0);
          },
        };
      }

      if (corruptPrototype && bankCallCount >= 3) {
        if (corruptPrototype === "status200") {
          return {
            ok: true,
            status: 200,
            async arrayBuffer() {
              return bankArrayBuf.slice(0, 25600);
            },
          };
        }
        if (corruptPrototype === "shortBody") {
          return {
            ok: true,
            status: 206,
            async arrayBuffer() {
              return new ArrayBuffer(128);
            },
          };
        }
      }

      const m = /^bytes=(\d+)-(\d+)$/.exec(range || "");
      assert.ok(m, `Expected Range header on bank request, got: ${range}`);
      const start = Number(m[1]);
      const end = Number(m[2]);
      const slice = bankArrayBuf.slice(start, end + 1);
      requests.push({ url, range, status: 206, bytes: slice.byteLength });
      return {
        ok: true,
        status: 206,
        async arrayBuffer() {
          return slice;
        },
      };
    }

    throw new Error(`Unexpected fetch URL: ${url}`);
  };

  return { mockFetch, requests };
}

function makePromptMap(vocab, pairs) {
  // Build token-id keys matching WordPieceTokenizer.encode() for simple single-word prompts
  const map = new Map();
  for (const [word, protoIdx] of pairs) {
    const id = vocab[word];
    assert.notEqual(id, undefined, `Word '${word}' not in vocab.json`);
    map.set(`101,${id},102`, protoIdx);
  }
  return map;
}

const vocabObj = JSON.parse(vocabJson);

test("on-demand Range loading transfers 1,032,020 bytes in load() and 25,600 bytes per unseen prototype", async () => {
  const promptMap = makePromptMap(vocabObj, [
    ["rain", 42],
    ["bell", 317],
  ]);
  const { ort } = createMockOrt(promptMap);
  const { mockFetch, requests } = createMockFetch({ mode: "range" });

  const prevWindow = globalThis.window;
  const prevFetch = globalThis.fetch;
  globalThis.window = { ort };
  globalThis.fetch = mockFetch;

  try {
    const engine = new KotoNanoEngine("http://studio.local/models/koto-nano");
    await engine.load();

    const loadBankReqs = requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin"));
    assert.equal(loadBankReqs.length, 2);
    assert.equal(loadBankReqs[0].range, "bytes=0-19");
    assert.equal(loadBankReqs[0].bytes, 20);
    assert.equal(loadBankReqs[1].range, "bytes=20-1032019");
    assert.equal(loadBankReqs[1].bytes, 1_032_000);
    assert.equal(loadBankReqs[0].bytes + loadBankReqs[1].bytes, 1_032_020);
    assert.equal(engine.bank.melQ, null);

    // First generation fetches one 25,600-byte prototype
    await engine.generate("rain", { seed: 12345 });
    const afterFirstGen = requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin"));
    assert.equal(afterFirstGen.length, 3);
    assert.equal(afterFirstGen[2].bytes, 25_600);
    const totalFirstGenBytes = afterFirstGen.reduce((acc, r) => acc + r.bytes, 0);
    assert.equal(totalFirstGenBytes, 1_057_620);

    // Repeat generation with same prompt and seed hits in-memory cache (0 new requests)
    await engine.generate("rain", { seed: 12345 });
    const afterRepeat = requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin"));
    assert.equal(afterRepeat.length, 3);

    // Different prompt selects a different prototype -> 1 new 25,600-byte request
    await engine.generate("bell", { seed: 99 });
    const afterSecondPrompt = requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin"));
    assert.equal(afterSecondPrompt.length, 4);
    assert.equal(afterSecondPrompt[3].bytes, 25_600);
    assert.notEqual(afterSecondPrompt[3].range, afterFirstGen[2].range);

    // Repeating second prompt hits cache
    await engine.generate("bell", { seed: 99 });
    assert.equal(requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin")).length, 4);
  } finally {
    globalThis.window = prevWindow;
    globalThis.fetch = prevFetch;
  }
});

test("HTTP 200 fallback on header request parses full bank and requires zero prototype fetches", async () => {
  const promptMap = makePromptMap(vocabObj, [["rain", 42]]);
  const { ort } = createMockOrt(promptMap);
  const { mockFetch, requests } = createMockFetch({ mode: "http200-always" });

  const prevWindow = globalThis.window;
  const prevFetch = globalThis.fetch;
  globalThis.window = { ort };
  globalThis.fetch = mockFetch;

  try {
    const engine = new KotoNanoEngine("http://studio.local/models/koto-nano");
    await engine.load();

    const bankReqs = requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin"));
    assert.equal(bankReqs.length, 1);
    assert.equal(bankReqs[0].status, 200);
    assert.equal(bankReqs[0].bytes, 26_632_020);
    assert.ok(engine.bank.melQ instanceof Uint8Array);

    await engine.generate("rain", { seed: 7 });
    assert.equal(requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin")).length, 1);
  } finally {
    globalThis.window = prevWindow;
    globalThis.fetch = prevFetch;
  }
});

test("HTTP 200 fallback on index request parses full bank and requires zero prototype fetches", async () => {
  const promptMap = makePromptMap(vocabObj, [["bell", 317]]);
  const { ort } = createMockOrt(promptMap);
  const { mockFetch, requests } = createMockFetch({ mode: "http200-on-index" });

  const prevWindow = globalThis.window;
  const prevFetch = globalThis.fetch;
  globalThis.window = { ort };
  globalThis.fetch = mockFetch;

  try {
    const engine = new KotoNanoEngine("http://studio.local/models/koto-nano");
    await engine.load();

    const bankReqs = requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin"));
    assert.equal(bankReqs.length, 2);
    assert.equal(bankReqs[0].status, 206);
    assert.equal(bankReqs[1].status, 200);
    assert.ok(engine.bank.melQ instanceof Uint8Array);

    await engine.generate("bell", { seed: 11 });
    assert.equal(requests.filter((r) => r.url.endsWith("/koto_nano_bank.bin")).length, 2);
  } finally {
    globalThis.window = prevWindow;
    globalThis.fetch = prevFetch;
  }
});

test("bit-exact equivalence between Range loader and full-bank loader for index, Mel, and PCM", async () => {
  const promptMap = makePromptMap(vocabObj, [
    ["rain", 42],
    ["bell", 317],
    ["wind", 999],
  ]);

  const prevWindow = globalThis.window;
  const prevFetch = globalThis.fetch;

  try {
    // Run Range-based engine
    const rangeOrt = createMockOrt(promptMap);
    const rangeFetch = createMockFetch({ mode: "range" });
    globalThis.window = { ort: rangeOrt.ort };
    globalThis.fetch = rangeFetch.mockFetch;

    const rangeEngine = new KotoNanoEngine("http://studio.local/models/koto-nano");
    await rangeEngine.load();
    const rangeOut1 = await rangeEngine.generate("rain", { seed: 4242 });
    const rangeOut2 = await rangeEngine.generate("bell", { seed: 1337 });
    const rangeOut3 = await rangeEngine.generate("wind", { seed: 9001 });

    // Run full-bank HTTP 200 engine (baseline parseBank path)
    const fullOrt = createMockOrt(promptMap);
    const fullFetch = createMockFetch({ mode: "http200-always" });
    globalThis.window = { ort: fullOrt.ort };
    globalThis.fetch = fullFetch.mockFetch;

    const fullEngine = new KotoNanoEngine("http://studio.local/models/koto-nano");
    await fullEngine.load();
    const fullOut1 = await fullEngine.generate("rain", { seed: 4242 });
    const fullOut2 = await fullEngine.generate("bell", { seed: 1337 });
    const fullOut3 = await fullEngine.generate("wind", { seed: 9001 });

    // Compare index arrays bit-for-bit
    assert.deepEqual(
      new Uint32Array(rangeEngine.bank.embs.buffer, rangeEngine.bank.embs.byteOffset, rangeEngine.bank.embs.length),
      new Uint32Array(fullEngine.bank.embs.buffer, fullEngine.bank.embs.byteOffset, fullEngine.bank.embs.length),
    );
    assert.deepEqual(
      new Uint32Array(rangeEngine.bank.melMin.buffer, rangeEngine.bank.melMin.byteOffset, rangeEngine.bank.melMin.length),
      new Uint32Array(fullEngine.bank.melMin.buffer, fullEngine.bank.melMin.byteOffset, fullEngine.bank.melMin.length),
    );
    assert.deepEqual(
      new Uint32Array(rangeEngine.bank.melScale.buffer, rangeEngine.bank.melScale.byteOffset, rangeEngine.bank.melScale.length),
      new Uint32Array(fullEngine.bank.melScale.buffer, fullEngine.bank.melScale.byteOffset, fullEngine.bank.melScale.length),
    );

    // Compare dequantized Mel tensors bit-for-bit
    assert.equal(rangeOrt.recordedMels.length, 3);
    assert.equal(fullOrt.recordedMels.length, 3);
    for (let i = 0; i < 3; i++) {
      assert.deepEqual(
        new Uint32Array(rangeOrt.recordedMels[i].buffer),
        new Uint32Array(fullOrt.recordedMels[i].buffer),
      );
    }

    // Compare PCM waveforms bit-for-bit
    for (const [a, b] of [
      [rangeOut1, fullOut1],
      [rangeOut2, fullOut2],
      [rangeOut3, fullOut3],
    ]) {
      assert.deepEqual(new Uint32Array(a.left.buffer), new Uint32Array(b.left.buffer));
      assert.deepEqual(new Uint32Array(a.right.buffer), new Uint32Array(b.right.buffer));
    }
  } finally {
    globalThis.window = prevWindow;
    globalThis.fetch = prevFetch;
  }
});

test("prototype Range fetch rejects non-206 status and unexpected byte length", async () => {
  const promptMap = makePromptMap(vocabObj, [["rain", 42]]);
  const prevWindow = globalThis.window;
  const prevFetch = globalThis.fetch;

  try {
    for (const corruptPrototype of ["status200", "shortBody"]) {
      const { ort } = createMockOrt(promptMap);
      const { mockFetch } = createMockFetch({ mode: "range", corruptPrototype });
      globalThis.window = { ort };
      globalThis.fetch = mockFetch;

      const engine = new KotoNanoEngine("http://studio.local/models/koto-nano");
      await engine.load();
      await assert.rejects(() => engine.generate("rain", { seed: 1 }));
    }
  } finally {
    globalThis.window = prevWindow;
    globalThis.fetch = prevFetch;
  }
});
