// Regression test and microbenchmark for lazy spectrogram rendering and precomputed FFT/LUT tables.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { performance } from "node:perf_hooks";

const webAppSrc = await readFile(new URL("../web/app.js", import.meta.url), "utf8");
const docsAppSrc = await readFile(new URL("../docs/app.js", import.meta.url), "utf8");
assert.equal(webAppSrc, docsAppSrc, "docs/app.js must be identical to web/app.js");

function makeAudio(length) {
  const left = new Float32Array(length);
  const right = new Float32Array(length);
  let s = 1337;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < length; i++) {
    const t = i / 48000;
    const freq = 110 + 3800 * (i / Math.max(1, length));
    const env = Math.sin((Math.PI * i) / Math.max(1, length));
    const tone = 0.55 * env * Math.sin(2 * Math.PI * freq * t);
    const sub = 0.25 * Math.sin(2 * Math.PI * 82.4 * t);
    const noise = 0.08 * rand();
    left[i] = tone + sub + noise;
    right[i] = tone * 0.9 - sub * 0.5 + noise * 0.7;
  }
  return { left, right };
}

function makeCanvas(width, height, hidden = false) {
  const ctx = {
    fillStyle: "",
    fillRectCalls: 0,
    lastFillStyle: null,
    putImageDataCalls: 0,
    lastImageData: null,
    fillRect() {
      this.fillRectCalls++;
      this.lastFillStyle = this.fillStyle;
    },
    createImageData(w, h) {
      return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
    },
    putImageData(img) {
      this.putImageDataCalls++;
      this.lastImageData = img;
    },
  };
  return {
    width,
    height,
    hidden,
    getContext(kind) {
      assert.equal(kind, "2d");
      return ctx;
    },
    _ctx: ctx,
  };
}

function makeElement(overrides = {}) {
  const attrs = new Map();
  return {
    hidden: false,
    disabled: false,
    value: "",
    textContent: "",
    innerHTML: "",
    className: "",
    style: {},
    classList: { add() {}, remove() {} },
    setAttribute(k, v) {
      attrs.set(k, v);
    },
    getAttribute(k) {
      return attrs.get(k);
    },
    removeAttribute(k) {
      attrs.delete(k);
    },
    addEventListener() {},
    ...overrides,
  };
}

// Baseline implementation from web/app.js prior to precomputation.
function baselineFft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1;
    for (; j & b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len,
      wr = Math.cos(a),
      wi = Math.sin(a);
    for (let i = 0; i < n; i += len)
      for (let k = 0, cr = 1, ci = 0; k < len / 2; k++) {
        const ur = re[i + k],
          ui = im[i + k],
          vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci,
          vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr;
        im[i + k + len / 2] = ui - vi;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
  }
}

function baselineDrawSpec(canvas, out) {
  const g = canvas.getContext("2d"),
    W = canvas.width,
    H = canvas.height,
    N = 1024;
  g.fillStyle = "#10130e";
  g.fillRect(0, 0, W, H);
  if (!out) return null;
  const win = new Float32Array(N).map(
    (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)),
  );
  const img = g.createImageData(W, H),
    re = new Float32Array(N),
    im = new Float32Array(N);
  for (let x = 0; x < W; x++) {
    const start = Math.floor((x * Math.max(0, out.left.length - N)) / (W - 1));
    for (let i = 0; i < N; i++) {
      re[i] =
        0.5 *
        ((out.left[start + i] || 0) + (out.right[start + i] || 0)) *
        win[i];
      im[i] = 0;
    }
    baselineFft(re, im);
    for (let y = 0; y < H; y++) {
      const f = Math.pow(y / H, 2.2),
        bin = Math.min(N / 2 - 1, Math.floor((f * N) / 2));
      const db = 20 * Math.log10(Math.hypot(re[bin], im[bin]) / N + 1e-9),
        u = Math.min(1, Math.max(0, (db + 100) / 70));
      const o = ((H - 1 - y) * W + x) * 4;
      img.data[o] = 255 * Math.min(1, u * 1.6);
      img.data[o + 1] = 208 * Math.pow(u, 1.5);
      img.data[o + 2] = 40 * u;
      img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  return img;
}

function loadAppHarness(audioSamples) {
  const waveCanvas = makeCanvas(1600, 440, false);
  const specCanvas = makeCanvas(1200, 420, true);
  const elements = new Map([
    ["wave", waveCanvas],
    ["spec", specCanvas],
    ["graph", makeElement({ value: "{}" })],
    ["scene", makeElement({ value: "{}" })],
  ]);
  const getEl = (id) => {
    if (!elements.has(id)) elements.set(id, makeElement());
    return elements.get(id);
  };

  // Strip ES module imports and automatic boot() invocation to test the actual app.js logic in Node.
  const instrumented =
    webAppSrc
      .replace(/^import\s.+?;\s*$/gm, "")
      .replace(/boot\(\)\.catch\([\s\S]*?\);\s*$/, "") +
    `\nreturn {
      drawSpec,
      updateSpec,
      view,
      doRender,
      runNeuralPrompt,
      getSpecDirty: () => specDirty,
      setOut: (v) => { out = v; },
      getOut: () => out,
      getUniqueBinCount: () => specUniqueBins.length,
    };\n`;

  const factory = new Function(
    "document",
    "init",
    "render",
    "version",
    "KotoAudio",
    "wavBlob",
    "compileScene",
    "planPrompt",
    "KotoNanoEngine",
    instrumented,
  );
  const exports = factory(
    {
      body: { dataset: { static: "true" } },
      getElementById: getEl,
      querySelectorAll: () => [],
      createElement: () => makeElement({ click() {} }),
    },
    async () => {},
    () => ({
      left: audioSamples.left,
      right: audioSamples.right,
      analysis_json: JSON.stringify({
        integrated_lufs: -16.0,
        true_peak_dbtp: -1.0,
        lra: 5.0,
      }),
      hash_hex: "deadbeef",
      free() {},
    }),
    () => "test",
    class {
      init = async () => {};
      load() {}
      play = async () => {};
      stop() {}
      setLoop() {}
    },
    () => new Blob(),
    (s) => s,
    () => ({}),
    class {
      ready = true;
      async generate() {
        return {
          left: audioSamples.left,
          right: audioSamples.right,
          ms: 12,
          seed: 42,
        };
      }
    },
  );
  return { ...exports, specCanvas, waveCanvas, getEl };
}

function maxChannelDiff(a, b) {
  assert.equal(a.length, b.length);
  let maxDiff = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxDiff) maxDiff = d;
  }
  return maxDiff;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

const audio = makeAudio(130560);
const harness = loadAppHarness(audio);

// 1. Precomputed default height=420 has 319 unique bins.
assert.equal(harness.getUniqueBinCount(), 319, "Expected 319 unique bins for height 420");

// 2. Opening Spectrogram tab before generating audio fills #10130e cleanly without error.
assert.equal(harness.getOut(), null);
harness.view(true);
assert.equal(harness.specCanvas.hidden, false);
assert.equal(harness.specCanvas._ctx.fillRectCalls, 1);
assert.equal(harness.specCanvas._ctx.lastFillStyle, "#10130e");
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 0);
assert.equal(harness.getSpecDirty(), false);

// Switch back to default Waveform view.
harness.view(false);
assert.equal(harness.specCanvas.hidden, true);

// 3. Lazy deferral on doRender() when #spec is hidden.
assert.equal(harness.doRender(), true);
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 0, "Hidden spectrogram must not render during doRender()");
assert.equal(harness.getSpecDirty(), true, "specDirty must be true after hidden doRender()");

// 4. Switching to Spectrogram tab renders once and clears specDirty.
harness.view(true);
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 1, "Opening Spectrogram tab must render dirty spectrogram");
assert.equal(harness.getSpecDirty(), false, "specDirty must be cleared after tab switch render");

// 5. Repeated tab switches without new audio must not re-render.
harness.view(false);
harness.view(true);
harness.view(false);
harness.view(true);
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 1, "Repeated tab switches must not recompute unchanged spectrogram");
assert.equal(harness.getSpecDirty(), false);

// 6. Rendering while Spectrogram tab is already visible runs drawSpec() immediately.
assert.equal(harness.doRender(), true);
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 2, "Visible spectrogram must update immediately on doRender()");
assert.equal(harness.getSpecDirty(), false);

// 7. Lazy deferral on runNeuralPrompt() when #spec is hidden.
harness.view(false);
await harness.runNeuralPrompt("rain on tin roof", false);
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 2, "Hidden spectrogram must not render during runNeuralPrompt()");
assert.equal(harness.getSpecDirty(), true, "specDirty must be true after hidden runNeuralPrompt()");
harness.view(true);
assert.equal(harness.specCanvas._ctx.putImageDataCalls, 3, "Switching to Spectrogram tab after neural prompt must render once");
assert.equal(harness.getSpecDirty(), false);

// 8. Pixel accuracy check on 130,560 stereo samples (1200x420 = 504,000 pixels).
const baselineCanvas = makeCanvas(1200, 420, false);
const baselineImg = baselineDrawSpec(baselineCanvas, audio);
const optImg = harness.specCanvas._ctx.lastImageData;
const diffMain = maxChannelDiff(baselineImg.data, optImg.data);
assert.ok(diffMain <= 1, `Expected max channel diff <= 1 on 1200x420, got ${diffMain}`);

// 9. Edge case: short audio (< 1024 samples) preserves zero-padding.
const shortAudio = makeAudio(300);
const shortBaseCanvas = makeCanvas(1200, 420, false);
const shortBaseImg = baselineDrawSpec(shortBaseCanvas, shortAudio);
harness.setOut(shortAudio);
harness.drawSpec();
const diffShort = maxChannelDiff(shortBaseImg.data, harness.specCanvas._ctx.lastImageData.data);
assert.ok(diffShort <= 1, `Expected max channel diff <= 1 on short audio, got ${diffShort}`);

// 10. Edge case: non-420 canvas height rebuilds row-to-bin cache accurately.
harness.specCanvas.height = 210;
const altBaseCanvas = makeCanvas(1200, 210, false);
const altBaseImg = baselineDrawSpec(altBaseCanvas, audio);
harness.setOut(audio);
harness.drawSpec();
const diffAltH = maxChannelDiff(altBaseImg.data, harness.specCanvas._ctx.lastImageData.data);
assert.ok(diffAltH <= 1, `Expected max channel diff <= 1 on height 210, got ${diffAltH}`);

// Restore default height for benchmark.
harness.specCanvas.height = 420;
harness.setOut(audio);

// 11. Benchmark baseline vs optimized on 130,560 stereo samples.
const warmupRuns = 2;
const benchRuns = 7;

for (let i = 0; i < warmupRuns; i++) {
  baselineDrawSpec(baselineCanvas, audio);
  harness.drawSpec();
}

const baseTimes = [];
for (let i = 0; i < benchRuns; i++) {
  const t0 = performance.now();
  baselineDrawSpec(baselineCanvas, audio);
  baseTimes.push(performance.now() - t0);
}

const optTimes = [];
for (let i = 0; i < benchRuns; i++) {
  const t0 = performance.now();
  harness.drawSpec();
  optTimes.push(performance.now() - t0);
}

const baseMedian = median(baseTimes);
const optMedian = median(optTimes);
const speedup = baseMedian / optMedian;

console.log(
  `spectrogram_bench_test: PASS | maxDiff(420)=${diffMain}, maxDiff(short)=${diffShort}, maxDiff(210)=${diffAltH}`,
);
console.log(
  `benchmark (130,560 stereo samples, 1200x420): baseline=${baseMedian.toFixed(2)} ms, optimized=${optMedian.toFixed(2)} ms, speedup=${speedup.toFixed(2)}x`,
);
assert.ok(optMedian < baseMedian, `Expected optimized (${optMedian}ms) < baseline (${baseMedian}ms)`);
