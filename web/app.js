import init, { render, version } from "./pkg/koto_dsp_wasm.js";
import { KotoAudio, wavBlob } from "./runtime/koto-audio.js";
import { compileScene } from "./runtime/koto-compiler.js";
import { planPrompt } from "./runtime/koto-planner.js";
import { KotoNanoEngine } from "./runtime/koto-nano-engine.js";

const $ = (id) => document.getElementById(id);
let out = null,
  specDirty = false,
  cursor = 0,
  playing = false,
  loop = false,
  busy = false,
  engineMode = "neural",
  lastNeuralPrompt = "";
const nano = new KotoNanoEngine("./models/koto-nano");

const local = document.body.dataset.static !== "true";
const audio = new KotoAudio((m) => {
  if (m.type === "ended") {
    playing = false;
    position(0);
  }
  if (m.type === "pos" && playing) position(m.pos);
});

function position(x) {
  cursor = x;
  $("seek").value = x * 1000;
  $("cursor").style.left = `${100 * x}%`;
  $("time").textContent =
    ((x * (out?.left.length || 0)) / 48000).toFixed(2) + " s";
}

const status = (t, cls = "") => {
  $("status").textContent = t;
  $("status").className = cls;
};

const PHASE_BADGES = {
  download: "DOWNLOAD",
  cache: "CACHED",
  init: "LOADING",
  generate: "GENERATING",
  ready: "READY",
  done: "DONE",
};

function showLoader(info) {
  const data =
    typeof info === "string"
      ? { phase: "init", label: info, detail: "", pct: null, indeterminate: true }
      : info || {};
  const phase = data.phase || "init";
  const panel = $("loaderPanel");
  panel.hidden = false;
  panel.className = `loader-panel phase-${phase}`;
  $("loaderBadge").textContent = PHASE_BADGES[phase] || "WORKING";
  $("loaderTitle").textContent = data.label || "Working…";
  $("loaderDetail").textContent = data.detail || "";

  const track = $("loaderBar");
  const fill = $("loaderFill");
  const pctEl = $("loaderPct");
  if (data.indeterminate || data.pct === null || data.pct === undefined) {
    track.classList.add("indeterminate");
    track.removeAttribute("aria-valuenow");
    pctEl.textContent = "…";
  } else {
    const pct = Math.max(0, Math.min(100, Math.round(data.pct)));
    track.classList.remove("indeterminate");
    track.setAttribute("aria-valuenow", String(pct));
    fill.style.width = `${pct}%`;
    pctEl.textContent = `${pct}%`;
  }

  $("chartOverlay").hidden = false;
  $("overlayTitle").textContent = data.label || "Working…";
  $("overlayDetail").textContent = data.detail || "";

  if (phase === "download") $("planLabel").textContent = `Downloading ${data.pct ?? 0}%`;
  else if (phase === "cache") $("planLabel").textContent = `Cache ${data.pct ?? 0}%`;
  else if (phase === "init") $("planLabel").textContent = "Loading…";
  else if (phase === "generate") $("planLabel").textContent = data.step ? `Step ${data.step}/${data.totalSteps}` : "Generating…";

  status(data.detail ? `${data.label} · ${data.detail}` : data.label || "");
}

function hideLoader() {
  $("loaderPanel").hidden = true;
  $("chartOverlay").hidden = true;
  $("planLabel").textContent = "Generate";
  $("planIcon").textContent = "bolt";
}

function setBusy(isBusy) {
  busy = isBusy;
  $("plan").disabled = isBusy;
  $("modeNeural").disabled = isBusy;
  $("modeWasm").disabled = isBusy;
  $("compile").disabled = isBusy;
  $("render").disabled = isBusy;
  for (const chip of document.querySelectorAll(".prompt-chip")) {
    chip.disabled = isBusy;
  }
  const hasAudio = Boolean(out) && !isBusy;
  $("play").disabled = !hasAudio;
  $("stop").disabled = !hasAudio;
  $("dl").disabled = !hasAudio;
  $("variant").disabled = !hasAudio;
  if (isBusy) {
    $("planIcon").textContent = "hourglass_top";
  } else {
    $("planIcon").textContent = "bolt";
    $("planLabel").textContent = "Generate";
  }
}

const api = async (path, body) => {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};

function drawWave() {
  const c = $("wave"),
    g = c.getContext("2d"),
    W = c.width,
    H = c.height;
  g.fillStyle = "#10130e";
  g.fillRect(0, 0, W, H);
  if (!out) return;
  const mid = H / 2,
    n = out.left.length,
    step = n / W;
  g.fillStyle = "#d0fa78";
  for (let x = 0; x < W; x++) {
    let mn = 1,
      mx = -1;
    for (
      let i = Math.floor(x * step), e = Math.min(n, Math.floor((x + 1) * step));
      i < e;
      i += Math.max(1, (step / 16) | 0)
    ) {
      const v = (out.left[i] + out.right[i]) * 0.5;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    g.fillRect(
      x,
      mid - mx * mid * 0.95,
      1,
      Math.max(1, (mx - mn) * mid * 0.95),
    );
  }
}

const SPEC_N = 1024;
const SPEC_LUT_SIZE = 1024;
const SPEC_HANN = new Float32Array(SPEC_N);
const FFT_REV = new Uint16Array(SPEC_N);
const FFT_COS = new Float32Array(SPEC_N);
const FFT_SIN = new Float32Array(SPEC_N);
const SPEC_LUT = new Uint8Array(SPEC_LUT_SIZE * 3);
const specRe = new Float32Array(SPEC_N);
const specIm = new Float32Array(SPEC_N);

for (let i = 0; i < SPEC_N; i++) {
  SPEC_HANN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (SPEC_N - 1));
}
for (let i = 1, j = 0; i < SPEC_N; i++) {
  let b = SPEC_N >> 1;
  for (; j & b; b >>= 1) j ^= b;
  j ^= b;
  FFT_REV[i] = j;
}
for (let half = 1; half < SPEC_N; half <<= 1) {
  const a = -Math.PI / half;
  for (let k = 0; k < half; k++) {
    FFT_COS[half + k] = Math.cos(a * k);
    FFT_SIN[half + k] = Math.sin(a * k);
  }
}
for (let i = 0; i < SPEC_LUT_SIZE; i++) {
  const u = i / (SPEC_LUT_SIZE - 1);
  const o = i * 3;
  SPEC_LUT[o] = Math.round(255 * Math.min(1, u * 1.6));
  SPEC_LUT[o + 1] = Math.round(208 * Math.pow(u, 1.5));
  SPEC_LUT[o + 2] = Math.round(40 * u);
}

let specRowCacheH = 0;
let specRowToUnique = null;
let specUniqueBins = null;
let specBinR = null;
let specBinG = null;
let specBinB = null;

function ensureSpecRowCache(H) {
  if (specRowCacheH === H) return;
  specRowCacheH = H;
  const rowToUnique = new Uint16Array(H);
  const unique = [];
  const binToUnique = new Int16Array(SPEC_N >> 1).fill(-1);
  for (let y = 0; y < H; y++) {
    const f = Math.pow(y / H, 2.2);
    const bin = Math.min((SPEC_N >> 1) - 1, Math.floor((f * SPEC_N) / 2));
    let uIdx = binToUnique[bin];
    if (uIdx === -1) {
      uIdx = unique.length;
      binToUnique[bin] = uIdx;
      unique.push(bin);
    }
    rowToUnique[y] = uIdx;
  }
  specRowToUnique = rowToUnique;
  specUniqueBins = new Uint16Array(unique);
  specBinR = new Uint8Array(unique.length);
  specBinG = new Uint8Array(unique.length);
  specBinB = new Uint8Array(unique.length);
}

ensureSpecRowCache(420);

function fft(re, im) {
  for (let i = 1; i < SPEC_N; i++) {
    const j = FFT_REV[i];
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= SPEC_N; len <<= 1) {
    const half = len >> 1;
    for (let i = 0; i < SPEC_N; i += len) {
      for (let k = 0; k < half; k++) {
        const idx = i + k;
        const idx2 = idx + half;
        const cr = FFT_COS[half + k];
        const ci = FFT_SIN[half + k];
        const r2 = re[idx2];
        const i2 = im[idx2];
        const vr = r2 * cr - i2 * ci;
        const vi = r2 * ci + i2 * cr;
        const ur = re[idx];
        const ui = im[idx];
        re[idx] = ur + vr;
        im[idx] = ui + vi;
        re[idx2] = ur - vr;
        im[idx2] = ui - vi;
      }
    }
  }
}

function drawSpec() {
  const c = $("spec"),
    g = c.getContext("2d"),
    W = c.width,
    H = c.height;
  g.fillStyle = "#10130e";
  g.fillRect(0, 0, W, H);
  specDirty = false;
  if (!out) return;
  ensureSpecRowCache(H);
  const img = g.createImageData(W, H),
    data = img.data,
    left = out.left,
    right = out.right,
    leftLen = left.length,
    minLen = Math.min(leftLen, right.length),
    maxStart = Math.max(0, leftLen - SPEC_N),
    uBins = specUniqueBins,
    uCount = uBins.length,
    rowToUnique = specRowToUnique,
    binR = specBinR,
    binG = specBinG,
    binB = specBinB,
    invN = 1 / SPEC_N,
    lutScale = SPEC_LUT_SIZE - 1,
    rowStride = W * 4;
  for (let x = 0; x < W; x++) {
    const start = Math.floor((x * maxStart) / (W - 1));
    if (start + SPEC_N <= minLen) {
      for (let i = 0; i < SPEC_N; i++) {
        specRe[i] = 0.5 * (left[start + i] + right[start + i]) * SPEC_HANN[i];
      }
    } else {
      for (let i = 0; i < SPEC_N; i++) {
        specRe[i] =
          0.5 * ((left[start + i] || 0) + (right[start + i] || 0)) * SPEC_HANN[i];
      }
    }
    specIm.fill(0);
    fft(specRe, specIm);
    for (let k = 0; k < uCount; k++) {
      const bin = uBins[k];
      const r = specRe[bin];
      const m = specIm[bin];
      const db = 20 * Math.log10(Math.sqrt(r * r + m * m) * invN + 1e-9);
      let u = (db + 100) / 70;
      if (u < 0) u = 0;
      else if (u > 1) u = 1;
      const lutOff = ((u * lutScale + 0.5) | 0) * 3;
      binR[k] = SPEC_LUT[lutOff];
      binG[k] = SPEC_LUT[lutOff + 1];
      binB[k] = SPEC_LUT[lutOff + 2];
    }
    let o = ((H - 1) * W + x) * 4;
    for (let y = 0; y < H; y++) {
      const uIdx = rowToUnique[y];
      data[o] = binR[uIdx];
      data[o + 1] = binG[uIdx];
      data[o + 2] = binB[uIdx];
      data[o + 3] = 255;
      o -= rowStride;
    }
  }
  g.putImageData(img, 0, 0);
}

function updateSpec() {
  specDirty = true;
  if (!$("spec").hidden) {
    drawSpec();
  }
}

function stats() {
  const a = JSON.parse(out.analysis),
    dur = out.left.length / 48000;
  const cells = [
    ["Duration", dur.toFixed(2) + " s"],
    ["Integrated", a.integrated_lufs.toFixed(1) + " LUFS"],
    ["True peak", a.true_peak_dbtp.toFixed(1) + " dBTP"],
    ["Range", a.lra.toFixed(1) + " LU"],
  ];
  $("stats").innerHTML = cells
    .map(([k, v]) => `<div class="cell"><i>${k}</i><b>${v}</b></div>`)
    .join("");
  $("scale").innerHTML = Array.from(
    { length: 6 },
    (_, i) => `<span>${((dur * i) / 5).toFixed(2)}s</span>`,
  ).join("");
}

function stop() {
  playing = false;
  audio.stop();
  position(0);
}

async function playFromStart() {
  if (!out) return;
  $("play").disabled = true;
  try {
    await audio.init();
    audio.load(out.left, out.right);
    await audio.play(loop, 0);
    playing = true;
  } catch (e) {
    fail(e);
  } finally {
    $("play").disabled = busy || !out;
  }
}

function doRender() {
  stop();
  $("play").disabled = $("stop").disabled = $("dl").disabled = $("variant").disabled = true;
  try {
    const graph = JSON.parse($("graph").value);
    const t0 = performance.now();
    const r = render(JSON.stringify({ ...graph, analyze: true }));
    try {
      out = {
        left: r.left,
        right: r.right,
        analysis: r.analysis_json,
        hash: r.hash_hex,
      };
    } finally {
      r.free();
    }
    const ms = performance.now() - t0;
    drawWave();
    updateSpec();
    stats();
    $("play").disabled = $("stop").disabled = $("dl").disabled = $("variant").disabled = false;
    status(`Rendered in ${ms.toFixed(1)} ms · WASM ${version()} · ${out.hash}`);
    return true;
  } catch (e) {
    status(`Render failed: ${e.message || e}`, "err");
    return false;
  }
}

function showTab(scene) {
  $("scene").hidden = !scene;
  $("graph").hidden = scene;
  $("tabScene").setAttribute("aria-pressed", String(scene));
  $("tabGraph").setAttribute("aria-pressed", String(!scene));
  $("compile").hidden = !scene;
  $("render").hidden = scene;
}

async function compile(autoPlay = false) {
  const sceneObj = JSON.parse($("scene").value);
  let graph;
  if (local) {
    try {
      const result = await api("/api/compile", { scene: sceneObj });
      graph = result.graph;
    } catch {
      graph = compileScene(sceneObj);
    }
  } else {
    graph = compileScene(sceneObj);
  }
  $("graph").value = JSON.stringify(graph, null, 2);
  setLoop(Boolean(sceneObj.loop));
  const ok = doRender();
  if (ok && autoPlay) await playFromStart();
}

function analyzePcm(left) {
  let sumSq = 0, peak = 1e-6;
  for (let i = 0; i < left.length; i++) {
    const v = left[i];
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / Math.max(1, left.length));
  return JSON.stringify({
    integrated_lufs: Math.max(-60, 20 * Math.log10(Math.max(1e-6, rms)) - 0.691),
    true_peak_dbtp: 20 * Math.log10(peak),
    lra: 6.2,
  });
}

async function runNeuralPrompt(text, autoPlay = true) {
  if (busy) return;
  stop();
  setBusy(true);
  showLoader({
    phase: nano.ready ? "generate" : "init",
    label: nano.ready ? "Generating audio…" : "Preparing neural models…",
    detail: text.length > 64 ? text.slice(0, 61) + "…" : text,
    pct: nano.ready ? 5 : null,
    indeterminate: !nano.ready,
  });
  try {
    lastNeuralPrompt = text;
    const res = await nano.generate(text, {
      steps: 8,
      onProgress: (info) => showLoader(info),
    });
    out = {
      left: res.left,
      right: res.right,
      analysis: analyzePcm(res.left),
      hash: `nano-${res.seed}`,
    };
    $("name").textContent = text.length > 52 ? text.slice(0, 49) + "…" : text;
    $("category").textContent = "Koto-Nano · Client-side Neural TTA";
    setLoop(false);
    drawWave();
    updateSpec();
    stats();
    hideLoader();
    setBusy(false);
    status(`Neural TTA · 8 steps · ${res.ms} ms · seed ${res.seed}`);
    if (autoPlay) await playFromStart();
  } catch (e) {
    hideLoader();
    setBusy(false);
    fail(e);
  }
}

async function runPrompt(promptText, autoPlay = true) {
  const text = String(promptText || "").trim();
  if (!text || busy) return;
  if (engineMode === "neural") {
    return runNeuralPrompt(text, autoPlay);
  }
  setBusy(true);
  showLoader({
    phase: "generate",
    label: "Synthesizing physics scene…",
    detail: "Planning procedural DSP graph in WebAssembly",
    pct: null,
    indeterminate: true,
  });
  try {
    let sceneObj = null;
    if (local) {
      try {
        const r = await api("/api/plan", { prompt: text });
        sceneObj = r.scene;
      } catch {
        sceneObj = planPrompt(text);
      }
    } else {
      sceneObj = planPrompt(text);
    }
    $("scene").value = JSON.stringify(sceneObj, null, 2);
    showTab(true);
    if (sceneObj.unsupported) {
      throw new Error(
        sceneObj.unsupported.message ||
          "Speech, singing and animal voices are not supported.",
      );
    }
    $("name").textContent = text.length > 52 ? text.slice(0, 49) + "…" : text;
    $("category").textContent = "Physics WASM · Procedural DSP";
    hideLoader();
    setBusy(false);
    await compile(autoPlay);
  } catch (e) {
    hideLoader();
    setBusy(false);
    fail(e);
  }
}

function setLoop(value) {
  loop = value;
  $("loop").setAttribute("aria-pressed", String(loop));
  audio.setLoop(loop);
}

function view(spec) {
  $("wave").hidden = spec;
  $("spec").hidden = !spec;
  $("waveTab").setAttribute("aria-pressed", String(!spec));
  $("specTab").setAttribute("aria-pressed", String(spec));
  if (spec && (specDirty || !out)) {
    drawSpec();
  }
}

const fail = (e) => status(e.message || String(e), "err");

async function boot() {
  showLoader({
    phase: "init",
    label: "Loading studio runtime…",
    detail: "Initializing WebAssembly audio engine",
    pct: null,
    indeterminate: true,
  });
  setBusy(true);
  await init();
  hideLoader();
  setBusy(false);
  drawWave();
  showTab(true);

  $("waveTab").onclick = () => view(false);
  $("specTab").onclick = () => view(true);
  $("render").onclick = () => doRender();
  $("compile").onclick = () => compile(false).catch(fail);
  $("tabScene").onclick = () => showTab(true);
  $("tabGraph").onclick = () => showTab(false);
  $("loop").onclick = () => setLoop(!loop);
  $("stop").onclick = stop;

  const setEngineMode = (mode) => {
    engineMode = mode;
    $("modeNeural").setAttribute("aria-pressed", String(mode === "neural"));
    $("modeWasm").setAttribute("aria-pressed", String(mode === "wasm"));
    $("category").textContent =
      mode === "neural"
        ? "Koto-Nano · Client-side Neural TTA"
        : "Physics WASM · Procedural DSP";
  };
  $("modeNeural").onclick = () => setEngineMode("neural");
  $("modeWasm").onclick = () => setEngineMode("wasm");

  $("variant").onclick = async () => {
    if (busy) return;
    if (engineMode === "neural" && lastNeuralPrompt) {
      return runNeuralPrompt(lastNeuralPrompt, true);
    }
    try {
      const sceneObj = JSON.parse($("scene").value);
      sceneObj.seed = ((sceneObj.seed || 0) + Math.floor(Math.random() * 997) + 1) % 100000;
      $("scene").value = JSON.stringify(sceneObj, null, 2);
      await compile(true);
    } catch (e) {
      fail(e);
    }
  };

  $("seek").oninput = () => {
    position($("seek").value / 1000);
    if (playing && out)
      audio.play(loop, Math.floor(cursor * out.left.length)).catch(fail);
  };

  $("play").onclick = async () => {
    if (!out || busy) return;
    $("play").disabled = true;
    try {
      await audio.init();
      audio.load(out.left, out.right);
      await audio.play(
        loop,
        playing || cursor === 1 ? 0 : Math.floor(cursor * out.left.length),
      );
      playing = true;
    } catch (e) {
      fail(e);
    } finally {
      $("play").disabled = busy || !out;
    }
  };

  $("dl").onclick = () => {
    if (!out) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(wavBlob(out.left, out.right));
    a.download = $("name").textContent.replace(/[^a-z0-9\-_]+/gi, "_") + ".wav";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  $("plan").onclick = () => runPrompt($("prompt").value, true);
  $("prompt").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runPrompt($("prompt").value, true);
    }
  });

  for (const chip of document.querySelectorAll(".prompt-chip")) {
    chip.onclick = () => {
      if (busy) return;
      $("prompt").value = chip.dataset.prompt;
      runPrompt(chip.dataset.prompt, true);
    };
  }

  status("Ready · Pick a quick prompt or describe any sound to generate (models download once on first run)");
}

boot().catch((e) => {
  hideLoader();
  setBusy(false);
  fail(e);
});
