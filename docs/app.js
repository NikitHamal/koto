import init, { render, version } from "./pkg/koto_dsp_wasm.js";
import { KotoAudio, wavBlob } from "./runtime/koto-audio.js";
import { compileScene } from "./runtime/koto-compiler.js";
import { planPrompt } from "./runtime/koto-planner.js";
import { KotoNanoEngine } from "./runtime/koto-nano-engine.js";

const $ = (id) => document.getElementById(id);
let out = null,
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

function fft(re, im) {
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

function drawSpec() {
  const c = $("spec"),
    g = c.getContext("2d"),
    W = c.width,
    H = c.height,
    N = 1024;
  g.fillStyle = "#10130e";
  g.fillRect(0, 0, W, H);
  if (!out) return;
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
    fft(re, im);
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
    drawSpec();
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
    drawSpec();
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
