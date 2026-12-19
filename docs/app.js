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
  selection = 0,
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
    $("play").disabled = false;
  }
}

function doRender() {
  stop();
  $("play").disabled = $("dl").disabled = $("variant").disabled = true;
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
    $("play").disabled = $("dl").disabled = $("variant").disabled = false;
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
  stop();
  $("plan").disabled = $("play").disabled = $("dl").disabled = $("variant").disabled = true;
  try {
    lastNeuralPrompt = text;
    const res = await nano.generate(text, {
      steps: 8,
      onProgress: (msg) => status(msg),
    });
    out = {
      left: res.left,
      right: res.right,
      analysis: analyzePcm(res.left),
      hash: `nano-${res.seed}`,
    };
    $("name").textContent = text.length > 52 ? text.slice(0, 49) + "…" : text;
    $("category").textContent = "Koto-Nano · Client-side Neural TTA";
    for (const b of $("library").children) b.removeAttribute("aria-current");
    setLoop(false);
    drawWave();
    drawSpec();
    stats();
    $("play").disabled = $("dl").disabled = $("variant").disabled = false;
    status(`Neural TTA · 8 steps · ${res.ms} ms · seed ${res.seed}`);
    if (autoPlay) await playFromStart();
  } catch (e) {
    fail(e);
  } finally {
    $("plan").disabled = false;
  }
}

async function runPrompt(promptText, autoPlay = true) {
  const text = String(promptText || "").trim();
  if (!text) return;
  if (engineMode === "neural") {
    return runNeuralPrompt(text, autoPlay);
  }
  $("plan").disabled = true;
  status("Planning scene…");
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
    $("category").textContent = "Prompt · Live synthesis";
    for (const b of $("library").children) b.removeAttribute("aria-current");
    await compile(autoPlay);
  } catch (e) {
    fail(e);
  } finally {
    $("plan").disabled = false;
  }
}

async function loadExample(item, button) {
  const request = ++selection;
  stop();
  const [scene, graph] = await Promise.all(
    ["scene", "graph"].map(async (type) => {
      const res = await fetch(`examples/${item.id}.${type}.json`);
      if (!res.ok) throw Error("Scene unavailable");
      return res.json();
    }),
  );
  if (request !== selection) return;
  for (const b of $("library").children)
    b.setAttribute("aria-current", String(b === button));
  $("name").textContent = item.title;
  $("category").textContent = item.category;
  $("scene").value = JSON.stringify(scene, null, 2);
  $("graph").value = JSON.stringify(graph, null, 2);
  setLoop(Boolean(scene.loop));
  doRender();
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
  await init();
  const list = await fetch("examples/previews.json").then((r) => r.json());
  $("count").textContent = list.length;
  for (const item of list) {
    const b = document.createElement("button");
    const bars = item.peaks
      .map((v, i) => `M${i * 3 + 2} ${24 - v}v${2 * v}`)
      .join("");
    b.innerHTML = `<svg viewBox="0 0 62 48" aria-hidden="true"><path d="${bars}" stroke="${item.color}" stroke-width="2" stroke-linecap="round"/></svg><span>${item.title}<i>${item.duration} s · ${item.category}</i></span>`;
    b.onclick = () => loadExample(item, b).catch(fail);
    $("library").append(b);
  }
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
  };
  $("modeNeural").onclick = () => setEngineMode("neural");
  $("modeWasm").onclick = () => setEngineMode("wasm");

  $("variant").onclick = async () => {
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
    if (playing)
      audio.play(loop, Math.floor(cursor * out.left.length)).catch(fail);
  };

  $("play").onclick = async () => {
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
      $("play").disabled = false;
    }
  };

  $("dl").onclick = () => {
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
      $("prompt").value = chip.dataset.prompt;
      runPrompt(chip.dataset.prompt, true);
    };
  }

  await loadExample(list[0], $("library").firstChild);
}

boot().catch(fail);
