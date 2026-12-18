/**
 * Recompile all demo scenes with web/runtime/koto-compiler.js, verify rendering via koto_dsp_wasm,
 * test live natural-language prompts end-to-end, and sync web/ -> docs/ for GitHub Pages.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const loadEsm = async (rel) => {
  const buf = fs.readFileSync(new URL(rel, import.meta.url));
  return import(`data:text/javascript;base64,${buf.toString("base64")}`);
};
const { compileScene } = await loadEsm("../web/runtime/koto-compiler.js");
const { planPrompt } = await loadEsm("../web/runtime/koto-planner.js");

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const WEB = path.join(ROOT, "web");
const DOCS = path.join(ROOT, "docs");

const LABELS = {
  doppler_flyby: ["Doppler flyby", "Motion", "#d0fa78"],
  footsteps_to_door_slam: ["Footsteps to door slam", "Foley", "#ffb78d"],
  rain_on_metal_loop: ["Rain on metal", "Ambience", "#92dece"],
  ui_interaction_pack: ["UI interaction pack", "Interface", "#f2da80"],
  d_minor_church_bell: ["D minor church bell", "Resonance", "#ffa9ab"],
  scifi_riser_sub_drop: ["Sci-fi riser & drop", "Cinematic", "#a1d497"],
};

const DEMOS = {
  doppler_flyby: {
    seed: 11,
    duration_s: 3.2,
    room: { rt60_s: 0.55, wet_db: -22, size: 2.0 },
    master: { preset: "game" },
    events: [
      { id: "air", sound: "whoosh", at_s: 0.0, duration_s: 3.0, params: { speed: 0.9, tone: 0.48 }, gain_db: -1, spatial: { x: [{ t: 0, v: -55 }, { t: 3, v: 55 }], y: 5.5, z: 2.5 } },
      { id: "engine", sound: "mechanical", at_s: 0.0, duration_s: 3.0, pitch: 135, params: { kind: "motor" }, gain_db: -3, spatial: { x: [{ t: 0, v: -55 }, { t: 3, v: 55 }], y: 5.5, z: 2.5 } },
    ],
  },
  footsteps_to_door_slam: {
    seed: 5,
    room: { rt60_s: 0.9, wet_db: -16, size: 1.4 },
    master: { preset: "game" },
    events: [
      { id: "steps", sound: "footstep", at_s: 0.0, params: { surface: "concrete", weight: 1.1 }, repeat: { count: 6, interval_s: 0.52, jitter: 0.02, gain_jitter_db: 1.5 }, spatial: { az_deg: [{ t: 0, v: -50 }, { t: 3, v: 0 }], dist_m: [{ t: 0, v: 9 }, { t: 3, v: 2.5 }] } },
      { id: "creak", sound: "door", params: { action: "creak" }, anchor: { event_id: "steps", offset_s: 0.25 }, duration_s: 1.1, gain_db: -4, spatial: { az_deg: 20, dist_m: 2.5 } },
      { id: "slam", sound: "door", params: { action: "slam" }, anchor: { event_id: "creak", point: "end", offset_s: 0.35 }, gain_db: 3, spatial: { az_deg: 20, dist_m: 2.5 } },
    ],
  },
  rain_on_metal_loop: {
    seed: 21,
    duration_s: 8.0,
    loop: true,
    loop_xfade_s: 0.6,
    room: { rt60_s: 1.0, wet_db: -18 },
    master: { preset: "game" },
    events: [
      { id: "rain", sound: "rain", at_s: 0.0, duration_s: 9.0, params: { surface: "metal", intensity: 0.7 } },
      { id: "gust", sound: "wind", at_s: 0.0, duration_s: 9.0, params: { strength: 0.3 }, gain_db: -14 },
    ],
  },
  ui_interaction_pack: {
    seed: 3,
    room: { rt60_s: 0.35, wet_db: -26, size: 0.6 },
    master: { preset: "web" },
    events: [
      { id: "hover", sound: "ui", at_s: 0.0, params: { kind: "hover" } },
      { id: "tick", sound: "ui", anchor: { event_id: "hover", offset_s: 0.4 }, params: { kind: "tick" } },
      { id: "toggle", sound: "ui", anchor: { event_id: "tick", offset_s: 0.4 }, params: { kind: "toggle" } },
      { id: "confirm", sound: "ui", anchor: { event_id: "toggle", offset_s: 0.5 }, params: { kind: "confirm" } },
      { id: "notify", sound: "ui", anchor: { event_id: "confirm", offset_s: 0.9 }, params: { kind: "notify" }, pitch: "E6" },
      { id: "error", sound: "ui", anchor: { event_id: "notify", offset_s: 1.1 }, params: { kind: "error" }, pitch: "A5" },
    ],
  },
  d_minor_church_bell: {
    seed: 8,
    room: { rt60_s: 4.2, size: 3.2, wet_db: -9, damping: 0.5, predelay_ms: 35 },
    master: { preset: "film" },
    events: [
      { id: "toll", sound: "bell", at_s: 0.0, pitch: "D3", params: { timbre: "bell" }, gain_db: 0, repeat: { count: 2, interval_s: 2.6, jitter: 0.0, gain_jitter_db: 0.5 }, spatial: { az_deg: -10, dist_m: 30 } },
      { id: "chord", sound: "stinger", anchor: { event_id: "toll", point: "end", offset_s: -4.5 }, notes: ["D3", "F3", "A3", "D4", "F4"], params: { timbre: "bell", spread_s: 0.11, decay_s: 5.5 }, gain_db: -3 },
    ],
  },
  scifi_riser_sub_drop: {
    seed: 99,
    room: { rt60_s: 1.8, wet_db: -15, size: 2.0 },
    master: { preset: "film" },
    events: [
      { id: "rise", sound: "riser", at_s: 0.0, duration_s: 3.2, pitch: 98, params: { octaves: 3.0 } },
      { id: "drop", sound: "sub_drop", anchor: { event_id: "rise", point: "end", offset_s: 0.0 }, gain_db: 2 },
      { id: "hit", sound: "explosion", anchor: { event_id: "rise", point: "end", offset_s: 0.0 }, params: { size: 0.8 }, gain_db: -5 },
      { id: "zaps", sound: "zap", anchor: { event_id: "rise", point: "end", offset_s: 0.8 }, pitch: 3200, repeat: { count: 4, interval_s: 0.22, jitter: 0.01, pitch_jitter_st: 3 }, gain_db: -8, spatial: { az_deg: [{ t: 0, v: -60 }, { t: 1, v: 60 }], dist_m: 4 } },
    ],
  },
};

function computePeaks(left, right, bins = 20) {
  const n = left.length;
  let globalMax = 1e-8;
  const env = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const m = Math.max(Math.abs(left[i]), Math.abs(right[i]));
    env[i] = m;
    if (m > globalMax) globalMax = m;
  }
  const peaks = [];
  for (let b = 0; b < bins; b++) {
    const s = Math.floor((b * n) / bins);
    const e = Math.floor(((b + 1) * n) / bins);
    let cm = 0;
    for (let i = s; i < e; i++) if (env[i] > cm) cm = env[i];
    peaks.push(Math.floor(1 + 21 * Math.sqrt(cm / globalMax)));
  }
  return peaks;
}

async function main() {
  const wasmJs = path.join(WEB, "pkg", "koto_dsp_wasm.js");
  const wasmBin = path.join(WEB, "pkg", "koto_dsp_wasm_bg.wasm");
  const wasm = await import(pathToFileURL(wasmJs).href);
  await wasm.default({ module_or_path: fs.readFileSync(wasmBin) });

  const examplesDir = path.join(WEB, "examples");
  fs.mkdirSync(examplesDir, { recursive: true });

  const previews = [];
  console.log("=== DEMO VERIFICATION ===");
  for (const [key, scene] of Object.entries(DEMOS)) {
    const [title, category, color] = LABELS[key];
    const graph = compileScene(scene);
    fs.writeFileSync(path.join(examplesDir, `${key}.scene.json`), JSON.stringify(scene, null, 1));
    fs.writeFileSync(path.join(examplesDir, `${key}.graph.json`), JSON.stringify(graph));

    const t0 = performance.now();
    const res = wasm.render(JSON.stringify({ ...graph, analyze: true }));
    const ms = performance.now() - t0;
    const left = res.left;
    const right = res.right;
    const analysis = JSON.parse(res.analysis_json);
    const hash = res.hash_hex;
    res.free();

    const dur = left.length / 48000;
    for (let i = 0; i < left.length; i += 97) {
      if (!Number.isFinite(left[i]) || !Number.isFinite(right[i])) {
        throw new Error(`Non-finite sample in ${key}`);
      }
    }
    const peaks = computePeaks(left, right, 20);
    previews.push({ id: key, title, category, color, duration: dur.toFixed(2), peaks });
    console.log(
      `${key.padEnd(25)} dur=${dur.toFixed(2)}s  LUFS=${analysis.integrated_lufs.toFixed(1)}  TP=${analysis.true_peak_dbtp.toFixed(1)}dBTP  LRA=${analysis.lra.toFixed(1)}  render=${ms.toFixed(1)}ms  hash=${hash}`,
    );
  }

  fs.writeFileSync(path.join(examplesDir, "previews.json"), JSON.stringify(previews, null, 2) + "\n");
  fs.writeFileSync(path.join(examplesDir, "index.json"), JSON.stringify(Object.keys(DEMOS)));

  console.log("\n=== LIVE PROMPT E2E TESTS ===");
  const prompts = [
    "Six slow footsteps on gravel, then a heavy wooden door slam",
    "Heavy rain on a metal roof with distant thunder, 8s loop",
    "Fast jet flyby from left to right",
    "Deep D3 church bell in a cathedral with a D minor stinger",
    "Crackling campfire with gentle wind, 6s loop",
    "Sci-fi riser into a massive sub drop and explosion",
    "Three knocks on a wooden door in a small room",
    "Boiling water in a kettle for 3 seconds",
    "Glass shatter impact in a large hall",
    "Soft UI confirm chime",
    "Four laser zaps panning left to right",
    "Someone talking in a podcast", // refusal test
    "A dog barking loudly", // refusal test
  ];
  for (const p of prompts) {
    const scene = planPrompt(p);
    if (scene.unsupported) {
      console.log(`REFUSAL OK: "${p}" -> ${scene.unsupported.reason}`);
      continue;
    }
    const graph = compileScene(scene);
    const r = wasm.render(JSON.stringify({ ...graph, analyze: true }));
    const a = JSON.parse(r.analysis_json);
    const dur = (r.left.length / 48000).toFixed(2);
    r.free();
    console.log(`PROMPT OK : "${p}" -> ${scene.events.length} ev, ${dur}s, ${a.integrated_lufs.toFixed(1)} LUFS`);
  }

  // Sync web/ -> docs/
  console.log("\n=== SYNCING web/ -> docs/ ===");
  for (const [folder, exts] of [
    ["examples", [".json"]],
    ["runtime", [".js"]],
    ["pkg", [".wasm", ".js"]],
  ]) {
    const dstDir = path.join(DOCS, folder);
    fs.mkdirSync(dstDir, { recursive: true });
    for (const file of fs.readdirSync(path.join(WEB, folder))) {
      if (exts.some((e) => file.endsWith(e))) {
        fs.copyFileSync(path.join(WEB, folder, file), path.join(dstDir, file));
      }
    }
  }
  for (const file of ["studio.css", "app.js"]) {
    fs.copyFileSync(path.join(WEB, file), path.join(DOCS, file));
  }
  const html = fs.readFileSync(path.join(WEB, "index.html"), "utf8").replace("<body>", '<body data-static="true">');
  fs.writeFileSync(path.join(DOCS, "index.html"), html);
  fs.writeFileSync(path.join(DOCS, ".nojekyll"), "");
  console.log("Synced docs/ successfully.");
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
