import init, { render, version } from './pkg/koto_dsp_wasm.js';
import { KotoAudio, wavBlob } from './runtime/koto-audio.js';

const $ = (id) => document.getElementById(id);
const audio = new KotoAudio((m) => { if (m.type === 'pos') cursor = m.pos; if (m.type === 'ended') cursor = 0; drawWave(); });
let out = null, cursor = 0;

const status = (t, cls = '') => { $('status').textContent = t; $('status').className = cls; };
const api = async (path, body) => {
  const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText); return j;
};

function drawWave() {
  const c = $('wave'), g = c.getContext('2d'), W = c.width, H = c.height;
  g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  if (!out) return;
  const mid = H / 2, n = out.left.length, step = n / W;
  g.fillStyle = '#ffd000';
  for (let x = 0; x < W; x++) {
    let mn = 1, mx = -1;
    for (let i = Math.floor(x * step), e = Math.min(n, Math.floor((x + 1) * step)); i < e; i += Math.max(1, (step / 16) | 0)) {
      const v = (out.left[i] + out.right[i]) * 0.5; if (v < mn) mn = v; if (v > mx) mx = v;
    }
    g.fillRect(x, mid - mx * mid * 0.95, 1, Math.max(1, (mx - mn) * mid * 0.95));
  }
  g.fillStyle = '#f4f4f0'; g.fillRect(cursor * W, 0, 2, H);
}

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) {
    const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) for (let k = 0, cr = 1, ci = 0; k < len / 2; k++) {
      const ur = re[i + k], ui = im[i + k], vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci, vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
      re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
      const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
    }
  }
}

function drawSpec() {
  const c = $('spec'), g = c.getContext('2d'), W = c.width, H = c.height, N = 1024;
  g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  if (!out) return;
  const frames = Math.min(W, Math.floor((out.left.length - N) / 256)), hop = Math.max(256, Math.floor((out.left.length - N) / W));
  const win = new Float32Array(N).map((_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1)));
  const img = g.createImageData(W, H), re = new Float32Array(N), im = new Float32Array(N);
  for (let x = 0; x < W && x * hop + N <= out.left.length; x++) {
    for (let i = 0; i < N; i++) { re[i] = 0.5 * (out.left[x * hop + i] + out.right[x * hop + i]) * win[i]; im[i] = 0; }
    fft(re, im);
    for (let y = 0; y < H; y++) {
      const f = Math.pow(y / H, 2.2), bin = Math.min(N / 2 - 1, Math.floor(f * N / 2)); // perceptual-ish frequency axis
      const db = 20 * Math.log10(Math.hypot(re[bin], im[bin]) / N + 1e-9), u = Math.min(1, Math.max(0, (db + 100) / 70));
      const o = ((H - 1 - y) * W + x) * 4; img.data[o] = 255 * Math.min(1, u * 1.6); img.data[o + 1] = 208 * Math.pow(u, 1.5); img.data[o + 2] = 40 * u; img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
}

function stats(ms) {
  const a = JSON.parse(out.analysis), dur = out.left.length / 48000;
  const cells = [['Duration', dur.toFixed(2) + ' s'], ['Integrated', a.integrated_lufs.toFixed(1) + ' LUFS'], ['True peak', a.true_peak_dbtp.toFixed(1) + ' dBTP'],
    ['Range', a.lra.toFixed(1) + ' LU'], ['Render', ms.toFixed(1) + ' ms'], ['RTF', (ms / 1000 / dur).toFixed(4)], ['Hash', out.hash.slice(0, 10)]];
  $('stats').innerHTML = cells.map(([k, v]) => `<div class="cell"><i>${k}</i><b>${v}</b></div>`).join('');
}

function doRender() {
  let g; try { g = JSON.parse($('graph').value); } catch (e) { return status('Render graph is not valid JSON: ' + e.message, 'err'); }
  const t0 = performance.now();
  try {
    const r = render(JSON.stringify({ analyze: true, ...g })), ms = performance.now() - t0;
    out = { left: r.left, right: r.right, analysis: r.analysis_json, hash: r.hash_hex };
    audio.init().then(() => audio.load(out.left, out.right));
    drawWave(); drawSpec(); stats(ms); status(`Rendered ${(out.left.length / 48000).toFixed(2)} s in ${ms.toFixed(1)} ms (WASM ${version()})`, 'ok');
  } catch (e) { status(String(e.message || e), 'err'); }
}

async function compile() {
  try { $('graph').value = JSON.stringify((await api('/api/compile', { scene: JSON.parse($('scene').value) })).graph, null, 1); showTab('graph'); doRender(); }
  catch (e) { status('Compile failed (needs `koto studio` server): ' + e.message, 'err'); }
}
function showTab(t) { $('scene').hidden = t !== 'scene'; $('graph').hidden = t !== 'graph'; $('tabScene').className = t === 'scene' ? 'on' : ''; $('tabGraph').className = t === 'graph' ? 'on' : ''; }

async function loadExample() {
  const name = $('example').value;
  const [scene, graph] = await Promise.all([fetch(`examples/${name}.scene.json`).then((r) => r.json()), fetch(`examples/${name}.graph.json`).then((r) => r.json())]);
  $('scene').value = JSON.stringify(scene, null, 1); $('graph').value = JSON.stringify(graph, null, 1); doRender();
}

(async () => {
  await init();
  const list = await fetch('examples/index.json').then((r) => r.json());
  $('example').innerHTML = list.map((n) => `<option>${n}</option>`).join('');
  $('loadEx').onclick = loadExample; $('render').onclick = doRender; $('compile').onclick = compile;
  $('tabScene').onclick = () => showTab('scene'); $('tabGraph').onclick = () => showTab('graph');
  $('play').onclick = async () => { if (!out) doRender(); await audio.play($('loop').checked); };
  $('stop').onclick = () => audio.stop(); $('loop').onchange = () => audio.setLoop($('loop').checked);
  $('dl').onclick = () => { if (!out) return; const a = document.createElement('a'); a.href = URL.createObjectURL(wavBlob(out.left, out.right)); a.download = 'koto.wav'; a.click(); };
  $('plan').onclick = async () => {
    status('Planning...');
    try { const r = await api('/api/plan', { prompt: $('prompt').value }); $('scene').value = JSON.stringify(r.scene, null, 1); showTab('scene'); status(r.unsupported ? 'Planner refused: unsupported request (speech, singing or animal vocal).' : 'Planned. Compile to render.', r.unsupported ? 'err' : 'ok'); if (!r.unsupported) compile(); }
    catch (e) { status('Plan failed: ' + e.message, 'err'); }
  };
  await loadExample();
})();
