// Test the exact browser package by default; Node-target builds remain supported.
const fs = require('node:fs');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
async function main() {
  const pkg = path.resolve(process.argv[2] || 'web/pkg/koto_dsp_wasm.js');
  const wasm = await import(pathToFileURL(pkg));
  if (typeof wasm.default === 'function') {
    const bytes = fs.readFileSync(path.join(path.dirname(pkg), 'koto_dsp_wasm_bg.wasm'));
    await wasm.default({ module_or_path: bytes });
  }
  const dir = path.join(__dirname, '..', 'web', 'examples');
  for (const file of fs.readdirSync(dir).filter(f => f.endsWith('.graph.json')).sort()) {
    const result = wasm.render(fs.readFileSync(path.join(dir, file), 'utf8'));
    console.log(file.replace('.graph.json', ''), result.hash_hex);
    result.free();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
