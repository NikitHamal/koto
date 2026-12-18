// Prints "<name> <hash>" for every web/examples/*.graph.json rendered by the WASM build (node target).
const fs = require('fs'), path = require('path');
const { render } = require(path.resolve(process.argv[2]));
const dir = path.join(__dirname, '..', 'web', 'examples');
for (const f of fs.readdirSync(dir).filter((f) => f.endsWith('.graph.json')).sort()) {
  const r = render(fs.readFileSync(path.join(dir, f), 'utf8'));
  console.log(f.replace('.graph.json', ''), r.hash_hex);
}
