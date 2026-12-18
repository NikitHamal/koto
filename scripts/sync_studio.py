"""Generate the scene previews and stage the static Pages site under docs/."""
import json
from pathlib import Path
import shutil

import numpy as np
from koto import compile_scene, render_graph
from koto.demos import DEMOS

ROOT = Path(__file__).resolve().parents[1]
WEB, DOCS = ROOT / 'web', ROOT / 'docs'
LABELS = {
    'doppler_flyby': ('Doppler flyby', 'Motion', '#d0fa78'),
    'footsteps_to_door_slam': ('Footsteps to door slam', 'Foley', '#ffb78d'),
    'rain_on_metal_loop': ('Rain on metal', 'Ambience', '#92dece'),
    'ui_interaction_pack': ('UI interaction pack', 'Interface', '#f2da80'),
    'd_minor_church_bell': ('D minor church bell', 'Resonance', '#ffa9ab'),
    'scifi_riser_sub_drop': ('Sci-fi riser & drop', 'Cinematic', '#a1d497'),
}


def main():
    examples = WEB / 'examples'
    items = []
    for key, scene in DEMOS.items():
        title, category, color = LABELS[key]
        scene = {k: v for k, v in scene.items() if v is not None}
        graph = compile_scene(scene)
        (examples / f'{key}.scene.json').write_text(json.dumps(scene, indent=1))
        (examples / f'{key}.graph.json').write_text(json.dumps(graph, separators=(',', ':')))
        audio = render_graph(graph)
        envelope = np.max(np.abs(audio.stereo), axis=1)
        peaks = [int(1 + 21 * np.sqrt(chunk.max() / max(envelope.max(), 1e-8)))
                 for chunk in np.array_split(envelope, 20)]
        items.append(dict(id=key, title=title, category=category, color=color,
                          duration=f'{audio.duration_s:.2f}', peaks=peaks))
    (examples / 'previews.json').write_text(json.dumps(items, indent=2) + '\n')
    (examples / 'index.json').write_text(json.dumps(list(DEMOS)))
    for folder, types in [('examples', ['*.json']), ('runtime', ['*.js']), ('pkg', ['*.wasm', '*.js'])]:
        (DOCS / folder).mkdir(exist_ok=True)
        for pattern in types:
            for path in (WEB / folder).glob(pattern):
                shutil.copyfile(path, DOCS / folder / path.name)
    for name in ('studio.css', 'app.js'):
        shutil.copyfile(WEB / name, DOCS / name)
    html = (WEB / 'index.html').read_text().replace('<body>', '<body data-static="true">')
    (DOCS / 'index.html').write_text(html)
    (DOCS / '.nojekyll').touch()


if __name__ == '__main__':
    main()
