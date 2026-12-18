#!/usr/bin/env bash
# Run only after the trainer exits. No shared GPU allocation or process control.
set -euo pipefail
cd "$(dirname "$0")/.."
run=runs/planner_20m
if [[ -e runs/FINAL_DONE ]]; then
  echo 'Already finalized. Leaving completed artifacts unchanged.'
  exit 0
fi
: "${MODELSCOPE_API_TOKEN:?Set the private ModelScope token}"
: "${MS_NAMESPACE:?Set the ModelScope namespace}"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
exec 9>runs/.koto-finalize.lock
flock -n 9 || { echo 'Koto finalization already running' >&2; exit 1; }
[[ ! -e runs/FINAL_DONE ]] || exit 0
if pgrep -f '[k]oto\.planner\.train([[:space:]]|$)' >/dev/null; then
  echo 'Trainer active. Retry after completion.' >&2
  exit 1
fi
python - <<'PY'
import json
from pathlib import Path
run = Path('runs/planner_20m')
steps = json.loads(Path('configs/planner_20m.json').read_text())['train']['steps']
last = json.loads((run / 'log.jsonl').read_text().strip().splitlines()[-1])
if last.get('eval', {}).get('step') != steps:
    raise SystemExit('Missing final evaluation step; not finalizing')
for file in ('model.pt', 'ckpt.pt', 'tokenizer.json'):
    if not (run / file).stat().st_size:
        raise SystemExit(f'Empty {file}')
PY
if [[ ! -e "$run/final_eval.json" ]]; then
  tmp=$(mktemp "$run/.eval.XXXXXXXX")
  trap 'rm -f -- "$tmp"' EXIT
  python -m koto.planner.evaluate "$run" data/val.jsonl 600 "$tmp" >>runs/final_eval.log 2>&1
  mv -n "$tmp" "$run/final_eval.json"
fi
python - <<'PY'
import json
from pathlib import Path
report = json.loads(Path('runs/planner_20m/final_eval.json').read_text())
if report.get('n') != 600 or 'compile_success_rate' not in report:
    raise SystemExit('Incomplete evaluation report; not finalizing')
PY
python scripts/backup_modelscope.py koto-planner-20m model "$run" >>runs/backup.log 2>&1
touch runs/FINAL_DONE
