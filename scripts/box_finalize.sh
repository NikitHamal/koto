#!/bin/bash
# Runs on the GPU box: wait for training to exit, evaluate on held-out prompts, upload final artifacts (private ModelScope).
export PYTHONPATH=/tmp/koto/python:/tmp/koto_deps; cd /tmp/koto
while pgrep -f "koto.planner.train" > /dev/null; do sleep 10; done
python -m koto.planner.evaluate runs/planner_20m data/val.jsonl 600 runs/planner_20m/final_eval.json > runs/final_eval.log 2>&1
python scripts/backup_modelscope.py koto-planner-20m model runs/planner_20m >> runs/backup.log 2>&1
touch runs/FINAL_DONE
