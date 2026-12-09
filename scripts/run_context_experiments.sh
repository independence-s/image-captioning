#!/usr/bin/env bash
# Fail closed: both overfit gates must pass before either medium experiment starts.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
STATUS=outputs/context_comparison
mkdir "$STATUS"
stage=initializing
set_stage() {
    stage="$1"
    printf '{"stage":"%s","state":"running"}\n' "$stage" > "$STATUS/status.json.tmp"
    mv "$STATUS/status.json.tmp" "$STATUS/status.json"
    printf '\n[%s] STAGE %s\n' "$(date -Iseconds)" "$stage"
}
trap 'rc=$?; printf "{\"stage\":\"%s\",\"state\":\"failed\",\"exit_code\":%s}\n" "$stage" "$rc" > "$STATUS/status.json.tmp"; mv "$STATUS/status.json.tmp" "$STATUS/status.json"; exit "$rc"' ERR
for model in uniform attention; do
    set_stage "overfit_$model"
    "$PY" -u scripts/overfit_context.py --model "$model" --output "outputs/context_overfit_$model" --epochs 100
    test -f "outputs/context_overfit_$model/passed.json"
done
"$PY" - <<'PY'
import json
from pathlib import Path
paths=[Path('outputs/context_overfit_'+m) for m in ('uniform','attention')]
a,b=[json.loads((p/'manifest.json').read_text()) for p in paths]
assert a==b
assert all(json.loads((p/'passed.json').read_text())['exact_matches']==32 for p in paths)
print('BOTH OVERFIT GATES VERIFIED')
PY
for model in uniform attention; do
    set_stage "medium_$model"
    "$PY" -u scripts/train_experiment_b.py --model "$model" --output "outputs/context_${model}_b" --limit 5000 --epochs 15 --batch-size 16 --lr .001 --weight-decay .0001 --seed 42
    set_stage "evaluate_$model"
    "$PY" -u scripts/evaluate_baseline.py --checkpoint "outputs/context_${model}_b/best.pt" --output "outputs/context_${model}_b/evaluation"
    set_stage "visualize_$model"
    "$PY" -u scripts/visualize_attention.py --checkpoint "outputs/context_${model}_b/best.pt" --output "outputs/context_${model}_b/attention_example"
done
printf '{"stage":"done","state":"complete"}\n' > "$STATUS/status.json.tmp"
mv "$STATUS/status.json.tmp" "$STATUS/status.json"
printf '\nCONTEXT COMPARISON COMPLETE (validation only, one seed)\n'
