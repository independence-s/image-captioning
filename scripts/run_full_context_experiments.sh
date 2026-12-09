#!/usr/bin/env bash
# Approved full-data comparison. Sequential GPU use; no test-set evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
STATUS=outputs/context_full_comparison
# Refuse any partial/existing run instead of silently overwriting or restarting it.
for path in "$STATUS" outputs/context_uniform_full outputs/context_attention_full; do
    if [[ -e "$path" ]]; then
        echo "Existing output: $path. Resume deliberately, do not restart this queue." >&2
        exit 1
    fi
done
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
    set_stage "full_$model"
    "$PY" -u scripts/train_experiment_b.py --model "$model" --output "outputs/context_${model}_full" --limit 29000 --epochs 20 --patience 4 --batch-size 16 --lr .001 --weight-decay .0001 --seed 42
    set_stage "evaluate_$model"
    "$PY" -u scripts/evaluate_baseline.py --checkpoint "outputs/context_${model}_full/best.pt" --output "outputs/context_${model}_full/evaluation"
    set_stage "visualize_$model"
    "$PY" -u scripts/visualize_attention.py --checkpoint "outputs/context_${model}_full/best.pt" --output "outputs/context_${model}_full/attention_example"
done
# Fail if the two experiment manifests/configs are not matched as intended.
"$PY" - <<'PY'
import json
from pathlib import Path
runs=[Path('outputs/context_'+m+'_full') for m in ('uniform','attention')]
a,b=[json.loads((p/'manifest.json').read_text()) for p in runs]
assert a==b and len(a['train'])==29000 and len(a['validation'])==1014
configs=[json.loads((p/'config.json').read_text()) for p in runs]
assert {k:v for k,v in configs[0].items() if k!='model'}=={k:v for k,v in configs[1].items() if k!='model'}
metrics=[json.loads((p/'evaluation/metrics.json').read_text()) for p in runs]
assert metrics[0]['protocol']==metrics[1]['protocol'] and all(x['split']=='val' for x in metrics)
PY
printf '{"stage":"done","state":"complete"}\n' > "$STATUS/status.json.tmp"
mv "$STATUS/status.json.tmp" "$STATUS/status.json"
printf '\nFULL CONTEXT COMPARISON COMPLETE (validation only, one seed)\n'
