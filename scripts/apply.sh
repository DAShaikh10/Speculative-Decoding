#!/usr/bin/env bash
# Generate k8s/*.yaml from the templates and config.json, then kubectl apply them.
#   scripts/apply.sh              # only the PVC
#   scripts/apply.sh translation  # only the translation evaluation Job
#   scripts/apply.sh --dry-run  # server-side dry run
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DRY=()
TEMPLATES=()
for a in "$@"; do
  if [ "$a" = "--dry-run" ]; then DRY=(--dry-run=server); else TEMPLATES+=("$a"); fi
done
if [ ${#TEMPLATES[@]} -eq 0 ]; then
  TEMPLATES=(pvc)
fi
python3 "$ROOT/scripts/generate_manifests.py" --templates "${TEMPLATES[@]}"
for t in "${TEMPLATES[@]}"; do
  kubectl apply ${DRY[@]+"${DRY[@]}"} -f "$ROOT/k8s/$t.yaml"
done
