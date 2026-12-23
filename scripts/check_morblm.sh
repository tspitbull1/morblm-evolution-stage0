#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python3 morblm_unified_cli.py --info
pytest -q
PYTHONPATH="$REPO_ROOT" python3 integrations/morblm_companion_adapter.py
