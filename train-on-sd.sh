#!/bin/bash
# Usage: ./train-on-sd.sh [--smoke]   (--smoke runs the cheap zero-shot gate only)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
modal_bin=${MODAL_BIN:-modal}
if ! command -v "$modal_bin" >/dev/null && [[ -x "$HOME/.venvs/k2-modal/bin/modal" ]]; then
    modal_bin="$HOME/.venvs/k2-modal/bin/modal"
fi
cd "$here"
exec "$modal_bin" run --detach modal_train.py --output-dir "$here" "$@"
