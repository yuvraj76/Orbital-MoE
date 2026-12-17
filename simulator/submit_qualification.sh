#!/usr/bin/env bash
set -euo pipefail
release_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mpo_python="${MPO_PYTHON:-python3}"
exec "$mpo_python" -B "$release_dir/launcher.py" qualification "$@"
